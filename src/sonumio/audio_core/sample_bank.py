"""Multi-source sample-bank playback on one exact Sonumio sample clock.

Each source is an immutable PCM buffer. A bank has an ordered global slice
index space used by the symbolic sequencer. Source groups render through the
existing single-source sampler; their float32 mixes are summed in float64.
There is no implicit sample-rate conversion, stereo downmix, normalization,
voice stealing, network access, file loading, or neural synthesis.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256

import numpy as np

from .contracts import AudioBuffer, AudioLayout, make_buffer
from .hashing import digest_audio
from .sample_slicer import SampleSlice, SamplerSettings, SamplerTrigger, render_sampler
from .sample_bank_sequence import (
    Arrangement, CompiledSequence, SequenceError, SequenceLimitError,
    MAX_SLICES, compile_sequence, identifier, number,
)
from .sample_bank_sequence_io import arrangement_sha256, canonical_bytes, schedule_record, validate_digest
from .sample_bank_sequence_render import SourceBinding, bind_source

MAX_BANK_SOURCES = 16
MAX_BANK_SOURCE_BYTES = 24 * 1024 * 1024
MAX_BANK_OUTPUT_BYTES = 8 * 1024 * 1024
MAX_BANK_MIX_SAMPLES = 24_000_000


@dataclass(frozen=True, slots=True)
class BankSource:
    id: str
    audio: AudioBuffer
    gain: float = 1.
    expected_pcm_sha256: str | None = None

    def __post_init__(self):
        identifier(self.id, "bank source ID")
        if not isinstance(self.audio, AudioBuffer) or self.audio.channels not in (1, 2):
            raise SequenceError("Bank sources must be mono or stereo AudioBuffer objects")
        if self.audio.channels == 2 and self.audio.spec.layout != AudioLayout.for_channels(2):
            raise SequenceError("Bank stereo sources require standard L/R channel layout")
        object.__setattr__(self, "gain", number(self.gain, "bank source gain", 0, 1))
        if self.expected_pcm_sha256 is not None:
            validate_digest(self.expected_pcm_sha256)


@dataclass(frozen=True, slots=True)
class BankSlice:
    source_id: str
    span: SampleSlice

    def __post_init__(self):
        identifier(self.source_id, "bank slice source ID")
        if type(self.span) is not SampleSlice:
            raise SequenceError("Expected SampleSlice")


@dataclass(frozen=True, slots=True)
class SampleBank:
    sources: tuple[BankSource, ...]
    slices: tuple[BankSlice, ...]

    def __post_init__(self):
        if (type(self.sources) is not tuple or not 1 <= len(self.sources) <= MAX_BANK_SOURCES
                or any(type(source) is not BankSource for source in self.sources)):
            raise SequenceError("Expected bounded tuple of BankSource objects")
        if (type(self.slices) is not tuple or not 1 <= len(self.slices) <= MAX_SLICES
                or any(type(slot) is not BankSlice for slot in self.slices)):
            raise SequenceError("Expected bounded tuple of BankSlice objects")
        lookup = {source.id: source for source in self.sources}
        if len(lookup) != len(self.sources):
            raise SequenceError("Duplicate bank source ID")
        if len({source.audio.sample_rate for source in self.sources}) != 1:
            raise SequenceError("Bank sources must share an exact sample rate")
        if sum(source.audio.spec.byte_count for source in self.sources) > MAX_BANK_SOURCE_BYTES:
            raise SequenceLimitError("Bank source PCM exceeds aggregate memory budget")
        used = set()
        for slot in self.slices:
            if slot.source_id not in lookup:
                raise SequenceError("Bank slice references an unknown source")
            if slot.span.stop_frame > lookup[slot.source_id].audio.frames:
                raise SequenceError("Bank slice exceeds its source frames")
            used.add(slot.source_id)
        if used != lookup.keys():
            raise SequenceError("Every bank source must have at least one declared slice")

    @property
    def sample_rate(self):
        return self.sources[0].audio.sample_rate


@dataclass(frozen=True, slots=True)
class BankSourceReceipt:
    id: str
    gain: float
    binding: SourceBinding
    global_indices: tuple[int, ...]

    def as_dict(self):
        return {"id": self.id, "gain": self.gain, "source": self.binding.as_dict(),
                "source_binding_sha256": self.binding.digest, "global_indices": self.global_indices}


@dataclass(frozen=True, slots=True)
class BankBinding:
    sample_rate: int
    sources: tuple[BankSourceReceipt, ...]
    slice_count: int

    def as_dict(self):
        return {"schema": "sonumio-sample-bank-v1", "sample_rate": self.sample_rate,
                "sources": [source.as_dict() for source in self.sources], "slice_count": self.slice_count}

    @property
    def digest(self):
        return sha256(canonical_bytes(self.as_dict())).hexdigest()


@dataclass(frozen=True, slots=True)
class BankSchedule:
    """Resolved clock plus the actual ordered source topology for each slot."""

    clock: CompiledSequence
    source_ids: tuple[str, ...]
    source_channels: tuple[int, ...]

    @property
    def peak_polyphony(self):
        return self.clock.peak_polyphony

    def as_dict(self):
        record = schedule_record(self.clock)
        # The single-source clock compiler's channel mode is an internal
        # compatibility value, not a claim that every bank source is mono.
        record.pop("source_channels")
        record["schema"] = "sonumio-sample-bank-schedule-v1"
        record["slots"] = [{"source_id": source, "channels": channels}
                           for source, channels in zip(self.source_ids, self.source_channels)]
        return record

    @property
    def digest(self):
        return sha256(canonical_bytes(self.as_dict())).hexdigest()


@dataclass(frozen=True, slots=True)
class SourceMixReport:
    source_id: str
    trigger_count: int
    peak_polyphony: int
    output_peak: float
    output_rms: float
    mixed_pcm_sha256: str


@dataclass(frozen=True, slots=True)
class BankRenderResult:
    audio: AudioBuffer
    binding: BankBinding
    schedule: BankSchedule
    arrangement_sha256: str
    schedule_sha256: str
    output_pcm_sha256: str
    source_reports: tuple[SourceMixReport, ...]
    output_peak: float
    output_rms: float

    def receipt(self):
        data = {
            "schema": "sonumio-sample-bank-render-v1",
            "bank": self.binding.as_dict(),
            "bank_sha256": self.binding.digest,
            "arrangement_sha256": self.arrangement_sha256,
            "schedule_sha256": self.schedule_sha256,
            "output_pcm_sha256": self.output_pcm_sha256,
            "output_frames": self.audio.frames,
            "output_channels": self.audio.channels,
            "peak_polyphony": self.schedule.peak_polyphony,
            "output_peak": self.output_peak,
            "output_rms": self.output_rms,
            "sources": [asdict(report) for report in self.source_reports],
            "mix_protocol": "per-source-float32-then-id-ordered-float64-v1",
            "model_inference": False,
            "normalized": False,
        }
        data["receipt_sha256"] = sha256(canonical_bytes(data)).hexdigest()
        return data


@dataclass(frozen=True, slots=True)
class BankRenderPins:
    bank: str | None = None
    arrangement: str | None = None
    schedule: str | None = None
    output_pcm: str | None = None

    def __post_init__(self):
        for value in (self.bank, self.arrangement, self.schedule, self.output_pcm):
            if value is not None:
                validate_digest(value)


def _expect(actual, expected, name):
    if expected is not None and actual != expected:
        raise SequenceError(f"{name} SHA-256 mismatch")


def _group_slots(bank: SampleBank):
    groups = {source.id: [] for source in bank.sources}
    for index, slot in enumerate(bank.slices):
        groups[slot.source_id].append((index, slot.span))
    return groups


def bind_bank(bank: SampleBank) -> BankBinding:
    if type(bank) is not SampleBank:
        raise SequenceError("Expected SampleBank")
    slots = _group_slots(bank)
    bindings = []
    for source in sorted(bank.sources, key=lambda item: item.id):
        entries = slots[source.id]
        binding = bind_source(source.audio, tuple(span for _, span in entries))
        _expect(binding.source_pcm_sha256, source.expected_pcm_sha256, f"Bank source {source.id}")
        bindings.append(BankSourceReceipt(source.id, source.gain, binding,
                                          tuple(index for index, _ in entries)))
    return BankBinding(bank.sample_rate, tuple(bindings), len(bank.slices))


def compile_bank(bank: SampleBank, arrangement: Arrangement) -> BankSchedule:
    """Preflight global resources, topology and all source-specific pans."""
    if type(bank) is not SampleBank or type(arrangement) is not Arrangement:
        raise SequenceError("Expected SampleBank and Arrangement")
    source_by_id = {source.id: source for source in bank.sources}
    # Compile as mono-capable: stereo restrictions are checked per global
    # slot below instead of forbidding panning for all mono bank members.
    if arrangement.channels == 1 and any(source.audio.channels == 2 for source in bank.sources):
        raise SequenceError("Stereo bank sources cannot be implicitly downmixed")
    for pattern in arrangement.patterns:
        for step in pattern.steps:
            if step.slice_index >= len(bank.slices):
                raise SequenceError("Step references unknown bank slot")
            slot = bank.slices[step.slice_index]
            if step.pan != 0 and source_by_id[slot.source_id].audio.channels == 2:
                raise SequenceError("Stereo bank slices cannot use implicit pan remapping")
    compiled = compile_sequence(arrangement, sample_rate=bank.sample_rate, source_channels=1,
                                slice_lengths=tuple(slot.span.frames for slot in bank.slices))
    output_samples = compiled.output_frames * compiled.channels
    if output_samples * 4 > MAX_BANK_OUTPUT_BYTES:
        raise SequenceLimitError("Bank mix exceeds output PCM budget")
    active_sources = {bank.slices[event.slice_index].source_id for event in compiled.triggers}
    if output_samples * len(active_sources) + compiled.rendered_samples > MAX_BANK_MIX_SAMPLES:
        raise SequenceLimitError("Bank exceeds aggregate full-timeline mix work budget")
    return BankSchedule(compiled, tuple(slot.source_id for slot in bank.slices),
                        tuple(source_by_id[slot.source_id].audio.channels for slot in bank.slices))


def _trigger_groups(bank: SampleBank, compiled: CompiledSequence):
    slots = _group_slots(bank)
    indices = {global_index: local_index for entries in slots.values()
               for local_index, (global_index, _) in enumerate(entries)}
    groups = {source.id: [] for source in bank.sources}
    for event in compiled.triggers:
        slot = bank.slices[event.slice_index]
        groups[slot.source_id].append(SamplerTrigger(
            event.start_frame, indices[event.slice_index], event.velocity, event.rate,
            event.reverse, event.pan, event.fade_frames,
        ))
    return slots, groups


def render_bank(bank: SampleBank, arrangement: Arrangement, *,
                pins: BankRenderPins | None = None) -> BankRenderResult:
    """Render one bank with globally checked work and source digest pins."""
    return _render_bank(bank, arrangement, pins=pins)


def _render_bank(bank: SampleBank, arrangement: Arrangement, *,
                 pins: BankRenderPins | None = None, capture=None) -> BankRenderResult:
    """Shared renderer; an internal bounded stem collector may retain each mix."""
    if pins is None:
        pins = BankRenderPins()
    if type(pins) is not BankRenderPins:
        raise SequenceError("Expected BankRenderPins")
    schedule = compile_bank(bank, arrangement)
    compiled = schedule.clock
    plan_digest = arrangement_sha256(arrangement)
    _expect(plan_digest, pins.arrangement, "Arrangement")
    event_digest = schedule.digest
    _expect(event_digest, pins.schedule, "Schedule")
    binding = bind_bank(bank)
    _expect(binding.digest, pins.bank, "Bank")
    slots, groups = _trigger_groups(bank, compiled)
    output = np.zeros((compiled.channels, compiled.output_frames), dtype=np.float64)
    reports = []
    for source in sorted(bank.sources, key=lambda item: item.id):
        events = groups[source.id]
        if not events:
            continue
        spans = tuple(span for _, span in slots[source.id])
        rendered = render_sampler(source.audio, spans, tuple(events), SamplerSettings(
            compiled.output_frames, compiled.channels, compiled.gain * source.gain,
        ))
        if rendered.report.trigger_count != len(events) or rendered.audio.frames != compiled.output_frames:
            raise RuntimeError("Bank source renderer returned unexpected geometry")
        output += rendered.audio.samples
        report = SourceMixReport(
            source.id, len(events), rendered.report.peak_polyphony,
            rendered.report.output_peak, rendered.report.output_rms, digest_audio(rendered.audio),
        )
        reports.append(report)
        if capture is not None:
            capture(source.id, rendered.audio, report)
        # Ordinary rendering does not retain full per-source mixes.
        del rendered
    if not np.isfinite(output).all() or np.max(np.abs(output)) > np.finfo(np.float32).max:
        raise SequenceLimitError("Bank mix exceeds finite float32 PCM range")
    audio = make_buffer(output.astype(np.float32), bank.sample_rate,
                        source_note="bounded sample-bank arrangement")
    output_digest = digest_audio(audio)
    _expect(output_digest, pins.output_pcm, "Output PCM")
    return BankRenderResult(audio, binding, schedule, plan_digest, event_digest,
                            output_digest, tuple(reports), float(np.max(np.abs(audio.samples))),
                            float(np.sqrt(np.mean(audio.samples.astype(np.float64) ** 2))))
