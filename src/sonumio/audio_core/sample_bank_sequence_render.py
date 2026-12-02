"""Adapter from symbolic arrangements to the existing immutable PCM sampler.

Render receipts separately bind the actual decoded PCM, ordered slice
geometry, canonical arrangement, resolved schedule and resulting PCM.
Digests are reproducibility checks, not signatures or rights attestations.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from hashlib import sha256

from .contracts import AudioBuffer
from .hashing import digest_audio
from .sample_slicer import SampleSlice, SamplerSettings, SamplerTrigger, SamplerResult, render_sampler
from .sample_bank_sequence import Arrangement, CompiledSequence, SequenceError, MAX_SLICES, compile_sequence
from .sample_bank_sequence_io import arrangement_sha256, schedule_sha256, canonical_bytes, validate_digest


def _expect(actual, expected, name):
    if expected is not None and actual != expected:
        raise SequenceError(f"{name} SHA-256 mismatch")


@dataclass(frozen=True, slots=True)
class RenderPins:
    """Optional external digest expectations checked at their earliest stage."""

    source_pcm: str | None = None
    slices: str | None = None
    arrangement: str | None = None
    schedule: str | None = None
    output_pcm: str | None = None

    def __post_init__(self):
        for value in (self.source_pcm, self.slices, self.arrangement, self.schedule, self.output_pcm):
            if value is not None:
                validate_digest(value)


@dataclass(frozen=True, slots=True)
class SourceBinding:
    source_pcm_sha256: str
    sample_rate: int
    source_frames: int
    source_channels: int
    layout_name: str
    layout_labels: tuple[str, ...]
    slice_ranges: tuple[tuple[int, int, str], ...]

    def as_dict(self):
        return {"schema": "sonumio-sample-source-v1", **asdict(self)}

    @property
    def digest(self):
        # Also binds order, labels and channel semantics, which raw PCM
        # fingerprints alone do not capture.
        return sha256(canonical_bytes(self.as_dict())).hexdigest()


@dataclass(frozen=True, slots=True)
class ArrangementRender:
    sampler: SamplerResult
    schedule: CompiledSequence
    arrangement_sha256: str
    schedule_sha256: str
    source: SourceBinding
    output_pcm_sha256: str

    @property
    def audio(self) -> AudioBuffer:
        return self.sampler.audio

    def receipt(self) -> dict:
        result = {
            "schema": "sonumio-sample-render-v1",
            "source": self.source.as_dict(),
            "source_binding_sha256": self.source.digest,
            "arrangement_sha256": self.arrangement_sha256,
            "schedule_sha256": self.schedule_sha256,
            "output_pcm_sha256": self.output_pcm_sha256,
            "sample_rate": self.audio.sample_rate,
            "output_frames": self.audio.frames,
            "output_channels": self.audio.channels,
            "output_layout": asdict(self.audio.spec.layout),
            "peak_polyphony": self.schedule.peak_polyphony,
            "trigger_count": len(self.schedule.triggers),
            "output_peak": self.sampler.report.output_peak,
            "output_rms": self.sampler.report.output_rms,
            "model_inference": False,
            "audio_rendered": True,
        }
        result["receipt_sha256"] = sha256(canonical_bytes(result)).hexdigest()
        return result


def bind_source(source: AudioBuffer, slices: tuple[SampleSlice, ...]) -> SourceBinding:
    if not isinstance(source, AudioBuffer):
        raise SequenceError("Expected immutable AudioBuffer")
    if type(slices) is not tuple or not 1 <= len(slices) <= MAX_SLICES:
        raise SequenceError("Expected bounded slice tuple")
    if any(type(span) is not SampleSlice or span.stop_frame > source.frames for span in slices):
        raise SequenceError("Slice is invalid or exceeds source")
    return SourceBinding(digest_audio(source), source.sample_rate, source.frames, source.channels,
                         source.spec.layout.name, source.spec.layout.labels,
                         tuple((span.start_frame, span.stop_frame, span.label) for span in slices))


def render_arrangement(source: AudioBuffer, slices: tuple[SampleSlice, ...],
                       arrangement: Arrangement, *, pins: RenderPins | None = None) -> ArrangementRender:
    """Recompile from actual source geometry; never trust an external schedule."""
    if pins is None:
        pins = RenderPins()
    if type(pins) is not RenderPins:
        raise SequenceError("Expected RenderPins")
    if type(arrangement) is not Arrangement:
        raise SequenceError("Expected Arrangement")
    plan_digest = arrangement_sha256(arrangement)
    _expect(plan_digest, pins.arrangement, "Arrangement")
    binding = bind_source(source, slices)
    _expect(binding.source_pcm_sha256, pins.source_pcm, "Source PCM")
    _expect(binding.digest, pins.slices, "Source binding")
    schedule = compile_sequence(arrangement, sample_rate=source.sample_rate,
                                source_channels=source.channels,
                                slice_lengths=tuple(span.frames for span in slices))
    event_digest = schedule_sha256(schedule)
    _expect(event_digest, pins.schedule, "Schedule")
    triggers = tuple(SamplerTrigger(
        start_frame=event.start_frame, slice_index=event.slice_index,
        velocity=event.velocity, rate=event.rate, reverse=event.reverse,
        pan=event.pan, fade_frames=event.fade_frames,
    ) for event in schedule.triggers)
    result = render_sampler(source, slices, triggers,
                            SamplerSettings(schedule.output_frames, schedule.channels, schedule.gain))
    if (result.report.peak_polyphony != schedule.peak_polyphony or
            result.report.output_frames != schedule.output_frames or
            len(result.report.events) != len(schedule.triggers) or
            any((actual.start_frame, actual.stop_frame, actual.slice_index) !=
                (planned.start_frame, planned.stop_frame, planned.slice_index)
                for actual, planned in zip(result.report.events, schedule.triggers))):
        raise RuntimeError("Sampler and symbolic schedule disagree on event geometry")
    output_digest = digest_audio(result.audio)
    _expect(output_digest, pins.output_pcm, "Output PCM")
    return ArrangementRender(result, schedule, plan_digest, event_digest, binding, output_digest)


def verify_render_receipt(receipt: dict, result: ArrangementRender,
                          *, expected_receipt_sha256: str | None = None) -> None:
    """Verify receipt against a newly rendered result, not a self-asserted hash.

    A receipt is JSON-shaped and may have lists where the result originally
    used tuples. Canonical bytes normalize these two equivalent JSON forms.
    """
    if type(result) is not ArrangementRender or type(receipt) is not dict:
        raise SequenceError("Expected receipt and independently rendered result")
    if expected_receipt_sha256 is not None:
        validate_digest(expected_receipt_sha256)
    expected = result.receipt()
    claimed = receipt.get("receipt_sha256")
    validate_digest(claimed)
    _expect(claimed, expected_receipt_sha256, "Receipt")
    # Compare canonical records including every field, not just claimed hash.
    # Catch circular or non-JSON caller data as a validation failure.
    try:
        actual = canonical_bytes(receipt)
    except (TypeError, ValueError, RecursionError, OverflowError) as exc:
        raise SequenceError("Receipt must contain only finite JSON values") from exc
    if actual != canonical_bytes(expected):
        raise SequenceError("Receipt does not match independently rendered result")
