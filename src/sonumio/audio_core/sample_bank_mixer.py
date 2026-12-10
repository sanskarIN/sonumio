"""Bounded deterministic offline mixer for decoded sample-bank stems.

Track and bus inserts reuse Sonumio's existing DSP primitives. Node
outputs are canonical float32; sends accumulate in float64 in stable
topological order. Routing is explicit and acyclic, with no implicit
normalization, resampling, downmixing or real-time audio device access.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import heapq

import numpy as np

from .automation import AutomationCurve
from .contracts import AudioBuffer, AudioLayout, AudioSpec, make_buffer
from .dynamics import CompressorConfig, compress
from .effects import DelayConfig, delay
from .filters import FilterSpec, biquad_filter, design_biquad
from .hashing import digest_audio
from .sample_bank import MAX_BANK_SOURCES, MAX_BANK_OUTPUT_BYTES
from .sample_bank_project import ExportFormat
from .sample_bank_stems import MAX_STEM_PCM_BYTES
from .sample_bank_sequence import (
    SequenceError, SequenceLimitError, bounded_tuple, identifier, integer, number,
)
from .sample_bank_sequence_io import canonical_bytes, validate_digest

MASTER_BUS = "master"
MAX_BUSES = 16
MAX_SENDS = 64
MAX_SENDS_PER_NODE = 8
MAX_INSERTS = 4
MAX_CURVE_KEYS = 128
MAX_MIX_MEMORY = 128 * 1024 * 1024
MAX_MIX_WORK = 32_000_000
MAX_CURVE_WORK = 30_000_000
MAX_ITERATIVE_WORK = 2_000_000


def _boolean(value, name):
    if type(value) is not bool:
        raise SequenceError(f"{name} must be boolean")
    return value


def _curve(curve, name, low, high):
    if curve is None:
        return
    if type(curve) is not AutomationCurve or len(curve.keys) > MAX_CURVE_KEYS:
        raise SequenceError(f"Invalid bounded {name} automation curve")
    for key in curve.keys:
        number(key.value, name, low, high)
    for a, b in zip(curve.keys, curve.keys[1:]):
        if a.interpolation == "exponential" and (
                a.value == 0 or b.value == 0 or (a.value < 0) != (b.value < 0)):
            raise SequenceError(f"Invalid exponential {name} endpoints")


@dataclass(frozen=True, slots=True)
class MixControl:
    gain: float = 1.0
    balance: float = 0.0
    gain_curve: AutomationCurve | None = None
    balance_curve: AutomationCurve | None = None
    muted: bool = False

    def __post_init__(self):
        object.__setattr__(self, "gain", number(self.gain, "node gain", 0, 4))
        object.__setattr__(self, "balance", number(self.balance, "stereo balance", -1, 1))
        _curve(self.gain_curve, "gain", 0, 4)
        _curve(self.balance_curve, "balance", -1, 1)
        _boolean(self.muted, "node muted")


@dataclass(frozen=True, slots=True)
class MixSend:
    bus_id: str
    gain: float = 1.0

    def __post_init__(self):
        identifier(self.bus_id, "send destination")
        object.__setattr__(self, "gain", number(self.gain, "send gain", 0, 4))


@dataclass(frozen=True, slots=True)
class FilterInsert:
    spec: FilterSpec
    passes: int = 1

    def __post_init__(self):
        if type(self.spec) is not FilterSpec:
            raise SequenceError("Expected FilterSpec")
        integer(self.passes, "filter passes", 1, 4)
        design_biquad(self.spec)


def _routes(sends, *, minimum):
    bounded_tuple(sends, MixSend, "node sends", minimum, MAX_SENDS_PER_NODE)
    if len({send.bus_id for send in sends}) != len(sends):
        raise SequenceError("Duplicate send destination")


def _inserts(effects):
    if (type(effects) is not tuple or len(effects) > MAX_INSERTS or
            any(type(effect) not in (FilterInsert, CompressorConfig, DelayConfig) for effect in effects)):
        raise SequenceError("Expected bounded typed DSP insert chain")


@dataclass(frozen=True, slots=True)
class MixTrack:
    source_id: str
    pcm_sha256: str
    sends: tuple[MixSend, ...]
    control: MixControl = MixControl()
    inserts: tuple[FilterInsert | CompressorConfig | DelayConfig, ...] = ()
    solo: bool = False

    def __post_init__(self):
        identifier(self.source_id, "track source ID")
        validate_digest(self.pcm_sha256)
        _routes(self.sends, minimum=1)
        if type(self.control) is not MixControl:
            raise SequenceError("Expected track MixControl")
        _inserts(self.inserts)
        _boolean(self.solo, "track solo")


@dataclass(frozen=True, slots=True)
class MixBus:
    id: str
    sends: tuple[MixSend, ...] = ()
    control: MixControl = MixControl()
    inserts: tuple[FilterInsert | CompressorConfig | DelayConfig, ...] = ()

    def __post_init__(self):
        identifier(self.id, "bus ID")
        _routes(self.sends, minimum=0 if self.id == MASTER_BUS else 1)
        if self.id == MASTER_BUS and self.sends:
            raise SequenceError("Master bus cannot route to another bus")
        if any(send.bus_id == self.id for send in self.sends):
            raise SequenceError("Bus cannot send to itself")
        if type(self.control) is not MixControl:
            raise SequenceError("Expected bus MixControl")
        _inserts(self.inserts)


@dataclass(frozen=True, slots=True)
class MixPlan:
    sample_rate: int
    frames: int
    channels: int
    tracks: tuple[MixTrack, ...]
    buses: tuple[MixBus, ...]
    format: ExportFormat = ExportFormat()
    archive_sha256: str | None = None

    def __post_init__(self):
        integer(self.sample_rate, "mix sample rate", 8000, 192000)
        integer(self.channels, "mix channels", 1, 2)
        integer(self.frames, "mix frames", 1, self.sample_rate * 120)
        bounded_tuple(self.tracks, MixTrack, "mix tracks", 0, MAX_BANK_SOURCES)
        bounded_tuple(self.buses, MixBus, "mix buses", 1, MAX_BUSES)
        if type(self.format) is not ExportFormat:
            raise SequenceError("Expected mix export format")
        if self.archive_sha256 is not None:
            validate_digest(self.archive_sha256)
        if len({track.source_id for track in self.tracks}) != len(self.tracks):
            raise SequenceError("Duplicate mix track source IDs")
        if len({bus.id for bus in self.buses}) != len(self.buses):
            raise SequenceError("Duplicate mix bus IDs")
        if MASTER_BUS not in {bus.id for bus in self.buses}:
            raise SequenceError("Mix requires a master bus")
        # Validate complete routing, controls and resource geometry before
        # retaining the plan. compile_mix performs the same check for use.
        compile_mix(self)

    @property
    def spec(self):
        return AudioSpec(self.sample_rate, AudioLayout.for_channels(self.channels), self.frames)


@dataclass(frozen=True, slots=True)
class CompiledMix:
    bus_order: tuple[str, ...]
    active_tracks: tuple[str, ...]
    send_count: int
    estimated_memory_bytes: int
    estimated_sample_work: int
    automation_work: int
    iterative_work: int

    def record(self):
        return asdict(self)


def _bus_order(buses):
    lookup = {bus.id: bus for bus in buses}
    incoming = {key: 0 for key in lookup}
    for bus in buses:
        for send in bus.sends:
            if send.bus_id not in lookup:
                raise SequenceError("Bus send references an unknown destination")
            incoming[send.bus_id] += 1
    available = [key for key, count in incoming.items() if count == 0]
    heapq.heapify(available)
    result = []
    while available:
        key = heapq.heappop(available)
        result.append(key)
        for send in sorted(lookup[key].sends, key=lambda item: item.bus_id):
            incoming[send.bus_id] -= 1
            if incoming[send.bus_id] == 0:
                heapq.heappush(available, send.bus_id)
    if len(result) != len(buses):
        raise SequenceError("Mix routing contains a bus cycle")
    if result[-1] != MASTER_BUS:
        raise SequenceError("All buses must terminate at the master")
    return tuple(result)


def compile_mix(plan: MixPlan) -> CompiledMix:
    if type(plan) is not MixPlan:
        raise SequenceError("Expected MixPlan")
    spec = plan.spec
    if spec.byte_count > MAX_BANK_OUTPUT_BYTES:
        raise SequenceLimitError("Mix output exceeds bank PCM budget")
    if spec.byte_count * len(plan.tracks) > MAX_STEM_PCM_BYTES:
        raise SequenceLimitError("Mix inputs exceed stem PCM budget")
    order = _bus_order(plan.buses)
    destinations = set(order)
    send_count = sum(len(node.sends) for node in (*plan.tracks, *plan.buses))
    if send_count > MAX_SENDS:
        raise SequenceLimitError("Mix exceeds global send count")
    for track in plan.tracks:
        if any(send.bus_id not in destinations for send in track.sends):
            raise SequenceError("Track references an unknown bus")
    automation_work = iterative_work = effect_work = 0
    for node in (*plan.tracks, *plan.buses):
        control = node.control
        if plan.channels == 1 and (control.balance != 0 or
                (control.balance_curve is not None and any(key.value != 0 for key in control.balance_curve.keys))):
            raise SequenceError("Stereo balance is unsupported in a mono mix")
        for curve in (control.gain_curve, control.balance_curve):
            if curve is not None:
                if curve.stop >= plan.frames:
                    raise SequenceError("Automation key lies outside mix clock")
                automation_work += plan.frames * len(curve.keys)
        for effect in node.inserts:
            if type(effect) is FilterInsert:
                if effect.spec.sample_rate != plan.sample_rate:
                    raise SequenceError("Filter insert clock differs from mix clock")
                iterative_work += plan.frames * plan.channels * effect.passes
                effect_work += plan.frames * plan.channels * effect.passes
            elif type(effect) is CompressorConfig:
                iterative_work += plan.frames * plan.channels
                effect_work += plan.frames * plan.channels * 4
            else:
                effect_work += plan.frames * plan.channels * (effect.taps + 3)
    work = plan.frames * plan.channels * (len(plan.tracks) + len(plan.buses) + send_count)
    work += effect_work
    # Retained immutable input PCM, float64 bus buffers, and a conservative
    # allowance for one node's conversion/insert/control temporaries.
    memory = spec.byte_count * (len(plan.tracks) + 2 * len(plan.buses) + 14)
    if memory > MAX_MIX_MEMORY:
        raise SequenceLimitError("Mix exceeds estimated memory budget")
    if work > MAX_MIX_WORK or automation_work > MAX_CURVE_WORK or iterative_work > MAX_ITERATIVE_WORK:
        raise SequenceLimitError("Mix exceeds processing or automation work budget")
    solo = any(track.solo for track in plan.tracks)
    active = tuple(sorted(track.source_id for track in plan.tracks
                          if not track.control.muted and (track.solo or not solo)))
    return CompiledMix(order, active, send_count, memory, work, automation_work, iterative_work)


def verify_mix_inputs(plan: MixPlan, inputs: dict[str, AudioBuffer]) -> tuple[tuple[str, str], ...]:
    if type(plan) is not MixPlan or type(inputs) is not dict:
        raise SequenceError("Expected MixPlan and exact stem input mapping")
    expected = {track.source_id for track in plan.tracks}
    if set(inputs) != expected:
        raise SequenceError("Stem input IDs must match all mix tracks")
    records = []
    for track in sorted(plan.tracks, key=lambda item: item.source_id):
        audio = inputs[track.source_id]
        if not isinstance(audio, AudioBuffer) or audio.spec != plan.spec:
            raise SequenceError("Stem input clock or layout differs from mix")
        digest = digest_audio(audio)
        if digest != track.pcm_sha256:
            raise SequenceError(f"Track {track.source_id} PCM SHA-256 mismatch")
        records.append((track.source_id, digest))
    return tuple(records)


def _to_pcm(values, spec, label):
    if (not np.isfinite(values).all() or
            np.max(np.abs(values)) > np.finfo(np.float32).max):
        raise SequenceLimitError("Mix node exceeds finite float32 range")
    return make_buffer(values.astype(np.float32), spec.sample_rate,
                       layout=spec.layout, source_note=label)


def _apply_inserts(audio, effects):
    for effect in effects:
        if type(effect) is FilterInsert:
            audio = biquad_filter(audio, effect.spec, passes=effect.passes)
        elif type(effect) is CompressorConfig:
            audio = compress(audio, effect)
        else:
            audio = delay(audio, effect)
    return audio


def _apply_control(audio, control):
    if control.gain == 1 and control.balance == 0 and control.gain_curve is None and control.balance_curve is None:
        return audio
    values = audio.samples.astype(np.float64)
    if control.gain_curve is not None:
        values *= control.gain_curve.render(audio.frames).astype(np.float64)[None, :]
    values *= control.gain
    if audio.channels == 2:
        balance = control.balance
        if control.balance_curve is not None:
            # Static balance offsets the automated balance; explicit bound
            # clipping applies only to the control, never to PCM amplitudes.
            balance = np.clip(control.balance + control.balance_curve.render(audio.frames).astype(np.float64), -1, 1)
        values[0] *= 1 - np.maximum(balance, 0)
        values[1] *= 1 + np.minimum(balance, 0)
    return _to_pcm(values, audio.spec, "offline mix node control")


def _node(audio, control, effects, *, enabled, silence):
    if not enabled:
        return silence
    return _apply_control(_apply_inserts(audio, effects), control)


@dataclass(frozen=True, slots=True)
class MixNodeReport:
    id: str
    kind: str
    enabled: bool
    input_pcm_sha256: str
    output_pcm_sha256: str
    input_peak: float
    output_peak: float
    output_rms: float
    insert_count: int
    send_count: int


def _report(id_, kind, source, output, enabled, node):
    return MixNodeReport(
        id_, kind, enabled, digest_audio(source), digest_audio(output),
        float(np.max(np.abs(source.samples))), float(np.max(np.abs(output.samples))),
        float(np.sqrt(np.mean(output.samples.astype(np.float64) ** 2))),
        len(node.inserts), len(node.sends),
    )


def _send(output, sends, buffers):
    for send in sorted(sends, key=lambda item: item.bus_id):
        if send.gain:
            buffers[send.bus_id] += output.samples.astype(np.float64) * send.gain


@dataclass(frozen=True, slots=True)
class MixResult:
    audio: AudioBuffer
    plan_sha256: str
    input_digests: tuple[tuple[str, str], ...]
    compiled: CompiledMix
    node_reports: tuple[MixNodeReport, ...]
    output_pcm_sha256: str

    def receipt(self):
        report = {
            "schema": "sonumio-sample-bank-mix-render-v1",
            "plan_sha256": self.plan_sha256,
            "input_digests": dict(self.input_digests),
            "compiled": self.compiled.record(),
            "nodes": [asdict(node) for node in self.node_reports],
            "output_pcm_sha256": self.output_pcm_sha256,
            "sample_rate": self.audio.sample_rate,
            "frames": self.audio.frames,
            "channels": self.audio.channels,
            "output_peak": float(np.max(np.abs(self.audio.samples))),
            "output_rms": float(np.sqrt(np.mean(self.audio.samples.astype(np.float64) ** 2))),
            "mix_protocol": "stable-node-float32-send-float64-v1",
            "normalized": False,
            "model_inference": False,
        }
        report["receipt_sha256"] = sha256(canonical_bytes(report)).hexdigest()
        return report


def render_mix(plan: MixPlan, inputs: dict[str, AudioBuffer], *,
               expected_plan_sha256: str | None = None,
               expected_output_pcm_sha256: str | None = None) -> MixResult:
    from .sample_bank_mixer_io import mix_plan_sha256
    compiled = compile_mix(plan)
    digest = mix_plan_sha256(plan)
    if expected_plan_sha256 is not None and digest != validate_digest(expected_plan_sha256):
        raise SequenceError("Mix plan SHA-256 mismatch")
    if expected_output_pcm_sha256 is not None:
        validate_digest(expected_output_pcm_sha256)
    source_digests = verify_mix_inputs(plan, inputs)
    spec = plan.spec
    shape = (spec.channels, spec.frames)
    buffers = {bus.id: np.zeros(shape, dtype=np.float64) for bus in plan.buses}
    silence = make_buffer(np.zeros(shape, dtype=np.float32), spec.sample_rate, layout=spec.layout)
    reports = []
    for track in sorted(plan.tracks, key=lambda item: item.source_id):
        audio = inputs[track.source_id]
        enabled = track.source_id in compiled.active_tracks
        output = _node(audio, track.control, track.inserts, enabled=enabled, silence=silence)
        reports.append(_report(track.source_id, "track", audio, output, enabled, track))
        if enabled:
            _send(output, track.sends, buffers)
    lookup = {bus.id: bus for bus in plan.buses}
    master = None
    for key in compiled.bus_order:
        bus = lookup[key]
        audio = _to_pcm(buffers.pop(key), spec, "offline bus input")
        enabled = not bus.control.muted
        output = _node(audio, bus.control, bus.inserts, enabled=enabled, silence=silence)
        reports.append(_report(key, "bus", audio, output, enabled, bus))
        if key == MASTER_BUS:
            master = output
        elif enabled:
            _send(output, bus.sends, buffers)
    if master is None or buffers:
        raise RuntimeError("Mix renderer did not consume the complete bus graph")
    output_digest = digest_audio(master)
    if expected_output_pcm_sha256 is not None and output_digest != expected_output_pcm_sha256:
        raise SequenceError("Mix output PCM SHA-256 mismatch")
    return MixResult(master, digest, source_digests, compiled, tuple(reports), output_digest)
