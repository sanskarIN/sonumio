"""Immutable, source-bound sample instrument contracts.

The instrument engine is separate from the trigger slicer: it models note
lifetimes, pitched multisamples, velocity layers and explicit performance
controls. No file paths, devices, model weights or implicit source conversion
are accepted by these contracts.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from .contracts import AudioBuffer, AudioLayout, AudioSpec, check_rate
from .errors import AudioLimitError
from .sample_sequence import MAX_FRAMES, MAX_TICKS, SequenceError, TempoMap, _integer, _label, _number, _tuple
from .sample_sequence_project import SourceIdentity
from .sample_instrument_expression import NoteCurve, MAX_SCORE_CURVE_POINTS, validate_note_curves
from .sample_instrument_tuning import validate_tuning

MAX_INSTRUMENTS = 32
MAX_INSTRUMENT_ASSETS = 64
MAX_INSTRUMENT_ZONES = 256
MAX_TOTAL_ZONES = 1024
MAX_INSTRUMENT_NOTES = 4096
MAX_CONTROL_POINTS = 4096
MAX_CONTROL_LANES = 128
MAX_INSTRUMENT_ASSET_BYTES = 64 * 1024 * 1024
MAX_VOICES = 4096
MAX_POLYPHONY = 64
MAX_ENVELOPE_FRAMES = 192000 * 30


@dataclass(frozen=True, slots=True)
class VoiceEnvelope:
    """Sample-clock ADSHR envelope; the release starts at note-off level.

    Attack/hold/decay/release are output frames, not source sample frames.
    A zero-length attack is an immediate attack; a zero-length release is a
    deliberate hard note-off. Sustain is an amplitude ratio.
    """
    attack: int = 0
    hold: int = 0
    decay: int = 0
    sustain: float = 1.
    release: int = 0

    def __post_init__(self) -> None:
        for name in ("attack", "hold", "decay", "release"):
            _integer(getattr(self, name), name, 0, MAX_ENVELOPE_FRAMES)
        _number(self.sustain, "sustain", 0, 1)
        if self.attack + self.hold + self.decay > MAX_ENVELOPE_FRAMES:
            raise AudioLimitError("envelope stages exceed combined duration bound")


@dataclass(frozen=True, slots=True)
class SampleLoop:
    """Half-open source-frame loop, independent of the output note clock.

    Forward crossfade blends the tail with the loop head. The effective
    repeating period is shortened by crossfade frames. Ping-pong reflects
    at the first/last sample without duplicating either turning point.
    """
    start: int
    stop: int
    mode: str = "forward"
    crossfade: int = 0
    release_mode: str = "continuous"

    def __post_init__(self) -> None:
        _integer(self.start, "loop start", 0, MAX_FRAMES - 1)
        _integer(self.stop, "loop stop", self.start + 2, MAX_FRAMES)
        if self.mode not in ("forward", "pingpong"):
            raise SequenceError("unsupported instrument loop mode")
        _integer(self.crossfade, "loop crossfade", 0, (self.stop - self.start) // 2)
        if self.mode == "pingpong" and self.crossfade:
            raise SequenceError("ping-pong loops do not accept crossfades")
        if self.release_mode not in ("continuous", "exit"):
            raise SequenceError("unsupported instrument loop release mode")
        if self.release_mode == "exit" and (self.mode != "forward" or self.crossfade):
            raise SequenceError("release-exit loops require forward playback without crossfade")


@dataclass(frozen=True, slots=True)
class InstrumentZone:
    """A source region selected by inclusive MIDI key and velocity ranges.

    Zones with the same nonempty alternate_group are round-robin alternatives
    within the matched set. Ungrouped zones layer independently. Group choice
    uses a deterministic counter per program and group, not global RNG state.
    """
    name: str
    source: str
    start: int
    stop: int
    root_note: int = 60
    key_low: int = 0
    key_high: int = 127
    velocity_low: int = 1
    velocity_high: int = 127
    tuning_cents: float = 0.
    gain: float = 1.
    pan: float = 0.
    envelope: VoiceEnvelope = VoiceEnvelope()
    loop: SampleLoop | None = None
    alternate_group: str | None = None
    reverse: bool = False
    interpolation: str = "linear"
    trigger: str = "attack"
    choke_group: str | None = None
    choke_fade: int = 0

    def __post_init__(self) -> None:
        _label(self.name, "zone name")
        _label(self.source, "zone source")
        _integer(self.start, "zone start", 0, MAX_FRAMES - 1)
        _integer(self.stop, "zone stop", self.start + 1, MAX_FRAMES)
        _integer(self.root_note, "root note", 0, 127)
        _integer(self.key_low, "zone low key", 0, 127)
        _integer(self.key_high, "zone high key", self.key_low, 127)
        _integer(self.velocity_low, "zone low velocity", 1, 127)
        _integer(self.velocity_high, "zone high velocity", self.velocity_low, 127)
        _number(self.tuning_cents, "zone tuning cents", -1200, 1200)
        _number(self.gain, "zone gain", 0, 2)
        _number(self.pan, "zone pan", -1, 1)
        if type(self.envelope) is not VoiceEnvelope:
            raise SequenceError("expected VoiceEnvelope")
        if self.loop is not None:
            if type(self.loop) is not SampleLoop or not self.start <= self.loop.start < self.loop.stop <= self.stop:
                raise SequenceError("loop must lie inside the zone")
        if self.alternate_group is not None:
            _label(self.alternate_group, "alternate group")
        if type(self.reverse) is not bool:
            raise SequenceError("reverse must be Boolean")
        if self.reverse and self.loop is not None:
            raise SequenceError("reverse loop playback is not supported")
        if self.interpolation not in ("nearest", "linear", "sinc16", "sinc32"):
            raise SequenceError("unsupported instrument interpolation")
        if self.trigger not in ("attack", "release"):
            raise SequenceError("unsupported instrument zone trigger")
        if self.trigger == "release" and (self.loop is not None or self.envelope.release):
            raise SequenceError("release-trigger zones must be finite one-shots without a release stage")
        _integer(self.choke_fade, "choke fade frames", 0, 192000)
        if self.choke_group is None and self.choke_fade:
            raise SequenceError("choke fade requires a group")
        if self.choke_group is not None:
            _label(self.choke_group, "choke group")

    def matches(self, key: int, velocity: int) -> bool:
        return self.key_low <= key <= self.key_high and self.velocity_low <= velocity <= self.velocity_high


@dataclass(frozen=True, slots=True)
class InstrumentProgram:
    name: str
    zones: tuple[InstrumentZone, ...]
    gain: float = 1.
    velocity_exponent: float = 1.
    bend_range_cents: float = 200.
    key_tuning_cents: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        _label(self.name, "instrument name")
        _tuple(self.zones, InstrumentZone, "instrument zones", 1, MAX_INSTRUMENT_ZONES)
        if len({zone.name for zone in self.zones}) != len(self.zones):
            raise SequenceError("duplicate zone name")
        _number(self.gain, "instrument gain", 0, 2)
        _number(self.velocity_exponent, "velocity exponent", 0, 4)
        _number(self.bend_range_cents, "pitch bend range", 0, 2400)
        validate_tuning(self.key_tuning_cents)


@dataclass(frozen=True, slots=True)
class InstrumentBank:
    assets: tuple[SourceIdentity, ...]
    programs: tuple[InstrumentProgram, ...]

    def __post_init__(self) -> None:
        _tuple(self.assets, SourceIdentity, "instrument assets", 1, MAX_INSTRUMENT_ASSETS)
        _tuple(self.programs, InstrumentProgram, "instrument programs", 1, MAX_INSTRUMENTS)
        sources = {asset.name: asset for asset in self.assets}
        if len(sources) != len(self.assets) or len({p.name for p in self.programs}) != len(self.programs):
            raise SequenceError("duplicate source or program name")
        if sum(asset.spec.byte_count for asset in self.assets) > MAX_INSTRUMENT_ASSET_BYTES:
            raise AudioLimitError("instrument bank exceeds total source byte budget")
        if sum(len(program.zones) for program in self.programs) > MAX_TOTAL_ZONES:
            raise AudioLimitError("instrument bank exceeds combined zone limit")
        used = set()
        for program in self.programs:
            for zone in program.zones:
                asset = sources.get(zone.source)
                if asset is None or zone.stop > asset.frames:
                    raise SequenceError("zone references missing or out-of-range source")
                used.add(zone.source)
        if used != set(sources):
            raise SequenceError("instrument bank contains unused source")

    def bind(self, sources: Mapping[str, AudioBuffer]) -> dict[str, AudioBuffer]:
        if not isinstance(sources, Mapping) or set(sources) != {asset.name for asset in self.assets}:
            raise SequenceError("instrument source bindings must exactly match bank")
        bound = dict(sources)
        for asset in self.assets:
            asset.verify(bound[asset.name])
        return bound


@dataclass(frozen=True, slots=True)
class InstrumentNote:
    name: str
    part: str
    start_tick: int
    stop_tick: int
    key: int
    velocity: int = 100
    gain: float = 1.
    pan: float = 0.
    chance_per_mille: int = 1000
    curves: tuple[NoteCurve, ...] = ()

    def __post_init__(self) -> None:
        _label(self.name, "note name")
        _label(self.part, "note part")
        _integer(self.start_tick, "note start tick", 0, MAX_TICKS - 1)
        _integer(self.stop_tick, "note stop tick", self.start_tick + 1, MAX_TICKS)
        _integer(self.key, "MIDI key", 0, 127)
        _integer(self.velocity, "MIDI velocity", 1, 127)
        _number(self.gain, "note gain", 0, 2)
        _number(self.pan, "note pan", -1, 1)
        _integer(self.chance_per_mille, "note probability", 0, 1000)
        validate_note_curves(self.curves)


@dataclass(frozen=True, slots=True)
class InstrumentPart:
    name: str
    program: str
    gain: float = 1.
    pan: float = 0.
    transpose: int = 0
    muted: bool = False

    def __post_init__(self) -> None:
        _label(self.name, "part name")
        _label(self.program, "part program")
        _number(self.gain, "part gain", 0, 2)
        _number(self.pan, "part pan", -1, 1)
        _integer(self.transpose, "part transpose", -48, 48)
        if type(self.muted) is not bool:
            raise SequenceError("part muted must be Boolean")


CONTROL_RANGES = {"bend": (-1., 1.), "expression": (0., 1.), "pan": (-1., 1.), "sustain": (0., 1.)}
CONTROL_DEFAULTS = {"bend": 0., "expression": 1., "pan": 0., "sustain": 0.}


@dataclass(frozen=True, slots=True)
class PerformancePoint:
    tick: int
    value: float

    def __post_init__(self) -> None:
        _integer(self.tick, "control tick", 0, MAX_TICKS)
        _number(self.value, "control value", -1, 1)


@dataclass(frozen=True, slots=True)
class PerformanceLane:
    part: str
    control: str
    points: tuple[PerformancePoint, ...]

    def __post_init__(self) -> None:
        _label(self.part, "control part")
        if type(self.control) is not str or self.control not in CONTROL_RANGES:
            raise SequenceError("unsupported performance control")
        _tuple(self.points, PerformancePoint, "control points", 1, MAX_CONTROL_POINTS)
        low, high = CONTROL_RANGES[self.control]
        for point in self.points:
            _number(point.value, self.control, low, high)
        if any(a.tick >= b.tick for a, b in zip(self.points, self.points[1:])):
            raise SequenceError("control ticks must strictly increase")
        if self.control == "sustain" and any(point.value not in (0, 1) for point in self.points):
            raise SequenceError("sustain control must be binary")


@dataclass(frozen=True, slots=True)
class InstrumentScore:
    tempo: TempoMap
    length_ticks: int
    parts: tuple[InstrumentPart, ...]
    notes: tuple[InstrumentNote, ...]
    controls: tuple[PerformanceLane, ...] = ()
    tail_frames: int = 0
    seed: int = 0

    def __post_init__(self) -> None:
        if type(self.tempo) is not TempoMap:
            raise SequenceError("expected score tempo map")
        _integer(self.length_ticks, "score ticks", 1, MAX_TICKS)
        if self.tempo.points[-1].tick >= self.length_ticks:
            raise SequenceError("score tempo changes must lie inside score")
        _tuple(self.parts, InstrumentPart, "score parts", 1, MAX_INSTRUMENTS)
        _tuple(self.notes, InstrumentNote, "score notes", 0, MAX_INSTRUMENT_NOTES)
        _tuple(self.controls, PerformanceLane, "performance lanes", 0, MAX_CONTROL_LANES)
        _integer(self.tail_frames, "score tail frames", 0, MAX_FRAMES)
        _integer(self.seed, "score seed", 0, 2**64 - 1)
        part_map = {part.name: part for part in self.parts}
        if len(part_map) != len(self.parts) or len({note.name for note in self.notes}) != len(self.notes):
            raise SequenceError("duplicate part or note name")
        if len({(lane.part, lane.control) for lane in self.controls}) != len(self.controls):
            raise SequenceError("duplicate performance lane")
        if sum(len(lane.points) for lane in self.controls) > MAX_CONTROL_POINTS:
            raise AudioLimitError("combined performance control point budget exceeded")
        if sum(len(curve.points) for note in self.notes for curve in note.curves) > MAX_SCORE_CURVE_POINTS:
            raise AudioLimitError("combined note expression point budget exceeded")
        for note in self.notes:
            if note.part not in part_map or note.stop_tick > self.length_ticks:
                raise SequenceError("note refers to missing part or exceeds score")
            _integer(note.key + part_map[note.part].transpose, "transposed key", 0, 127)
        for lane in self.controls:
            if lane.part not in part_map or lane.points[-1].tick > self.length_ticks:
                raise SequenceError("control lane refers to missing part or exceeds score")


@dataclass(frozen=True, slots=True)
class InstrumentRenderOptions:
    sample_rate: int = 24000
    channels: int = 2
    master_gain: float = .5
    allow_unmapped: bool = False

    def __post_init__(self) -> None:
        check_rate(self.sample_rate)
        _integer(self.channels, "output channels", 1, 2)
        _number(self.master_gain, "instrument master gain", 0, 2)
        if type(self.allow_unmapped) is not bool:
            raise SequenceError("allow_unmapped must be Boolean")

    def spec(self, frames: int) -> AudioSpec:
        return AudioSpec(self.sample_rate, AudioLayout.for_channels(self.channels), frames)
