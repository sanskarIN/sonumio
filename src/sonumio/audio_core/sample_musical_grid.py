"""Meter-aware musical addresses and step-grid compilation.

Bars and beats are one-based, ticks within a beat are zero-based. Meter
changes occur only at bar boundaries. Every division must be exactly
representable on the sequence PPQ clock; no implicit timing rounding is
performed. Tempo and sample-frame rounding remain in the sequence compiler.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import asdict, dataclass

from .sample_sequence import (
    MAX_PATTERNS, MAX_PLACEMENTS, MAX_STEPS, MAX_TEMPOS, MAX_TICKS,
    Pattern, Placement, SequenceError, SequencePlan, Step, TempoMap, TempoPoint,
    _integer, _label, _number,
)
from .sample_sequence_io import _array, _object
from .sample_sequence_project import _decode, _json

MAX_BARS = 100_000
MAX_METER_CHANGES = 256
MAX_GRID_SLOTS = 16_384
MAX_GRID_LANES = 128
MAX_SCORE_BYTES = 4 * 1024 * 1024
SCORE_FORMAT = "sonumio-grid-score-v1"
DENOMINATORS = (1, 2, 4, 8, 16, 32)


@dataclass(frozen=True, slots=True)
class MeterChange:
    bar: int
    numerator: int
    denominator: int

    def __post_init__(self) -> None:
        _integer(self.bar, "meter bar", 1, MAX_BARS)
        _integer(self.numerator, "meter numerator", 1, 32)
        if type(self.denominator) is not int or self.denominator not in DENOMINATORS:
            raise SequenceError("meter denominator must be a supported power of two")

    def beat_ticks(self, ppq: int) -> int:
        _integer(ppq, "ticks per quarter", 1, 9600)
        if (ppq * 4) % self.denominator:
            raise SequenceError("meter beat cannot be represented exactly at this PPQ")
        return ppq * 4 // self.denominator

    def bar_ticks(self, ppq: int) -> int:
        return self.numerator * self.beat_ticks(ppq)


@dataclass(frozen=True, slots=True)
class MusicalPosition:
    bar: int
    beat: int = 1
    tick: int = 0

    def __post_init__(self) -> None:
        _integer(self.bar, "position bar", 1, MAX_BARS + 1)
        _integer(self.beat, "position beat", 1, 32)
        _integer(self.tick, "position tick", 0, 38400 - 1)


@dataclass(frozen=True, slots=True)
class MeterMap:
    ppq: int
    changes: tuple[MeterChange, ...]

    def __post_init__(self) -> None:
        _integer(self.ppq, "ticks per quarter", 1, 9600)
        if (type(self.changes) is not tuple or not 1 <= len(self.changes) <= MAX_METER_CHANGES
                or any(type(m) is not MeterChange for m in self.changes)):
            raise SequenceError("expected bounded meter change table")
        if self.changes[0].bar != 1 or any(a.bar >= b.bar for a, b in zip(self.changes, self.changes[1:])):
            raise SequenceError("meter changes must start at bar one and increase strictly")
        for meter in self.changes:
            meter.beat_ticks(self.ppq)
        # Check cumulative meter positions before allowing a clock to exist.
        origin = 0
        for a, b in zip(self.changes, self.changes[1:]):
            origin += (b.bar - a.bar) * a.bar_ticks(self.ppq)
            if origin >= MAX_TICKS:
                raise SequenceError("meter change exceeds sequence tick budget")

    def clock(self) -> MeterClock:
        return MeterClock(self)


class MeterClock:
    """Exact bar/tick indexing across piecewise-constant time signatures."""

    __slots__ = ("_map", "_bars", "_origins", "_lengths")

    def __init__(self, meter: MeterMap) -> None:
        if type(meter) is not MeterMap:
            raise SequenceError("expected MeterMap")
        self._map = meter
        self._bars = tuple(m.bar for m in meter.changes)
        self._lengths = tuple(m.bar_ticks(meter.ppq) for m in meter.changes)
        origins = [0]
        for i in range(1, len(self._bars)):
            origins.append(origins[-1] + (self._bars[i] - self._bars[i - 1]) * self._lengths[i - 1])
        self._origins = tuple(origins)

    def meter_at_bar(self, bar: int) -> MeterChange:
        _integer(bar, "bar", 1, MAX_BARS + 1)
        return self._map.changes[bisect_right(self._bars, bar) - 1]

    def bar_start(self, bar: int) -> int:
        _integer(bar, "bar", 1, MAX_BARS + 1)
        i = bisect_right(self._bars, bar) - 1
        tick = self._origins[i] + (bar - self._bars[i]) * self._lengths[i]
        return _integer(tick, "bar start tick", 0, MAX_TICKS)

    def tick_at(self, position: MusicalPosition) -> int:
        if type(position) is not MusicalPosition:
            raise SequenceError("expected MusicalPosition")
        meter = self.meter_at_bar(position.bar)
        beat_ticks = meter.beat_ticks(self._map.ppq)
        _integer(position.beat, "beat in current meter", 1, meter.numerator)
        _integer(position.tick, "tick in current beat", 0, beat_ticks - 1)
        tick = self.bar_start(position.bar) + (position.beat - 1) * beat_ticks + position.tick
        return _integer(tick, "musical position tick", 0, MAX_TICKS)

    def position_at(self, tick: int) -> MusicalPosition:
        _integer(tick, "musical tick", 0, MAX_TICKS)
        i = bisect_right(self._origins, tick) - 1
        bar_offset, within = divmod(tick - self._origins[i], self._lengths[i])
        bar = self._bars[i] + bar_offset
        beat_ticks = self._map.changes[i].beat_ticks(self._map.ppq)
        beat, sub = divmod(within, beat_ticks)
        return MusicalPosition(bar, beat + 1, sub)

    def subdivision_tick(self, bar: int, beat: int, division: int, index: int) -> int:
        """Resolve a zero-based equal beat subdivision without fractional ticks."""
        meter = self.meter_at_bar(bar)
        ticks = meter.beat_ticks(self._map.ppq)
        _integer(division, "beat division", 1, ticks)
        _integer(index, "subdivision index", 0, division - 1)
        if ticks % division:
            raise SequenceError("beat subdivision is not exactly representable at this PPQ")
        return self.tick_at(MusicalPosition(bar, beat, index * (ticks // division)))


@dataclass(frozen=True, slots=True)
class GridHit:
    slot: int
    velocity: float = 1.
    rate: float = 1.
    reverse: bool = False
    pan: float = 0.
    fade_frames: int = 8
    chance_per_mille: int = 1000
    offset_ticks: int = 0

    def __post_init__(self) -> None:
        _integer(self.slot, "grid hit slot", 0, MAX_GRID_SLOTS - 1)
        # Reuse the authoritative step value contract.
        Step(0, 0, self.velocity, self.rate, self.reverse, self.pan,
             self.fade_frames, self.chance_per_mille, self.offset_ticks)

    def step(self, grid_ticks: int, slice_index: int) -> Step:
        _integer(grid_ticks, "grid ticks", 1, MAX_TICKS)
        return Step(self.slot * grid_ticks, slice_index, self.velocity, self.rate,
                    self.reverse, self.pan, self.fade_frames, self.chance_per_mille, self.offset_ticks)


@dataclass(frozen=True, slots=True)
class GridLane:
    slice_index: int
    hits: tuple[GridHit, ...]

    def __post_init__(self) -> None:
        _integer(self.slice_index, "lane slice index", 0, 1023)
        if (type(self.hits) is not tuple or len(self.hits) > MAX_STEPS
                or any(type(h) is not GridHit for h in self.hits)):
            raise SequenceError("expected bounded grid lane hits")
        if len({h.slot for h in self.hits}) != len(self.hits):
            raise SequenceError("duplicate hit slot within one lane")


@dataclass(frozen=True, slots=True)
class GridPattern:
    name: str
    length_ticks: int
    grid_ticks: int
    lanes: tuple[GridLane, ...]
    swing_delay_ticks: int = 0

    def __post_init__(self) -> None:
        _label(self.name, "grid pattern name")
        _integer(self.length_ticks, "pattern length", 1, MAX_TICKS)
        _integer(self.grid_ticks, "grid ticks", 1, self.length_ticks)
        _integer(self.swing_delay_ticks, "swing delay", 0, self.grid_ticks - 1)
        if self.length_ticks % self.grid_ticks:
            raise SequenceError("grid does not divide pattern length exactly")
        if self.slots > MAX_GRID_SLOTS:
            raise SequenceError("pattern exceeds grid slot budget")
        if (type(self.lanes) is not tuple or len(self.lanes) > MAX_GRID_LANES
                or any(type(lane) is not GridLane for lane in self.lanes)):
            raise SequenceError("expected bounded grid lanes")
        if len({lane.slice_index for lane in self.lanes}) != len(self.lanes):
            raise SequenceError("duplicate slice lane")
        if sum(len(lane.hits) for lane in self.lanes) > MAX_STEPS:
            raise SequenceError("grid pattern exceeds step budget")
        if any(hit.slot >= self.slots for lane in self.lanes for hit in lane.hits):
            raise SequenceError("grid hit outside pattern slots")
        self.compile()  # Validate swing and microtiming boundaries immediately.

    @property
    def slots(self) -> int:
        return self.length_ticks // self.grid_ticks

    def compile(self) -> Pattern:
        # Stable sort by slot then slice index; lane order does not alter
        # random step identity. Adding an earlier step still changes indices.
        steps = tuple(hit.step(self.grid_ticks, lane.slice_index)
                      for _, _, lane, hit in sorted(
                          ((hit.slot, lane.slice_index, lane, hit)
                           for lane in self.lanes for hit in lane.hits), key=lambda item: item[:2]))
        return Pattern(self.name, self.length_ticks, steps, self.grid_ticks, self.swing_delay_ticks)


@dataclass(frozen=True, slots=True)
class ScoreTempo:
    at: MusicalPosition
    milli_bpm: int

    def __post_init__(self) -> None:
        if type(self.at) is not MusicalPosition:
            raise SequenceError("expected tempo musical position")
        _integer(self.milli_bpm, "tempo milli-BPM", 20_000, 400_000)


@dataclass(frozen=True, slots=True)
class ScorePlacement:
    name: str
    pattern: str
    at: MusicalPosition
    repeats: int = 1
    gain: float = 1.

    def __post_init__(self) -> None:
        if type(self.at) is not MusicalPosition:
            raise SequenceError("expected placement musical position")
        # Validate names, repeat count and gain with the existing contract.
        Placement(self.name, self.pattern, 0, self.repeats, self.gain)


@dataclass(frozen=True, slots=True)
class GridScore:
    meter: MeterMap
    bars: int
    tempo: tuple[ScoreTempo, ...]
    patterns: tuple[GridPattern, ...]
    placements: tuple[ScorePlacement, ...]
    seed: int = 0

    def __post_init__(self) -> None:
        if type(self.meter) is not MeterMap:
            raise SequenceError("expected score meter")
        _integer(self.bars, "score bars", 1, MAX_BARS)
        _integer(self.seed, "score seed", 0, 2**64 - 1)
        if self.meter.changes[-1].bar > self.bars:
            raise SequenceError("meter change lies outside score")
        for values, kind, lower, upper in ((self.tempo, ScoreTempo, 1, MAX_TEMPOS),
                                          (self.patterns, GridPattern, 1, MAX_PATTERNS),
                                          (self.placements, ScorePlacement, 0, MAX_PLACEMENTS)):
            if type(values) is not tuple or not lower <= len(values) <= upper or any(type(v) is not kind for v in values):
                raise SequenceError(f"invalid score {kind.__name__} table")
        self.compile()

    def compile(self) -> SequencePlan:
        clock = self.meter.clock()
        length = clock.bar_start(self.bars + 1)
        tempo = TempoMap(self.meter.ppq, tuple(TempoPoint(clock.tick_at(t.at), t.milli_bpm) for t in self.tempo))
        placements = tuple(Placement(p.name, p.pattern, clock.tick_at(p.at), p.repeats, p.gain) for p in self.placements)
        return SequencePlan(tempo, length, tuple(p.compile() for p in self.patterns), placements, self.seed)


def _position(raw: object) -> MusicalPosition:
    return MusicalPosition(**_object(raw, {"bar"}, {"beat", "tick"}, "musical position"))


def _grid_pattern(raw: object) -> GridPattern:
    obj = _object(raw, {"name", "length_ticks", "grid_ticks", "lanes"}, {"swing_delay_ticks"}, "grid pattern")
    lanes = []
    for item in _array(obj["lanes"], MAX_GRID_LANES, "grid lanes"):
        lane = _object(item, {"slice_index", "hits"}, set(), "grid lane")
        hits = tuple(GridHit(**_object(hit, {"slot"}, {"velocity", "rate", "reverse", "pan", "fade_frames",
                                                      "chance_per_mille", "offset_ticks"}, "grid hit"))
                     for hit in _array(lane["hits"], MAX_STEPS, "grid hits"))
        lanes.append(GridLane(lane["slice_index"], hits))
    return GridPattern(obj["name"], obj["length_ticks"], obj["grid_ticks"], tuple(lanes), obj.get("swing_delay_ticks", 0))


def parse_score_object(raw: object) -> GridScore:
    obj = _object(raw, {"format", "meter", "bars", "tempo", "patterns", "placements"}, {"seed"}, "grid score")
    if obj["format"] != SCORE_FORMAT:
        raise SequenceError("unsupported grid score format")
    meter = _object(obj["meter"], {"ppq", "changes"}, set(), "meter map")
    changes = tuple(MeterChange(**_object(item, {"bar", "numerator", "denominator"}, set(), "meter change"))
                    for item in _array(meter["changes"], MAX_METER_CHANGES, "meter changes"))
    tempos = []
    for item in _array(obj["tempo"], MAX_TEMPOS, "score tempos"):
        t = _object(item, {"at", "milli_bpm"}, set(), "score tempo")
        tempos.append(ScoreTempo(_position(t["at"]), t["milli_bpm"]))
    placements = []
    for item in _array(obj["placements"], MAX_PLACEMENTS, "score placements"):
        p = _object(item, {"name", "pattern", "at"}, {"repeats", "gain"}, "score placement")
        placements.append(ScorePlacement(p["name"], p["pattern"], _position(p["at"]), p.get("repeats", 1), p.get("gain", 1.)))
    patterns = tuple(_grid_pattern(item) for item in _array(obj["patterns"], MAX_PATTERNS, "score patterns"))
    return GridScore(MeterMap(meter["ppq"], changes), obj["bars"], tuple(tempos), patterns, tuple(placements), obj.get("seed", 0))


def parse_grid_score(data: bytes) -> GridScore:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_SCORE_BYTES:
        raise SequenceError("grid score exceeds byte budget or is empty")
    return parse_score_object(_decode(data))


def encode_grid_score(score: GridScore) -> bytes:
    if type(score) is not GridScore:
        raise SequenceError("expected GridScore")
    data = _json({"format": SCORE_FORMAT, **asdict(score)})
    if len(data) > MAX_SCORE_BYTES:
        raise SequenceError("grid score exceeds byte budget")
    return data
