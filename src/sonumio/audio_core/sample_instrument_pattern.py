"""Reusable pitched-note patterns compiled to the existing instrument score.

Patterns own local ticks and optional stepwise performance controls. A
placement instantiates them on a target part, with bounded repeats and
transformations. Control ownership is explicit: overlapping placements
may layer notes, but may not compete for the same part/controller lane.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
from hashlib import sha256

from .errors import AudioLimitError
from .sample_instrument_expression import NoteCurve, MAX_SCORE_CURVE_POINTS
from .sample_instrument_model import (CONTROL_DEFAULTS, MAX_CONTROL_POINTS, MAX_CONTROL_LANES,
    MAX_INSTRUMENTS, MAX_INSTRUMENT_NOTES, InstrumentNote, InstrumentPart, InstrumentScore,
    PerformanceLane, PerformancePoint)
from .sample_sequence import (MAX_FRAMES, MAX_TICKS, SequenceError, TempoMap,
    _integer, _label, _number, _round_frame, _tuple)

MAX_PATTERNS = 128
MAX_PATTERN_NOTES = 512
MAX_PATTERN_PLACEMENTS = 1024
MAX_PATTERN_REPEATS = 128
MAX_PATTERN_OCCURRENCES = 8192


@dataclass(frozen=True, slots=True)
class PatternNote:
    name: str
    start_tick: int
    stop_tick: int
    key: int
    velocity: int = 100
    gain: float = 1.
    pan: float = 0.
    chance_per_mille: int = 1000
    curves: tuple[NoteCurve, ...] = ()

    def __post_init__(self) -> None:
        InstrumentNote(self.name, "validation", self.start_tick, self.stop_tick, self.key,
                       self.velocity, self.gain, self.pan, self.chance_per_mille, self.curves)

    def instantiate(self, part: str, name: str, tick: int, *, transpose: int = 0,
                    velocity_percent: int = 100, gain: float = 1., pan: float = 0.) -> InstrumentNote:
        velocity = min(127, max(1, _round_frame(Fraction(self.velocity * velocity_percent, 100))))
        return InstrumentNote(name, part, tick + self.start_tick, tick + self.stop_tick,
            self.key + transpose, velocity, self.gain * gain, self.pan + pan, self.chance_per_mille, self.curves)


@dataclass(frozen=True, slots=True)
class PatternControl:
    control: str
    points: tuple[PerformancePoint, ...]

    def __post_init__(self) -> None:
        PerformanceLane("validation", self.control, self.points)


@dataclass(frozen=True, slots=True)
class InstrumentPattern:
    name: str
    length_ticks: int
    notes: tuple[PatternNote, ...] = ()
    controls: tuple[PatternControl, ...] = ()

    def __post_init__(self) -> None:
        _label(self.name, "instrument pattern name")
        _integer(self.length_ticks, "pattern length", 1, MAX_TICKS)
        _tuple(self.notes, PatternNote, "pattern notes", 0, MAX_PATTERN_NOTES)
        _tuple(self.controls, PatternControl, "pattern controls", 0, len(CONTROL_DEFAULTS))
        if not self.notes and not self.controls:
            raise SequenceError("empty instrument pattern")
        if len({note.name for note in self.notes}) != len(self.notes):
            raise SequenceError("duplicate local pattern note name")
        if len({lane.control for lane in self.controls}) != len(self.controls):
            raise SequenceError("duplicate local pattern controller")
        if any(note.stop_tick > self.length_ticks for note in self.notes):
            raise SequenceError("pattern note exceeds local length")
        if any(lane.points[-1].tick >= self.length_ticks for lane in self.controls):
            raise SequenceError("pattern controls must be inside half-open local interval")


@dataclass(frozen=True, slots=True)
class InstrumentPatternPlacement:
    name: str
    pattern: str
    part: str
    tick: int
    repeats: int = 1
    stride_ticks: int | None = None
    transpose: int = 0
    velocity_percent: int = 100
    gain: float = 1.
    pan: float = 0.
    muted: bool = False

    def __post_init__(self) -> None:
        _label(self.name, "instrument pattern placement")
        _label(self.pattern, "placed pattern")
        _label(self.part, "placed part")
        _integer(self.tick, "pattern placement start", 0, MAX_TICKS - 1)
        _integer(self.repeats, "pattern repeat count", 1, MAX_PATTERN_REPEATS)
        if self.stride_ticks is not None:
            _integer(self.stride_ticks, "pattern repeat stride", 1, MAX_TICKS)
        _integer(self.transpose, "placement transpose", -48, 48)
        _integer(self.velocity_percent, "placement velocity percent", 1, 400)
        _number(self.gain, "placement gain", 0, 2)
        _number(self.pan, "placement pan", -1, 1)
        if type(self.muted) is not bool:
            raise SequenceError("placement muted must be Boolean")


@dataclass(frozen=True, slots=True)
class InstrumentPatternPlan:
    tempo: TempoMap
    length_ticks: int
    parts: tuple[InstrumentPart, ...]
    patterns: tuple[InstrumentPattern, ...]
    placements: tuple[InstrumentPatternPlacement, ...]
    base_notes: tuple[InstrumentNote, ...] = ()
    base_controls: tuple[PerformanceLane, ...] = ()
    tail_frames: int = 0
    seed: int = 0

    def __post_init__(self) -> None:
        InstrumentScore(self.tempo, self.length_ticks, self.parts, self.base_notes,
                        self.base_controls, self.tail_frames, self.seed)
        _tuple(self.patterns, InstrumentPattern, "instrument patterns", 1, MAX_PATTERNS)
        _tuple(self.placements, InstrumentPatternPlacement, "instrument pattern placements", 0, MAX_PATTERN_PLACEMENTS)
        patterns = {p.name: p for p in self.patterns}
        parts = {part.name for part in self.parts}
        if len(patterns) != len(self.patterns) or len({p.name for p in self.placements}) != len(self.placements):
            raise SequenceError("duplicate pattern or placement identity")
        if sum(len(p.notes) for p in self.patterns) > MAX_INSTRUMENT_NOTES:
            raise AudioLimitError("stored pattern note budget exceeded")
        if sum(len(lane.points) for p in self.patterns for lane in p.controls) > MAX_CONTROL_POINTS:
            raise AudioLimitError("stored pattern control budget exceeded")
        if sum(len(curve.points) for pattern in self.patterns for note in pattern.notes for curve in note.curves) > MAX_SCORE_CURVE_POINTS:
            raise AudioLimitError("stored pattern expression budget exceeded")
        occurrences = expanded_notes = expanded_controls = expanded_curves = 0
        for placement in self.placements:
            pattern = patterns.get(placement.pattern)
            if pattern is None or placement.part not in parts:
                raise SequenceError("pattern placement refers to missing pattern or part")
            stride = placement.stride_ticks or pattern.length_ticks
            if placement.tick + (placement.repeats - 1) * stride + pattern.length_ticks > self.length_ticks:
                raise SequenceError("placed pattern extends beyond arrangement")
            if not placement.muted:
                occurrences += placement.repeats
                expanded_notes += placement.repeats * len(pattern.notes)
                expanded_curves += placement.repeats * sum(len(curve.points) for note in pattern.notes for curve in note.curves)
                expanded_controls += placement.repeats * sum(len(lane.points) + 2 for lane in pattern.controls)
        if occurrences > MAX_PATTERN_OCCURRENCES:
            raise AudioLimitError("pattern occurrence budget exceeded")
        if expanded_notes + len(self.base_notes) > MAX_INSTRUMENT_NOTES:
            raise AudioLimitError("expanded pattern note budget exceeded")
        if expanded_curves + sum(len(curve.points) for note in self.base_notes for curve in note.curves) > MAX_SCORE_CURVE_POINTS:
            raise AudioLimitError("expanded pattern note expression exceeds budget")
        if expanded_controls + sum(len(lane.points) for lane in self.base_controls) > MAX_CONTROL_POINTS:
            raise AudioLimitError("expanded pattern control budget exceeded")


@dataclass(frozen=True, slots=True)
class PatternNoteOrigin:
    note: str
    placement: str
    pattern: str
    local_note: str
    repeat: int


@dataclass(frozen=True, slots=True)
class PatternOccurrence:
    placement: str
    pattern: str
    part: str
    repeat: int
    start: int
    stop: int
    notes: int
    controls: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CompiledInstrumentPatterns:
    score: InstrumentScore
    occurrences: tuple[PatternOccurrence, ...]
    note_origins: tuple[PatternNoteOrigin, ...]
    muted_placements: tuple[str, ...]

    def summary(self, *, include_origins: bool = False) -> dict:
        result = {"protocol": "sonumio-instrument-pattern-compilation-v1", "parts": len(self.score.parts),
            "notes": len(self.score.notes), "controller_lanes": len(self.score.controls),
            "occurrences": [asdict(row) for row in self.occurrences], "muted_placements": list(self.muted_placements),
            "expanded_note_count": len(self.note_origins), "source_audio_changed": False,
            "pcm_rendered": False, "probability_evaluated": False}
        if include_origins:
            result["note_origins"] = [asdict(row) for row in self.note_origins]
        return result


def _note_id(placement: str, repeat: int, local: str) -> str:
    # Use length-independent identities so long author-provided names and
    # punctuation cannot produce ambiguous concatenation collisions.
    material = f"{placement}:{repeat}:{local}".encode("ascii")
    return "pattern-" + sha256(material).hexdigest()[:48]


def _compile_lane(part: str, control: str, windows: list[tuple[int, int, PatternControl]],
                  base: PerformanceLane | None) -> PerformanceLane:
    # A controller with base automation has an explicitly reserved owner.
    # Mixing that with pattern-local resets would erase authored state.
    if base is not None and windows:
        raise SequenceError(f"pattern controller conflicts with base lane: {part}/{control}")
    if base is not None:
        return base
    default = CONTROL_DEFAULTS[control]
    output: dict[int, float] = {}
    prior_stop = -1
    for start, stop, lane in sorted(windows, key=lambda row: row[0]):
        if start < prior_stop:
            raise SequenceError(f"overlapping pattern controller intervals: {part}/{control}")
        # At adjacent intervals, the next interval's initial value takes
        # precedence over the preceding end reset at the same exact tick.
        output[start] = default
        output.update((start + point.tick, point.value) for point in lane.points)
        output[stop] = default
        prior_stop = stop
    # Remove only consecutive redundant values. This preserves the exact
    # stepwise signal including its implicit state before the first point.
    points = []
    previous = default
    for tick, value in sorted(output.items()):
        if value != previous:
            points.append(PerformancePoint(tick, value))
            previous = value
    if not points:
        points.append(PerformancePoint(0, default))
    return PerformanceLane(part, control, tuple(points))


def compile_instrument_patterns(plan: InstrumentPatternPlan) -> CompiledInstrumentPatterns:
    if type(plan) is not InstrumentPatternPlan:
        raise SequenceError("expected instrument pattern plan")
    patterns = {pattern.name: pattern for pattern in plan.patterns}
    notes = list(plan.base_notes)
    names = {note.name for note in notes}
    origins, occurrences, muted = [], [], []
    controls: dict[tuple[str, str], list[tuple[int, int, PatternControl]]] = {}
    for placement in sorted(plan.placements, key=lambda item: (item.tick, item.name)):
        pattern = patterns[placement.pattern]
        if placement.muted:
            muted.append(placement.name)
            continue
        stride = placement.stride_ticks or pattern.length_ticks
        for repeat in range(placement.repeats):
            start = placement.tick + repeat * stride
            stop = start + pattern.length_ticks
            occurrences.append(PatternOccurrence(placement.name, pattern.name, placement.part, repeat,
                start, stop, len(pattern.notes), tuple(sorted(lane.control for lane in pattern.controls))))
            for note in pattern.notes:
                name = _note_id(placement.name, repeat, note.name)
                if name in names:
                    raise SequenceError("expanded note identity collision")
                names.add(name)
                notes.append(note.instantiate(placement.part, name, start, transpose=placement.transpose,
                    velocity_percent=placement.velocity_percent, gain=placement.gain, pan=placement.pan))
                origins.append(PatternNoteOrigin(name, placement.name, pattern.name, note.name, repeat))
            for lane in pattern.controls:
                controls.setdefault((placement.part, lane.control), []).append((start, stop, lane))
    base = {(lane.part, lane.control): lane for lane in plan.base_controls}
    lane_keys = sorted(set(base) | set(controls))
    if len(lane_keys) > MAX_CONTROL_LANES:
        raise AudioLimitError("expanded pattern controller lane count exceeds budget")
    lanes = tuple(_compile_lane(part, control, controls.get((part, control), []), base.get((part, control)))
                  for part, control in lane_keys)
    score = InstrumentScore(plan.tempo, plan.length_ticks, plan.parts,
        tuple(sorted(notes, key=lambda note: (note.start_tick, note.part, note.name))), lanes, plan.tail_frames, plan.seed)
    return CompiledInstrumentPatterns(score, tuple(sorted(occurrences, key=lambda row: (row.start,row.placement,row.repeat))),
        tuple(sorted(origins, key=lambda row: row.note)), tuple(muted))
