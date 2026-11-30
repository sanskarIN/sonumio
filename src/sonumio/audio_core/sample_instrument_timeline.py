"""Tick-domain arrangement editing for expressive instrument scores.

The edits preserve authored control/tempo geometry outside changed intervals.
They do not preserve DSP state, round-robin history or envelope phase across
new note boundaries. Frame-exact audio excerpts belong to regional rendering.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, replace
from fractions import Fraction

from .sample_instrument_model import CONTROL_DEFAULTS, InstrumentScore, PerformanceLane, PerformancePoint
from .sample_instrument_note_edit import _round_fraction
from .sample_sequence import MAX_TICKS, SequenceError, TempoMap, TempoPoint, _integer


@dataclass(frozen=True, slots=True)
class TimelineEdit:
    score: InstrumentScore
    kind: str
    original_length: int
    removed_notes: tuple[str, ...] = ()
    clipped_notes: tuple[str, ...] = ()
    moved_notes: tuple[str, ...] = ()

    def as_dict(self) -> dict:
        return {"kind": self.kind, "original_length_ticks": self.original_length,
                "length_ticks": self.score.length_ticks, "removed_notes": list(self.removed_notes),
                "clipped_notes": list(self.clipped_notes), "moved_notes": list(self.moved_notes),
                "audio_state_preserved": False, "notes_recompiled_on_render": True}


def _value_at(points, tick: int, default):
    positions = tuple(point.tick for point in points)
    index = bisect_right(positions, tick) - 1
    if index < 0:
        return default
    point = points[index]
    return point.milli_bpm if type(point) is TempoPoint else point.value


def _compress(values: dict[int, int | float], *, default=None) -> tuple[tuple[int, int | float], ...]:
    result = []
    previous = default
    for tick, value in sorted(values.items()):
        if value != previous:
            result.append((tick, value))
            previous = value
    return tuple(result)


def _tempo_from(values: dict[int, int], ppq: int, length: int) -> TempoMap:
    result = _compress({tick: value for tick, value in values.items() if tick < length})
    return TempoMap(ppq, tuple(TempoPoint(tick, value) for tick, value in result))


def _lane_from(lane: PerformanceLane, values: dict[int, float], length: int) -> PerformanceLane | None:
    compressed = _compress({tick: value for tick, value in values.items() if tick <= length},
                           default=CONTROL_DEFAULTS[lane.control])
    if not compressed:
        return None
    return replace(lane, points=tuple(PerformancePoint(tick, value) for tick, value in compressed))


def insert_score_ticks(score: InstrumentScore, at: int, ticks: int, *, crossing: str = "reject") -> TimelineEdit:
    """Insert blank ticks; optionally extend notes already held across the cut.

    The new interval holds the tempo/control state immediately before the
    insertion. At tick zero, the initial tempo is used and controls start at
    their defaults; original events then occur at the shifted boundary.
    """
    if type(score) is not InstrumentScore:
        raise SequenceError("expected instrument score")
    _integer(at, "insertion tick", 0, score.length_ticks)
    _integer(ticks, "inserted ticks", 1, MAX_TICKS - score.length_ticks)
    if crossing not in ("reject", "hold"):
        raise SequenceError("unknown insertion crossing policy")
    notes, moved, clipped = [], [], []
    for note in score.notes:
        if note.start_tick >= at:
            notes.append(replace(note, start_tick=note.start_tick + ticks, stop_tick=note.stop_tick + ticks))
            moved.append(note.name)
        elif note.stop_tick > at:
            if crossing == "reject":
                raise SequenceError("insertion crosses a held note; choose hold explicitly")
            notes.append(replace(note, stop_tick=note.stop_tick + ticks))
            clipped.append(note.name)
        else:
            notes.append(note)
    length = score.length_ticks + ticks
    tempos = {point.tick if point.tick < at else point.tick + ticks: point.milli_bpm for point in score.tempo.points}
    tempos[0] = score.tempo.points[0].milli_bpm
    tempo = _tempo_from(tempos, score.tempo.ppq, length)
    controls = []
    for lane in score.controls:
        values = {point.tick if point.tick < at else point.tick + ticks: point.value for point in lane.points}
        result = _lane_from(lane, values, length)
        if result is not None:
            controls.append(result)
    new = replace(score, length_ticks=length, tempo=tempo, notes=tuple(notes), controls=tuple(controls))
    return TimelineEdit(new, "insert", score.length_ticks, clipped_notes=tuple(clipped), moved_notes=tuple(moved))


def delete_score_ticks(score: InstrumentScore, start: int, stop: int, *, crossing: str = "reject") -> TimelineEdit:
    """Ripple-delete a half-open interval and explicitly join surviving notes.

    Notes fully inside are removed. In clip mode, crossing notes are shortened
    or moved to the splice; notes spanning the entire cut remain one note.
    Tempo and step controls resume the original state at stop.
    """
    if type(score) is not InstrumentScore:
        raise SequenceError("expected instrument score")
    _integer(start, "deletion start", 0, score.length_ticks - 1)
    _integer(stop, "deletion stop", start + 1, score.length_ticks)
    if stop - start == score.length_ticks:
        raise SequenceError("deletion cannot remove entire score")
    if crossing not in ("reject", "clip"):
        raise SequenceError("unknown deletion crossing policy")
    amount = stop - start
    length = score.length_ticks - amount
    notes, moved, removed, clipped = [], [], [], []
    for note in score.notes:
        a, b = note.start_tick, note.stop_tick
        if b <= start:
            notes.append(note)
        elif a >= stop:
            notes.append(replace(note, start_tick=a - amount, stop_tick=b - amount))
            moved.append(note.name)
        elif a >= start and b <= stop:
            removed.append(note.name)
        else:
            if crossing == "reject":
                raise SequenceError("deletion crosses a note boundary; choose clip explicitly")
            new_start = a if a < start else start
            new_stop = b - amount if b >= stop else start
            if new_start >= new_stop:
                removed.append(note.name)
            else:
                notes.append(replace(note, start_tick=new_start, stop_tick=new_stop))
                clipped.append(note.name)
                if new_start != a:
                    moved.append(note.name)
    tempos = {point.tick if point.tick < start else point.tick - amount: point.milli_bpm
              for point in score.tempo.points if point.tick < start or point.tick >= stop}
    if start < length:
        tempos[start] = _value_at(score.tempo.points, stop, score.tempo.points[0].milli_bpm)
    tempo = _tempo_from(tempos, score.tempo.ppq, length)
    controls = []
    for lane in score.controls:
        values = {point.tick if point.tick < start else point.tick - amount: point.value
                  for point in lane.points if point.tick < start or point.tick >= stop}
        values[start] = _value_at(lane.points, stop, CONTROL_DEFAULTS[lane.control])
        result = _lane_from(lane, values, length)
        if result is not None:
            controls.append(result)
    new = replace(score, length_ticks=length, tempo=tempo, notes=tuple(notes), controls=tuple(controls))
    return TimelineEdit(new, "delete", score.length_ticks, tuple(removed), tuple(clipped), tuple(moved))


def extract_score_ticks(score: InstrumentScore, start: int, stop: int, *, crossing: str = "reject",
                        tail_frames: int = 0) -> TimelineEdit:
    """Copy a musical interval to a standalone score, with rebased controls.

    Clip policy retriggers surviving crossing notes at the new start; drop
    policy keeps only wholly-contained notes. Use original-region rendering
    when sample-exact preservation of an earlier voice is required.
    """
    if type(score) is not InstrumentScore:
        raise SequenceError("expected instrument score")
    _integer(start, "extraction start", 0, score.length_ticks - 1)
    _integer(stop, "extraction stop", start + 1, score.length_ticks)
    if crossing not in ("reject", "clip", "drop"):
        raise SequenceError("unknown extraction crossing policy")
    length = stop - start
    notes, removed, clipped, moved = [], [], [], []
    for note in score.notes:
        a, b = note.start_tick, note.stop_tick
        if b <= start or a >= stop:
            removed.append(note.name)
            continue
        if a < start or b > stop:
            if crossing == "reject":
                raise SequenceError("extraction crosses a note boundary")
            if crossing == "drop":
                removed.append(note.name)
                continue
            clipped.append(note.name)
        new_a, new_b = max(a, start) - start, min(b, stop) - start
        notes.append(replace(note, start_tick=new_a, stop_tick=new_b))
        if new_a != a:
            moved.append(note.name)
    tempos = {0: _value_at(score.tempo.points, start, score.tempo.points[0].milli_bpm)}
    tempos.update({point.tick - start: point.milli_bpm for point in score.tempo.points if start < point.tick < stop})
    controls = []
    for lane in score.controls:
        values = {0: _value_at(lane.points, start, CONTROL_DEFAULTS[lane.control])}
        values.update({point.tick - start: point.value for point in lane.points if start < point.tick <= stop})
        result = _lane_from(lane, values, length)
        if result is not None:
            controls.append(result)
    new = replace(score, length_ticks=length, tempo=_tempo_from(tempos, score.tempo.ppq, length),
                  notes=tuple(notes), controls=tuple(controls), tail_frames=tail_frames)
    return TimelineEdit(new, "extract", score.length_ticks, tuple(removed), tuple(clipped), tuple(moved))


@dataclass(frozen=True, slots=True)
class PpqConversion:
    score: InstrumentScore
    old_ppq: int
    new_ppq: int
    maximum_error: Fraction
    rounded_positions: int

    def as_dict(self) -> dict:
        return {"old_ppq": self.old_ppq, "new_ppq": self.new_ppq,
                "maximum_error_new_ticks": str(self.maximum_error), "rounded_positions": self.rounded_positions,
                "exact": self.rounded_positions == 0}


def convert_instrument_ppq(score: InstrumentScore, ppq: int, *, allow_rounding: bool = False) -> PpqConversion:
    """Change tick resolution, preserving rational musical timing when possible.

    Differing tempo/control values that collapse onto one tick are rejected
    even when rounding is allowed. Note durations must remain positive.
    """
    if type(score) is not InstrumentScore or type(allow_rounding) is not bool:
        raise SequenceError("invalid PPQ conversion request")
    _integer(ppq, "destination PPQ", 1, 9600)
    ratio = Fraction(ppq, score.tempo.ppq)
    cache = {}
    errors = {}

    def convert(tick: int) -> int:
        if tick not in cache:
            exact = tick * ratio
            rounded = _round_fraction(exact)
            error = abs(exact - rounded)
            if error and not allow_rounding:
                raise SequenceError("PPQ conversion is not exactly representable")
            _integer(rounded, "converted tick", 0, MAX_TICKS)
            cache[tick] = rounded
            errors[tick] = error
        return cache[tick]

    length = convert(score.length_ticks)
    if not length:
        raise SequenceError("PPQ conversion collapses score")
    tempos = {}
    for point in score.tempo.points:
        tick = convert(point.tick)
        if tick >= length:
            raise SequenceError("PPQ conversion moves tempo outside score")
        if tick in tempos and tempos[tick] != point.milli_bpm:
            raise SequenceError("PPQ conversion collapses different tempo values")
        tempos[tick] = point.milli_bpm
    controls = []
    for lane in score.controls:
        values = {}
        for point in lane.points:
            tick = convert(point.tick)
            if tick in values and values[tick] != point.value:
                raise SequenceError("PPQ conversion collapses different control values")
            values[tick] = point.value
        # Unlike timeline splices, preserve redundant authored control points
        # when the conversion is exact, so identity is not changed needlessly.
        controls.append(replace(lane, points=tuple(PerformancePoint(tick, value) for tick, value in sorted(values.items()))))
    notes = []
    for note in score.notes:
        start, stop = convert(note.start_tick), convert(note.stop_tick)
        if start >= stop:
            raise SequenceError("PPQ conversion collapses note duration")
        notes.append(replace(note, start_tick=start, stop_tick=stop))
    tempo = TempoMap(ppq, tuple(TempoPoint(tick, value) for tick, value in sorted(tempos.items())))
    result = replace(score, tempo=tempo, length_ticks=length, notes=tuple(notes), controls=tuple(controls))
    return PpqConversion(result, score.tempo.ppq, ppq, max(errors.values(), default=Fraction(0)),
                         sum(error != 0 for error in errors.values()))
