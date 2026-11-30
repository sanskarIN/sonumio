"""Non-destructive musical arrangement range edits.

Edits act on authored placement spans and tempo ticks, not on decoded audio.
They reject partially intersected placement spans instead of silently
splitting repeating patterns (which would change probability identities).
Inserting empty timeline space does not guarantee acoustic silence: a voice
started before the gap may still have a tail that extends into it.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from bisect import bisect_right
from fractions import Fraction

from .sample_sequence import (
    MAX_TICKS, Pattern, Placement, SequenceError, SequencePlan, Step, TempoMap, TempoPoint,
    _integer, _label,
)
from .sample_sequence_project import SampleProject
from .sample_sequence_tracks import PlacementRoute


@dataclass(frozen=True, slots=True)
class TickRange:
    start: int
    stop: int

    def __post_init__(self) -> None:
        _integer(self.start, "range start", 0, MAX_TICKS - 1)
        _integer(self.stop, "range stop", self.start + 1, MAX_TICKS)

    @property
    def ticks(self) -> int:
        return self.stop - self.start

    def intersects(self, start: int, stop: int) -> bool:
        return start < self.stop and stop > self.start

    def contains(self, start: int, stop: int) -> bool:
        return self.start <= start < stop <= self.stop


@dataclass(frozen=True, slots=True)
class PlacementSpan:
    placement: Placement
    stop_tick: int
    track: str

    @property
    def start_tick(self) -> int:
        return self.placement.start_tick


def placement_spans(project: SampleProject) -> tuple[PlacementSpan, ...]:
    if type(project) is not SampleProject:
        raise SequenceError("expected SampleProject")
    lengths = {p.name: p.length_ticks for p in project.sequence.patterns}
    tracks = {r.placement: r.track for r in project.routes}
    return tuple(PlacementSpan(p, p.start_tick + lengths[p.pattern] * p.repeats, tracks[p.name])
                 for p in project.sequence.placements)


def _check_range(project: SampleProject, region: TickRange) -> None:
    if type(project) is not SampleProject or type(region) is not TickRange:
        raise SequenceError("expected project and tick range")
    if region.stop > project.sequence.length_ticks:
        raise SequenceError("range exceeds arrangement length")


def contained_spans(project: SampleProject, region: TickRange) -> tuple[PlacementSpan, ...]:
    """Select complete placement spans and reject any boundary-straddling span."""
    _check_range(project, region)
    selected = []
    for span in placement_spans(project):
        if region.intersects(span.start_tick, span.stop_tick):
            if not region.contains(span.start_tick, span.stop_tick):
                raise SequenceError(f"range partially intersects placement {span.placement.name}; split explicitly")
            selected.append(span)
    return tuple(selected)


def _check_insertion(project: SampleProject, tick: int, count: int) -> None:
    if type(project) is not SampleProject:
        raise SequenceError("expected SampleProject")
    _integer(tick, "insertion tick", 0, project.sequence.length_ticks)
    _integer(count, "inserted ticks", 1, MAX_TICKS - project.sequence.length_ticks)
    for span in placement_spans(project):
        if span.start_tick < tick < span.stop_tick:
            raise SequenceError(f"insertion crosses placement {span.placement.name}; split explicitly")


def tempo_at(tempo: TempoMap, tick: int) -> int:
    if type(tempo) is not TempoMap:
        raise SequenceError("expected TempoMap")
    _integer(tick, "tempo lookup tick", 0, MAX_TICKS)
    ticks = tuple(p.tick for p in tempo.points)
    return tempo.points[bisect_right(ticks, tick) - 1].milli_bpm


def _tempo_from_dict(ppq: int, points: dict[int, int], length: int) -> TempoMap:
    """Drop redundant consecutive points introduced by range transformations."""
    result = []
    for tick, bpm in sorted(points.items()):
        if tick >= length:
            continue
        if not result or bpm != result[-1].milli_bpm:
            result.append(TempoPoint(tick, bpm))
    return TempoMap(ppq, tuple(result))


def _segment_tempo(tempo: TempoMap, region: TickRange) -> dict[int, int]:
    points = {0: tempo_at(tempo, region.start)}
    points.update({p.tick - region.start: p.milli_bpm for p in tempo.points if region.start < p.tick < region.stop})
    return points


def _insert_tempo(tempo: TempoMap, tick: int, count: int, length: int,
                  inserted: dict[int, int] | None = None) -> TempoMap:
    # Preserve the entire original suffix clock, including a change exactly
    # at the insertion point. The inserted segment has its own tempo policy.
    points = {p.tick: p.milli_bpm for p in tempo.points if p.tick < tick}
    points.update({p.tick + count: p.milli_bpm for p in tempo.points if p.tick >= tick})
    if inserted is None:
        # Hold the tempo immediately to the left (or initial tempo at zero).
        inserted = {0: tempo_at(tempo, max(0, tick - 1))}
    points.update({tick + local: bpm for local, bpm in inserted.items()})
    points[tick + count] = tempo_at(tempo, tick)
    return _tempo_from_dict(tempo.ppq, points, length + count)


def _remove_tempo(tempo: TempoMap, region: TickRange, length: int) -> TempoMap:
    points = {p.tick: p.milli_bpm for p in tempo.points if p.tick < region.start}
    points.update({p.tick - region.ticks: p.milli_bpm for p in tempo.points if p.tick >= region.stop})
    if region.stop < length:
        points[region.start] = tempo_at(tempo, region.stop)
    return _tempo_from_dict(tempo.ppq, points, length - region.ticks)


def _insert(project: SampleProject, tick: int, count: int,
            tempo_segment: dict[int, int] | None = None) -> SampleProject:
    _check_insertion(project, tick, count)
    plan = project.sequence
    tempo = _insert_tempo(plan.tempo, tick, count, plan.length_ticks, tempo_segment)
    placements = tuple(replace(p, start_tick=p.start_tick + count) if p.start_tick >= tick else p
                       for p in plan.placements)
    return replace(project, sequence=replace(plan, length_ticks=plan.length_ticks + count,
                                             tempo=tempo, placements=placements))


def insert_space(project: SampleProject, tick: int, count: int) -> SampleProject:
    """Insert unoccupied authored ticks; shift all later placements and tempo."""
    return _insert(project, tick, count)


def remove_range(project: SampleProject, region: TickRange, *, remove_contents: bool = False) -> SampleProject:
    """Ripple-delete a range, requiring explicit permission to remove placements."""
    _check_range(project, region)
    if type(remove_contents) is not bool:
        raise SequenceError("remove_contents must be boolean")
    if region.ticks == project.sequence.length_ticks:
        raise SequenceError("cannot delete the entire arrangement")
    selected = contained_spans(project, region)
    if selected and not remove_contents:
        raise SequenceError("range contains placements; explicitly allow their removal")
    names = {span.placement.name for span in selected}
    plan = project.sequence
    placements = tuple(replace(p, start_tick=p.start_tick - region.ticks) if p.start_tick >= region.stop else p
                       for p in plan.placements if p.name not in names)
    routes = tuple(r for r in project.routes if r.placement not in names)
    tempo = _remove_tempo(plan.tempo, region, plan.length_ticks)
    return replace(project, sequence=replace(plan, length_ticks=plan.length_ticks - region.ticks,
                                            placements=placements, tempo=tempo), routes=routes)


def extract_range(project: SampleProject, region: TickRange, *, tail_frames: int = 0) -> SampleProject:
    """Create a new arrangement of a complete musical region with local tick zero.

    Source assets and track names stay bound. Independent sample-frame rounding
    on the new clock means this is not guaranteed to be a bit-exact PCM crop.
    Tail frames are an explicit caller choice for voices that extend beyond it.
    """
    selected = contained_spans(project, region)
    names = {span.placement.name for span in selected}
    plan = project.sequence
    placements = tuple(replace(p, start_tick=p.start_tick - region.start) for p in plan.placements if p.name in names)
    routes = tuple(r for r in project.routes if r.placement in names)
    tempo = _tempo_from_dict(plan.tempo.ppq, _segment_tempo(plan.tempo, region), region.ticks)
    return replace(project, sequence=replace(plan, length_ticks=region.ticks, placements=placements, tempo=tempo),
                   routes=routes, tail_frames=tail_frames)


def duplicate_range(project: SampleProject, region: TickRange, at: int, prefix: str,
                    *, copy_tempo: bool = True) -> SampleProject:
    """Insert a copy of complete placements, with fresh probability identities.

    Source positions are interpreted against the original arrangement, even
    when insertion occurs before them. Copying the original tempo segment
    preserves its exact rational duration; absolute sample rounding can differ.
    """
    selected = contained_spans(project, region)
    _check_insertion(project, at, region.ticks)
    _label(prefix, "duplicate name prefix")
    if type(copy_tempo) is not bool:
        raise SequenceError("copy_tempo must be boolean")
    names = {p.name for p in project.sequence.placements}
    additions = []
    routes = []
    for span in selected:
        old = span.placement
        name = f"{prefix}-{old.name}"
        _label(name, "duplicated placement name")
        if name in names:
            raise SequenceError("duplicated placement name collides with existing placement")
        names.add(name)
        additions.append(replace(old, name=name, start_tick=at + old.start_tick - region.start))
        routes.append(PlacementRoute(name, span.track))
    inserted = _insert(project, at, region.ticks, _segment_tempo(project.sequence.tempo, region) if copy_tempo else None)
    sequence = replace(inserted.sequence, placements=(*inserted.sequence.placements, *additions))
    return replace(inserted, sequence=sequence, routes=(*inserted.routes, *routes))


def relocate_range(project: SampleProject, region: TickRange, at: int, *, copy_tempo: bool = True) -> SampleProject:
    """Move a range to an original-coordinate insertion boundary.

    Moving after the original range adjusts the destination after deletion.
    Original placement names, repeat indices and step indices are preserved,
    so unchanged probability decisions remain stable. Other positions shift.
    """
    selected = contained_spans(project, region)
    _integer(at, "relocation destination", 0, project.sequence.length_ticks)
    if type(copy_tempo) is not bool:
        raise SequenceError("copy_tempo must be boolean")
    if region.start < at < region.stop:
        raise SequenceError("relocation destination is inside source range")
    if at in (region.start, region.stop):
        return project
    removed = remove_range(project, region, remove_contents=True)
    destination = at - region.ticks if at > region.stop else at
    inserted = _insert(removed, destination, region.ticks,
                       _segment_tempo(project.sequence.tempo, region) if copy_tempo else None)
    additions = tuple(replace(span.placement, start_tick=destination + span.start_tick - region.start) for span in selected)
    routes = tuple(PlacementRoute(span.placement.name, span.track) for span in selected)
    # Restore the original table order for all placements and routes. Event
    # compiler ordering remains authoritative, but the edit need not reorder
    # unrelated authoring records as a side effect.
    by_name = {p.name: p for p in (*inserted.sequence.placements, *additions)}
    by_route = {r.placement: r for r in (*inserted.routes, *routes)}
    sequence = replace(inserted.sequence, placements=tuple(by_name[p.name] for p in project.sequence.placements))
    return replace(inserted, sequence=sequence, routes=tuple(by_route[r.placement] for r in project.routes))


def rescale_ppq(project: SampleProject, ppq: int) -> SampleProject:
    """Change tick resolution only when every authored timing value is exact.

    Positive/negative microtiming offsets, swing grid/delay, pattern lengths,
    tempo positions, placement starts and total length are all converted.
    This preserves exact musical and sample-clock geometry; no rounding.
    """
    if type(project) is not SampleProject:
        raise SequenceError("expected SampleProject")
    _integer(ppq, "new ticks per quarter", 1, 9600)
    plan = project.sequence
    old = plan.tempo.ppq
    if ppq == old:
        return project
    def convert(tick: int, field: str) -> int:
        value = Fraction(tick * ppq, old)
        if value.denominator != 1:
            raise SequenceError(f"{field} cannot be represented exactly at new PPQ")
        return value.numerator
    tempo = TempoMap(ppq, tuple(TempoPoint(convert(p.tick, "tempo point"), p.milli_bpm) for p in plan.tempo.points))
    patterns = []
    for pattern in plan.patterns:
        steps = tuple(replace(step, tick=convert(step.tick, "step tick"),
                              offset_ticks=convert(step.offset_ticks, "microtiming offset")) for step in pattern.steps)
        patterns.append(replace(pattern, length_ticks=convert(pattern.length_ticks, "pattern length"), steps=steps,
                                swing_grid_ticks=convert(pattern.swing_grid_ticks, "swing grid"),
                                swing_delay_ticks=convert(pattern.swing_delay_ticks, "swing delay")))
    placements = tuple(replace(p, start_tick=convert(p.start_tick, "placement start")) for p in plan.placements)
    sequence = SequencePlan(tempo, convert(plan.length_ticks, "sequence length"), tuple(patterns), placements, plan.seed)
    return replace(project, sequence=sequence)
