"""Immutable sample-pattern editing and deterministic timeline transformations."""
from __future__ import annotations

from dataclasses import dataclass, replace

from .sample_bank_sequence import (
    Arrangement, Pattern, Placement, Step, TempoMap, TempoPoint, SequenceError,
    MAX_TICKS, identifier, integer,
)


def _find(items, item_id, name):
    identifier(item_id, name)
    for item in items:
        if item.id == item_id:
            return item
    raise SequenceError(f"Unknown {name}: {item_id}")


def _replace_item(items, item):
    return tuple(item if old.id == item.id else old for old in items)


def _pattern_edit(plan: Arrangement, pattern: Pattern) -> Arrangement:
    return replace(plan, patterns=_replace_item(plan.patterns, pattern))


def _checked(plan):
    if type(plan) is not Arrangement:
        raise SequenceError("Expected Arrangement")
    return plan


def move_placement(plan: Arrangement, placement_id: str, start_tick: int) -> Arrangement:
    _checked(plan)
    original = _find(plan.placements, placement_id, "placement")
    moved = replace(original, start_tick=start_tick)
    return replace(plan, placements=_replace_item(plan.placements, moved))


def copy_placement(plan: Arrangement, placement_id: str, new_id: str,
                   start_tick: int) -> Arrangement:
    _checked(plan)
    original = _find(plan.placements, placement_id, "placement")
    clone = replace(original, id=new_id, start_tick=start_tick)
    return replace(plan, placements=(*plan.placements, clone))


def remove_placement(plan: Arrangement, placement_id: str) -> Arrangement:
    _checked(plan)
    _find(plan.placements, placement_id, "placement")
    return replace(plan, placements=tuple(item for item in plan.placements if item.id != placement_id))


def detach_pattern(plan: Arrangement, placement_id: str, new_pattern_id: str) -> Arrangement:
    """Make an independent pattern for one placement without changing other uses.

    Since probability is keyed by pattern ID, the detached pattern has a new
    probability stream. Callers must not expect stochastic render equivalence.
    """
    _checked(plan)
    placement = _find(plan.placements, placement_id, "placement")
    pattern = _find(plan.patterns, placement.pattern_id, "pattern")
    clone = replace(pattern, id=new_pattern_id)
    return replace(plan, patterns=(*plan.patterns, clone), placements=_replace_item(
        plan.placements, replace(placement, pattern_id=new_pattern_id)))


def replace_step(plan: Arrangement, pattern_id: str, step: Step) -> Arrangement:
    _checked(plan)
    if type(step) is not Step:
        raise SequenceError("Expected Step")
    pattern = _find(plan.patterns, pattern_id, "pattern")
    _find(pattern.steps, step.id, "step")
    return _pattern_edit(plan, replace(pattern, steps=_replace_item(pattern.steps, step)))


def insert_step(plan: Arrangement, pattern_id: str, step: Step) -> Arrangement:
    _checked(plan)
    if type(step) is not Step:
        raise SequenceError("Expected Step")
    pattern = _find(plan.patterns, pattern_id, "pattern")
    return _pattern_edit(plan, replace(pattern, steps=(*pattern.steps, step)))


def delete_step(plan: Arrangement, pattern_id: str, step_id: str) -> Arrangement:
    _checked(plan)
    pattern = _find(plan.patterns, pattern_id, "pattern")
    _find(pattern.steps, step_id, "step")
    return _pattern_edit(plan, replace(pattern, steps=tuple(step for step in pattern.steps if step.id != step_id)))


def quantize_pattern(plan: Arrangement, pattern_id: str, grid_ticks: int,
                     *, strength_ppm: int = 1_000_000) -> Arrangement:
    """Quantize step starts, preserving IDs, ratchets and existing swing.

    Exact half-up integer math avoids banker's rounding. Invalid geometry is
    rejected transactionally rather than clipping or silently deleting events.
    """
    _checked(plan)
    integer(grid_ticks, "quantize grid", 1, MAX_TICKS)
    integer(strength_ppm, "quantize strength", 0, 1_000_000)
    pattern = _find(plan.patterns, pattern_id, "pattern")
    steps = []
    for step in pattern.steps:
        snapped = ((2 * step.tick + grid_ticks) // (2 * grid_ticks)) * grid_ticks
        delta = snapped - step.tick
        correction = (abs(delta) * strength_ppm + 500_000) // 1_000_000
        tick = step.tick + (correction if delta >= 0 else -correction)
        steps.append(replace(step, tick=tick))
    return _pattern_edit(plan, replace(pattern, steps=tuple(steps)))


def rotate_pattern(plan: Arrangement, pattern_id: str, offset_ticks: int) -> Arrangement:
    """Circularly rotate step starts; ratchet groups may not straddle the seam."""
    _checked(plan)
    integer(offset_ticks, "rotation", -MAX_TICKS, MAX_TICKS)
    pattern = _find(plan.patterns, pattern_id, "pattern")
    steps = tuple(replace(step, tick=(step.tick + offset_ticks) % pattern.length_ticks)
                  for step in pattern.steps)
    return _pattern_edit(plan, replace(pattern, steps=steps))


def split_placement(plan: Arrangement, placement_id: str, after_repeats: int,
                    right_id: str) -> Arrangement:
    """Split a repeating clip at a pattern boundary, preserving geometry.

    The right clip gets a new identity and thus a different probability stream.
    The operation does not claim bitwise render parity for probabilistic steps.
    """
    _checked(plan)
    placement = _find(plan.placements, placement_id, "placement")
    integer(after_repeats, "split repetition", 1, placement.repeats - 1)
    pattern = _find(plan.patterns, placement.pattern_id, "pattern")
    left = replace(placement, repeats=after_repeats)
    right = replace(placement, id=right_id, repeats=placement.repeats - after_repeats,
                    start_tick=placement.start_tick + after_repeats * pattern.length_ticks)
    return replace(plan, placements=(*_replace_item(plan.placements, left), right))


def set_tempo(plan: Arrangement, tick: int, microseconds_per_quarter: int) -> Arrangement:
    _checked(plan)
    point = TempoPoint(tick, microseconds_per_quarter)
    points = {item.tick: item for item in plan.tempo.points}
    points[tick] = point
    return replace(plan, tempo=TempoMap(plan.tempo.ticks_per_quarter,
                                       tuple(points[tick] for tick in sorted(points))))


def remove_tempo(plan: Arrangement, tick: int) -> Arrangement:
    _checked(plan)
    integer(tick, "tempo tick", 1, MAX_TICKS)
    if all(point.tick != tick for point in plan.tempo.points):
        raise SequenceError("Unknown tempo point")
    return replace(plan, tempo=TempoMap(plan.tempo.ticks_per_quarter,
                                       tuple(point for point in plan.tempo.points if point.tick != tick)))


MAX_HISTORY = 32
MAX_HISTORY_BYTES = 8 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class Revision:
    arrangement: Arrangement
    digest: str
    encoded_size: int
    label: str

    @classmethod
    def create(cls, arrangement: Arrangement, label: str):
        from .sample_bank_sequence_io import encode_arrangement
        from hashlib import sha256
        _checked(arrangement)
        if type(label) is not str or not 1 <= len(label) <= 100 or any(ord(c) < 32 for c in label):
            raise SequenceError("Invalid edit label")
        data = encode_arrangement(arrangement)
        return cls(arrangement, sha256(data).hexdigest(), len(data), label)

    def __post_init__(self):
        from .sample_bank_sequence_io import encode_arrangement
        from hashlib import sha256
        data = encode_arrangement(_checked(self.arrangement))
        if type(self.digest) is not str or self.digest != sha256(data).hexdigest():
            raise SequenceError("Revision digest mismatch")
        if type(self.encoded_size) is not int or self.encoded_size != len(data):
            raise SequenceError("Revision encoded size mismatch")
        if type(self.label) is not str or not 1 <= len(self.label) <= 100 or any(ord(c) < 32 for c in self.label):
            raise SequenceError("Invalid revision label")


@dataclass(frozen=True, slots=True)
class EditHistory:
    """Immutable bounded undo/redo. Stale base digests fail closed."""
    revisions: tuple[Revision, ...]
    cursor: int

    def __post_init__(self):
        if type(self.revisions) is not tuple or not 1 <= len(self.revisions) <= MAX_HISTORY:
            raise SequenceError("Invalid history length")
        if any(type(revision) is not Revision for revision in self.revisions):
            raise SequenceError("Invalid history revision")
        integer(self.cursor, "history cursor", 0, len(self.revisions) - 1)
        if sum(revision.encoded_size for revision in self.revisions) > MAX_HISTORY_BYTES:
            raise SequenceError("History byte budget exceeded")

    @classmethod
    def begin(cls, arrangement: Arrangement):
        return cls((Revision.create(arrangement, "initial"),), 0)

    @property
    def current(self):
        return self.revisions[self.cursor]

    @property
    def can_undo(self):
        return self.cursor > 0

    @property
    def can_redo(self):
        return self.cursor + 1 < len(self.revisions)

    def commit(self, arrangement: Arrangement, *, expected_digest: str, label: str):
        if type(expected_digest) is not str or expected_digest != self.current.digest:
            raise SequenceError("Stale edit base digest")
        revision = Revision.create(arrangement, label)
        if revision.digest == self.current.digest:
            return self
        # Drop redo branch only on successful new edit. Old snapshots can
        # be evicted from the new immutable value, never mutated in place.
        entries = [*self.revisions[:self.cursor + 1], revision]
        size = sum(item.encoded_size for item in entries)
        while len(entries) > MAX_HISTORY or size > MAX_HISTORY_BYTES:
            size -= entries.pop(0).encoded_size
        return EditHistory(tuple(entries), len(entries) - 1)

    def undo(self):
        if not self.can_undo:
            raise SequenceError("Nothing to undo")
        return replace(self, cursor=self.cursor - 1)

    def redo(self):
        if not self.can_redo:
            raise SequenceError("Nothing to redo")
        return replace(self, cursor=self.cursor + 1)
