"""Immutable sample sequence editing with explicit collision and boundary rules."""
from __future__ import annotations

from dataclasses import replace

from .sample_sequence import (
    MAX_TICKS, Pattern, Placement, SequenceError, SequencePlan, Step,
    _integer, _label, _number,
)


def _pattern(plan: SequencePlan, name: str) -> Pattern:
    if type(plan) is not SequencePlan:
        raise SequenceError("expected SequencePlan")
    _label(name, "pattern name")
    for pattern in plan.patterns:
        if pattern.name == name:
            return pattern
    raise SequenceError("unknown pattern")


def replace_pattern(plan: SequencePlan, pattern: Pattern) -> SequencePlan:
    """Replace a pattern everywhere it is placed; revalidate entire geometry."""
    if type(pattern) is not Pattern:
        raise SequenceError("expected Pattern")
    _pattern(plan, pattern.name)
    return replace(plan, patterns=tuple(pattern if p.name == pattern.name else p for p in plan.patterns))


def rename_pattern(plan: SequencePlan, old_name: str, new_name: str) -> SequencePlan:
    """Rename a pattern and all references atomically, keeping placement IDs."""
    _pattern(plan, old_name)
    _label(new_name, "new pattern name")
    if old_name == new_name:
        return plan
    if any(p.name == new_name for p in plan.patterns):
        raise SequenceError("new pattern name already exists")
    return replace(plan,
        patterns=tuple(replace(p, name=new_name) if p.name == old_name else p for p in plan.patterns),
        placements=tuple(replace(p, pattern=new_name) if p.pattern == old_name else p
                         for p in plan.placements))


def duplicate_pattern(plan: SequencePlan, name: str, new_name: str) -> SequencePlan:
    """Copy a pattern without creating new placements or mutating the original."""
    original = _pattern(plan, name)
    return replace(plan, patterns=(*plan.patterns, replace(original, name=new_name)))


def remove_pattern(plan: SequencePlan, name: str, *, remove_placements: bool = False) -> SequencePlan:
    _pattern(plan, name)
    if type(remove_placements) is not bool:
        raise SequenceError("remove_placements must be boolean")
    if not remove_placements and any(p.pattern == name for p in plan.placements):
        raise SequenceError("pattern is in use; explicitly remove its placements")
    return replace(plan, patterns=tuple(p for p in plan.patterns if p.name != name),
                   placements=tuple(p for p in plan.placements if p.pattern != name))


def move_placement(plan: SequencePlan, name: str, start_tick: int) -> SequencePlan:
    if type(plan) is not SequencePlan:
        raise SequenceError("expected SequencePlan")
    _label(name, "placement name")
    _integer(start_tick, "placement start", 0, MAX_TICKS - 1)
    if not any(p.name == name for p in plan.placements):
        raise SequenceError("unknown placement")
    return replace(plan, placements=tuple(replace(p, start_tick=start_tick) if p.name == name else p
                                         for p in plan.placements))


def split_placement(plan: SequencePlan, name: str, after_repeats: int,
                    new_name: str) -> SequencePlan:
    """Split repeated playback into two independently editable placements.

    The right side receives a new probability identity and restarts its
    repeat indices. This intentionally changes probabilistic events there.
    """
    if type(plan) is not SequencePlan:
        raise SequenceError("expected SequencePlan")
    _label(name, "placement name")
    _label(new_name, "new placement name")
    if any(p.name == new_name for p in plan.placements):
        raise SequenceError("new placement name already exists")
    out = []
    found = False
    for placement in plan.placements:
        if placement.name != name:
            out.append(placement)
            continue
        found = True
        _integer(after_repeats, "split repeat", 1, placement.repeats - 1)
        span = _pattern(plan, placement.pattern).length_ticks
        out.append(replace(placement, repeats=after_repeats))
        out.append(replace(placement, name=new_name,
                           start_tick=placement.start_tick + span * after_repeats,
                           repeats=placement.repeats - after_repeats))
    if not found:
        raise SequenceError("unknown placement")
    return replace(plan, placements=tuple(out))


def quantize_pattern(pattern: Pattern, grid_ticks: int, *, strength_per_mille: int = 1000,
                     preserve_microtiming: bool = True) -> Pattern:
    """Quantize authored step ticks, preserving event order and multiplicity.

    Nearest-grid ties move later. The final valid grid point is used if
    the theoretical nearest point is outside the pattern. Swing and offsets
    are validated after editing; nothing is silently clipped or deleted.
    """
    if type(pattern) is not Pattern:
        raise SequenceError("expected Pattern")
    _integer(grid_ticks, "quantization grid", 1, pattern.length_ticks)
    _integer(strength_per_mille, "quantization strength", 0, 1000)
    if type(preserve_microtiming) is not bool:
        raise SequenceError("preserve_microtiming must be boolean")
    last_grid = ((pattern.length_ticks - 1) // grid_ticks) * grid_ticks
    steps = []
    for step in pattern.steps:
        target = min(last_grid, ((2 * step.tick + grid_ticks) // (2 * grid_ticks)) * grid_ticks)
        delta = (target - step.tick) * strength_per_mille
        shift = (abs(delta) + 500) // 1000
        if delta < 0:
            shift = -shift
        steps.append(replace(step, tick=step.tick + shift,
                             offset_ticks=step.offset_ticks if preserve_microtiming else 0))
    return replace(pattern, steps=tuple(steps))


def scale_velocities(pattern: Pattern, gain: float, *, saturate: bool = False) -> Pattern:
    """Apply an explicit gain; never silently saturate unless requested."""
    if type(pattern) is not Pattern:
        raise SequenceError("expected Pattern")
    _number(gain, "velocity gain", 0, 4)
    if type(saturate) is not bool:
        raise SequenceError("saturate must be boolean")
    steps = []
    for step in pattern.steps:
        velocity = step.velocity * gain
        if velocity > 1 and not saturate:
            raise SequenceError("velocity gain exceeds normalized range")
        steps.append(replace(step, velocity=min(1., velocity)))
    return replace(pattern, steps=tuple(steps))


def remap_slices(pattern: Pattern, mapping: dict[int, int]) -> Pattern:
    """Remap sample IDs without reordering steps or altering unspecified IDs."""
    if type(pattern) is not Pattern or type(mapping) is not dict or len(mapping) > 1024:
        raise SequenceError("expected Pattern and bounded slice mapping")
    for old, new in mapping.items():
        _integer(old, "source slice index", 0, 1023)
        _integer(new, "destination slice index", 0, 1023)
    return replace(pattern, steps=tuple(replace(s, slice_index=mapping.get(s.slice_index, s.slice_index))
                                        for s in pattern.steps))
