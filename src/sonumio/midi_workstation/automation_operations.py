"""Pure immutable edits of source-pinned MIDI automation recipes.

Editors act on AutomationPlan values rather than issuing MIDI hardware I/O.
All transformations are explicit, deterministic integer operations, and fail
on duplicate ticks, unsafe route collisions, and resource limits. A plan's
pinned source hash never changes implicitly when lanes are edited.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from hashlib import sha256 as _sha256

from .automation_lanes import (
    MAX_OUTPUT_EVENTS, AutomationLane, AutomationPlan, AutomationPoint,
    interpolate_integer,
)
from .contracts import MAX_TICK, MidiIntegrityError, MidiWorkstationError, MidiFormatError, integer

PROTOCOL = "sonumio-midi-automation-edit-v1"


@dataclass(frozen=True, slots=True)
class PlanEditReport:
    before_sha256: str
    after_sha256: str
    before_points: int
    after_points: int
    before_lanes: int
    after_lanes: int
    operation: str
    source_pin_preserved: bool = True
    protocol: str = PROTOCOL

    def as_dict(self) -> dict:
        return {**asdict(self), "source_mutated": False,
                "model_inference": False, "remote_publication": False}


def _report(before: AutomationPlan, after: AutomationPlan, name: str):
    if before.source_sha256 != after.source_sha256:
        raise MidiIntegrityError("Automation edit attempted to replace source digest")
    return after, PlanEditReport(
        before.sha256, after.sha256,
        sum(len(x.points) for x in before.lanes),
        sum(len(x.points) for x in after.lanes),
        len(before.lanes), len(after.lanes), name,
    )


def _from_lanes(plan: AutomationPlan, lanes: tuple[AutomationLane, ...]) -> AutomationPlan:
    return AutomationPlan(plan.source_sha256,
                          tuple(sorted(lanes, key=lambda lane: lane.key)),
                          plan.collision_policy, plan.maximum_events)


def replace_lane(plan: AutomationPlan, lane: AutomationLane):
    if not isinstance(plan, AutomationPlan) or not isinstance(lane, AutomationLane):
        raise MidiWorkstationError("Expected typed automation plan and lane")
    old = {existing.key: existing for existing in plan.lanes}
    if lane.key not in old:
        raise MidiWorkstationError("Automation lane route is not present in plan")
    old[lane.key] = lane
    return _report(plan, _from_lanes(plan, tuple(old.values())), "replace_lane")


def add_lanes(plan: AutomationPlan, lanes: tuple[AutomationLane, ...]):
    if not isinstance(plan, AutomationPlan) or type(lanes) is not tuple or not lanes:
        raise MidiWorkstationError("Expected bounded new automation lanes")
    if any(not isinstance(lane, AutomationLane) for lane in lanes):
        raise MidiWorkstationError("Automation add uses only typed lanes")
    existing = {lane.key for lane in plan.lanes}
    keys = [lane.key for lane in lanes]
    if any(key in existing for key in keys) or len(keys) != len(set(keys)):
        raise MidiFormatError("Automation add conflicts with an existing lane route")
    result = _from_lanes(plan, (*plan.lanes, *lanes))
    return _report(plan, result, "add_lanes")


def remove_lanes(plan: AutomationPlan, routes: tuple[tuple[int, int, str, int], ...]):
    if not isinstance(plan, AutomationPlan) or type(routes) is not tuple or not routes:
        raise MidiWorkstationError("Expected explicit automation route removals")
    if routes != tuple(sorted(set(routes))):
        raise MidiWorkstationError("Removal route IDs must be unique and sorted")
    keys = {lane.key for lane in plan.lanes}
    if any(route not in keys for route in routes):
        raise MidiWorkstationError("Automation removal refers to missing lane")
    keep = tuple(lane for lane in plan.lanes if lane.key not in set(routes))
    if not keep:
        raise MidiWorkstationError("Automation edits may not remove the final lane")
    return _report(plan, _from_lanes(plan, keep), "remove_lanes")


def _value_on_curve(lane: AutomationLane, tick: int) -> int:
    """Return the value that the original curve defines at one exact tick."""
    integer(tick, "automation curve query", 0, MAX_TICK)
    if tick <= lane.start:
        return lane.points[0].value
    if tick >= lane.stop:
        return lane.points[-1].value
    from bisect import bisect_right
    ticks = [p.tick for p in lane.points]
    index = bisect_right(ticks, tick) - 1
    left = lane.points[index]
    right = lane.points[index + 1]
    return (left.value if lane.curve == "step"
            else interpolate_integer(left, right, tick))


def trim_plan(plan: AutomationPlan, start_tick: int, stop_tick: int):
    """Trim curves to closed [start, stop], inserting exact boundary anchors."""
    if not isinstance(plan, AutomationPlan):
        raise MidiWorkstationError("Expected typed automation plan")
    integer(start_tick, "automation trim start", 0, MAX_TICK)
    integer(stop_tick, "automation trim stop", 0, MAX_TICK)
    if start_tick >= stop_tick:
        raise MidiWorkstationError("Automation trim requires positive tick duration")
    lanes = []
    for lane in plan.lanes:
        if lane.stop < start_tick or lane.start > stop_tick:
            continue
        left = max(lane.start, start_tick)
        right = min(lane.stop, stop_tick)
        points = [AutomationPoint(left, _value_on_curve(lane, left))]
        points.extend(p for p in lane.points if left < p.tick < right)
        if right > left:
            points.append(AutomationPoint(right, _value_on_curve(lane, right)))
        lanes.append(replace(lane, points=tuple(points)))
    if not lanes:
        raise MidiWorkstationError("Trim window does not overlap any automation lane")
    return _report(plan, _from_lanes(plan, tuple(lanes)), "trim")


def shift_plan(plan: AutomationPlan, ticks: int):
    if not isinstance(plan, AutomationPlan):
        raise MidiWorkstationError("Expected typed automation plan")
    integer(ticks, "automation shift ticks", -MAX_TICK, MAX_TICK)
    lanes = []
    for lane in plan.lanes:
        points = tuple(AutomationPoint(integer(p.tick + ticks,
                "shifted automation tick", 0, MAX_TICK), p.value) for p in lane.points)
        lanes.append(replace(lane, points=points))
    return _report(plan, _from_lanes(plan, tuple(lanes)), "shift")


def stretch_plan(plan: AutomationPlan, numerator: int, denominator: int,
                 *, origin_tick: int = 0):
    """Retimes all points with exact rational scale and half-up tick rounding.

    Rejects collisions after quantization. Resolution is stretched with the
    same ratio (and clamped to at least one tick); the result may not produce
    the identical original interpolation lattice and reports no such claim.
    """
    if not isinstance(plan, AutomationPlan):
        raise MidiWorkstationError("Expected typed automation plan")
    integer(numerator, "stretch numerator", 1, 10_000)
    integer(denominator, "stretch denominator", 1, 10_000)
    integer(origin_tick, "stretch origin", 0, MAX_TICK)
    ratio = Fraction(numerator, denominator)

    def shift(tick: int) -> int:
        exact = Fraction(origin_tick) + (tick - origin_tick) * ratio
        if exact < 0:
            raise MidiWorkstationError("Stretched automation tick precedes zero")
        return integer((2 * exact.numerator + exact.denominator) // (2 * exact.denominator),
                       "stretched automation tick", 0, MAX_TICK)

    lanes = []
    for lane in plan.lanes:
        resolution = integer(max(1, round(Fraction(lane.resolution) * ratio)),
                             "stretched resolution", 1, MAX_TICK)
        lanes.append(replace(lane,
             resolution=resolution,
             points=tuple(AutomationPoint(shift(p.tick), p.value) for p in lane.points)))
    return _report(plan, _from_lanes(plan, tuple(lanes)), "stretch")


def scale_lane_values(plan: AutomationPlan,
                      route: tuple[int, int, str, int],
                      numerator: int, denominator: int, *,
                      center: int | None = None, clip: bool = False):
    """Integer gain around an explicit center; no implicit 14-bit bend offset.

    The default is zero for unsigned CC/aftertouch and 8192 for pitch bend.
    A clip policy must be explicitly requested if the result exceeds its
    representable range, preventing accidental value saturation.
    """
    if not isinstance(plan, AutomationPlan) or type(route) is not tuple:
        raise MidiWorkstationError("Expected automation plan and route")
    integer(numerator, "automation value scale numerator", 0, 10000)
    integer(denominator, "automation value scale denominator", 1, 10000)
    if type(clip) is not bool:
        raise MidiWorkstationError("Automation scale clip option must be bool")
    match = next((lane for lane in plan.lanes if lane.key == route), None)
    if match is None:
        raise MidiWorkstationError("Cannot scale an absent automation lane")
    maximum = 16383 if match.parameter == "pitch_bend" else 127
    baseline = (8192 if match.parameter == "pitch_bend" else 0) if center is None else center
    integer(baseline, "automation scale baseline", 0, maximum)
    values = []
    for point in match.points:
        diff = point.value - baseline
        magnitude = (2 * abs(diff) * numerator + denominator) // (2 * denominator)
        value = baseline + (magnitude if diff >= 0 else -magnitude)
        if clip:
            value = max(0, min(maximum, value))
        else:
            integer(value, "scaled automation value", 0, maximum)
        values.append(AutomationPoint(point.tick, value))
    updated = replace(match, points=tuple(values))
    return replace_lane(plan, updated)


def transpose_pressure_pitch(plan: AutomationPlan,
                             semitones: int):
    """Transpose the *address* of per-note pressure; no note data are changed."""
    if not isinstance(plan, AutomationPlan):
        raise MidiWorkstationError("Expected AutomationPlan")
    integer(semitones, "poly pressure pitch transposition", -127, 127)
    lanes = []
    for lane in plan.lanes:
        number = lane.number
        if lane.parameter == "poly_pressure":
            number = integer(number + semitones, "polyphonic pressure target", 0, 127)
        lanes.append(replace(lane, number=number))
    return _report(plan, _from_lanes(plan, tuple(lanes)), "transpose_poly_pressure")


def compare_automation_plans(before: AutomationPlan, after: AutomationPlan) -> dict:
    if not isinstance(before, AutomationPlan) or not isinstance(after, AutomationPlan):
        raise MidiWorkstationError("Expected two typed automation plans")
    if before.source_sha256 != after.source_sha256:
        raise MidiIntegrityError("Cannot compare plans pinned to different MIDI sources")
    old = {lane.key: lane for lane in before.lanes}
    new = {lane.key: lane for lane in after.lanes}
    common = set(old) & set(new)
    return {
        "protocol": "sonumio-midi-automation-diff-v1",
        "source_sha256": before.source_sha256,
        "before_sha256": before.sha256, "after_sha256": after.sha256,
        "routes_added": sorted(set(new) - set(old)),
        "routes_removed": sorted(set(old) - set(new)),
        "routes_changed": sorted(key for key in common if old[key] != new[key]),
        "routes_unchanged": len([key for key in common if old[key] == new[key]]),
        "source_mutated": False, "audio_generated": False,
    }
