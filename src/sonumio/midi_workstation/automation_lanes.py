"""Canonical, bounded, source-pinned MIDI performance automation.

Automation is intentionally channel-message data, not an audio synthesizer or a
symbolic note editor. Every lane has one precisely identified MIDI destination.
Unsupported channel-mode controls and bank/program edits are excluded because
blindly interpolating them can cause stuck notes or uncontrolled instrument
changes on an external device. Callers can use the raw MIDI editor for those
operations with their own explicit safety policy.

Ticks and values are integers; interpolation uses exact integer arithmetic,
not accumulative floating-point steps, so output does not depend on Python,
NumPy, platform floating-point rounding, or sequence chunking.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256 as _sha256

from .contracts import (
    MAX_JSON_BYTES, MAX_TICK, MidiFormatError, MidiLimitError,
    MidiWorkstationError, assert_keys, canonical_json, integer, parse_json,
    sha256,
)

PROTOCOL = "sonumio-midi-performance-automation-v1"
MAX_LANES = 128
MAX_POINTS_PER_LANE = 2048
MAX_TOTAL_POINTS = 16_384
MAX_OUTPUT_EVENTS = 30_000
MAX_AUTOMATION_BYTES = min(MAX_JSON_BYTES, 512 * 1024)

# Bank select, RPN/NRPN and channel mode are stateful; reject without a
# dedicated state machine rather than producing misleading 'interpolation'.
_RESERVED_CC = frozenset((0, 6, 32, 38, 96, 97, 98, 99, 100, 101)) | frozenset(range(120, 128))
_BOOLEAN_CC = frozenset((64, 65, 66, 67, 68, 69))
PARAMETERS = frozenset(("cc", "pitch_bend", "channel_pressure", "poly_pressure"))
CURVES = frozenset(("step", "linear"))
POLICIES = frozenset(("replace", "reject"))


@dataclass(frozen=True, slots=True)
class AutomationPoint:
    tick: int
    value: int

    def __post_init__(self) -> None:
        integer(self.tick, "automation point tick", 0, MAX_TICK)
        integer(self.value, "automation point value", 0, 16383)


@dataclass(frozen=True, slots=True)
class AutomationLane:
    """Automation for one channel message, assigned to one SMF track.

    CC and polyphonic key pressure require a 7-bit 'number' (CC index or
    MIDI pitch). Pitch bend and channel pressure require number=None.
    Linear automation emits on a canonical tick lattice originating at each
    point, plus all exact segment endpoints, within a caller-specified budget.
    """

    track: int
    channel: int
    parameter: str
    number: int | None
    curve: str
    resolution: int
    points: tuple[AutomationPoint, ...]

    def __post_init__(self) -> None:
        integer(self.track, "automation source track", 0, 63)
        integer(self.channel, "automation MIDI channel", 0, 15)
        if type(self.parameter) is not str or self.parameter not in PARAMETERS:
            raise MidiWorkstationError("Unknown automation parameter family")
        if type(self.curve) is not str or self.curve not in CURVES:
            raise MidiWorkstationError("Unknown automation interpolation curve")
        integer(self.resolution, "automation interpolation resolution", 1, MAX_TICK)
        if (self.parameter in ("cc", "poly_pressure")) != (self.number is not None):
            raise MidiWorkstationError("Automation target number is missing or unexpected")
        if self.number is not None:
            integer(self.number, "automation target CC or pitch", 0, 127)
        if self.parameter == "cc" and self.number in _RESERVED_CC:
            raise MidiWorkstationError("Stateful bank, RPN/NRPN or channel-mode CC is not automatable")
        if self.curve == "linear" and self.parameter == "cc" and self.number in _BOOLEAN_CC:
            raise MidiWorkstationError("Pedal/switch controllers require explicit step interpolation")
        if (type(self.points) is not tuple or not 1 <= len(self.points) <= MAX_POINTS_PER_LANE
                or any(not isinstance(point, AutomationPoint) for point in self.points)):
            raise MidiWorkstationError("Automation lane requires bounded typed points")
        if tuple(point.tick for point in self.points) != tuple(sorted({point.tick for point in self.points})):
            raise MidiFormatError("Automation point ticks must be unique and strictly increasing")
        maximum = 16383 if self.parameter == "pitch_bend" else 127
        if any(point.value > maximum for point in self.points):
            raise MidiFormatError("Automation value exceeds its MIDI message width")

    @property
    def key(self) -> tuple[int, int, str, int]:
        return self.track, self.channel, self.parameter, -1 if self.number is None else self.number

    @property
    def start(self) -> int:
        return self.points[0].tick

    @property
    def stop(self) -> int:
        return self.points[-1].tick

    @property
    def maximum_emissions(self) -> int:
        """Exact upper bound before duplicate-value suppression."""
        if self.curve == "step":
            return len(self.points)
        return 1 + sum(
            (right.tick - left.tick - 1) // self.resolution + 1
            for left, right in zip(self.points, self.points[1:])
        )

    def to_json_obj(self) -> dict:
        return {
            "track": self.track, "channel": self.channel,
            "parameter": self.parameter, "number": self.number,
            "curve": self.curve, "resolution": self.resolution,
            "points": [{"tick": p.tick, "value": p.value} for p in self.points],
        }


@dataclass(frozen=True, slots=True)
class AutomationPlan:
    source_sha256: str
    lanes: tuple[AutomationLane, ...]
    collision_policy: str = "replace"
    maximum_events: int = MAX_OUTPUT_EVENTS

    def __post_init__(self) -> None:
        sha256(self.source_sha256, "pinned automation MIDI source")
        if (type(self.lanes) is not tuple or not 1 <= len(self.lanes) <= MAX_LANES
                or any(not isinstance(lane, AutomationLane) for lane in self.lanes)):
            raise MidiWorkstationError("Automation plan requires 1..128 typed lanes")
        keys = tuple(lane.key for lane in self.lanes)
        if keys != tuple(sorted(set(keys))):
            raise MidiFormatError("Automation lane routes must be unique and canonical")
        if self.collision_policy not in POLICIES:
            raise MidiWorkstationError("Unknown automation event collision policy")
        integer(self.maximum_events, "maximum automation events", 1, MAX_OUTPUT_EVENTS)
        if sum(len(lane.points) for lane in self.lanes) > MAX_TOTAL_POINTS:
            raise MidiLimitError("Automation point budget exhausted")
        if sum(lane.maximum_emissions for lane in self.lanes) > self.maximum_events:
            raise MidiLimitError("Automation interpolation exceeds declared event budget")

    def to_json_obj(self) -> dict:
        return {
            "protocol": PROTOCOL, "source_sha256": self.source_sha256,
            "collision_policy": self.collision_policy,
            "maximum_events": self.maximum_events,
            "lanes": [lane.to_json_obj() for lane in self.lanes],
        }

    @property
    def canonical_bytes(self) -> bytes:
        return encode_automation_plan(self)

    @property
    def sha256(self) -> str:
        return _sha256(self.canonical_bytes).hexdigest()


def encode_automation_plan(plan: AutomationPlan) -> bytes:
    if not isinstance(plan, AutomationPlan):
        raise MidiWorkstationError("Expected AutomationPlan")
    return canonical_json(plan.to_json_obj(), limit=MAX_AUTOMATION_BYTES)


def decode_automation_plan(raw: bytes, *, require_canonical: bool = True) -> AutomationPlan:
    obj = parse_json(raw, limit=MAX_AUTOMATION_BYTES)
    data = assert_keys(obj, {"protocol", "source_sha256", "collision_policy",
                            "maximum_events", "lanes"}, context="automation plan")
    if data["protocol"] != PROTOCOL:
        raise MidiFormatError("Unsupported MIDI automation plan protocol")
    if type(data["lanes"]) is not list or len(data["lanes"]) > MAX_LANES:
        raise MidiFormatError("Invalid automation lanes JSON array")
    lanes = []
    for entry in data["lanes"]:
        fields = assert_keys(entry, {"track", "channel", "parameter", "number",
                                     "curve", "resolution", "points"}, context="automation lane")
        rows = fields["points"]
        if type(rows) is not list or len(rows) > MAX_POINTS_PER_LANE:
            raise MidiFormatError("Invalid automation control points JSON array")
        points = []
        for item in rows:
            point = assert_keys(item, {"tick", "value"}, context="automation point")
            points.append(AutomationPoint(**point))
        lanes.append(AutomationLane(
            fields["track"], fields["channel"], fields["parameter"],
            fields["number"], fields["curve"], fields["resolution"], tuple(points),
        ))
    plan = AutomationPlan(data["source_sha256"], tuple(lanes),
                          data["collision_policy"], data["maximum_events"])
    if type(require_canonical) is not bool:
        raise MidiWorkstationError("require_canonical must be boolean")
    if require_canonical and encode_automation_plan(plan) != raw:
        raise MidiFormatError("Automation plan JSON must be canonical")
    return plan


def interpolate_integer(left: AutomationPoint, right: AutomationPoint, tick: int) -> int:
    """Half-up interpolation, including negative changes without float drift."""
    if (not isinstance(left, AutomationPoint) or not isinstance(right, AutomationPoint)
            or left.tick >= right.tick):
        raise MidiWorkstationError("Interpolation requires strictly ordered points")
    integer(tick, "interpolation tick", left.tick, right.tick)
    distance = right.tick - left.tick
    delta = right.value - left.value
    numerator = abs(delta) * (tick - left.tick)
    adjustment = (2 * numerator + distance) // (2 * distance)
    return left.value + (adjustment if delta >= 0 else -adjustment)
