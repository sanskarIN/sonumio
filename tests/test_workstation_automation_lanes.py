"""Canonical automation schema and numerical lattice invariants."""
from dataclasses import replace
from hashlib import sha256
import json
import pytest

from sonumio.midi_workstation.automation_lanes import (
    AutomationPoint, AutomationLane, AutomationPlan,
    decode_automation_plan, encode_automation_plan, interpolate_integer,
)
from sonumio.midi_workstation.contracts import MidiWorkstationError, MidiFormatError, MidiLimitError

HASH = "a" * 64


def lane(parameter="cc", *, number=7, curve="step", resolution=120,
         points=((0, 0), (480, 127)), track=0, channel=0):
    if parameter in ("pitch_bend", "channel_pressure"):
        number = None
    return AutomationLane(track, channel, parameter, number, curve, resolution,
                          tuple(AutomationPoint(*p) for p in points))


def plan(*lanes, digest=HASH, policy="replace", max_events=30000):
    return AutomationPlan(digest, tuple(sorted(lanes, key=lambda x: x.key)), policy, max_events)


@pytest.mark.parametrize("kind,number,values", [
    ("cc", 7, ((0, 0), (480, 127))),
    ("cc", 10, ((0, 1), (1, 127))),
    ("cc", 64, ((1, 127), (1000, 0))),
    ("pitch_bend", None, ((0, 0), (480, 8192), (960, 16383))),
    ("channel_pressure", None, ((4, 12), (300, 120))),
    ("poly_pressure", 64, ((0, 3), (10, 126))),
])
def test_supported_lane_canonical_roundtrip(kind, number, values):
    value = lane(kind, number=number, points=values)
    original = plan(value)
    raw = encode_automation_plan(original)
    decoded = decode_automation_plan(raw)
    assert decoded == original
    assert decoded.sha256 == sha256(raw).hexdigest()
    assert raw == encode_automation_plan(decoded)


@pytest.mark.parametrize("bad", [True, False, None, 1.0, "2", -1, (1 << 28)])
def test_reject_invalid_point_ticks(bad):
    with pytest.raises(MidiWorkstationError):
        AutomationPoint(bad, 12)


@pytest.mark.parametrize("bad", [True, False, None, 1.0, "2", -1, 16384])
def test_reject_invalid_point_values(bad):
    with pytest.raises(MidiWorkstationError):
        AutomationPoint(0, bad)


@pytest.mark.parametrize("bad", [0, 6, 32, 38, 96, 97, 98, 99, 100, 101,
                                 120, 121, 122, 123, 124, 125, 126, 127])
def test_disallow_stateful_controller_by_number(bad):
    with pytest.raises(MidiWorkstationError, match="Stateful"):
        lane(number=bad)


@pytest.mark.parametrize("number", [64, 65, 66, 67, 68, 69])
def test_disallow_linear_for_pedal_switches(number):
    with pytest.raises(MidiWorkstationError, match="step"):
        lane(number=number, curve="linear")


@pytest.mark.parametrize("parameter", ["cc", "pitch_bend", "channel_pressure", "poly_pressure"])
def test_required_target_numbers_match_message_family(parameter):
    from sonumio.midi_workstation.automation_lanes import AutomationLane
    with pytest.raises(MidiWorkstationError):
        AutomationLane(0, 0, parameter, 5 if parameter in ("pitch_bend", "channel_pressure") else None,
                       "step", 120, (AutomationPoint(0, 12),))


def test_duplicate_route_rejected():
    with pytest.raises(MidiFormatError):
        AutomationPlan(HASH, (lane(), lane()))


def test_reverse_route_sort_rejected():
    with pytest.raises(MidiFormatError):
        AutomationPlan(HASH, (lane(track=1), lane(track=0)))


@pytest.mark.parametrize("points", [((0, 0), (0, 1)), ((10, 0), (9, 1))])
def test_duplicate_or_descending_tick_rejected(points):
    with pytest.raises(MidiFormatError):
        lane(points=points)


@pytest.mark.parametrize("value", [128, 200, 16383])
def test_reject_seven_bit_overflow(value):
    with pytest.raises(MidiFormatError):
        lane(points=((0, value),))


def test_fourteen_bit_bend_accepts_full_domain():
    value = lane("pitch_bend", points=((0, 0), (1, 16383)))
    assert value.points[-1].value == 16383


@pytest.mark.parametrize("resolution,expected", [(1, 1001), (10, 101), (100, 11),
                                                   (333, 5), (1000, 2), (1001, 2)])
def test_exact_linear_emission_count_bound(resolution, expected):
    value = lane(curve="linear", resolution=resolution, points=((0, 0), (1000, 127)))
    assert value.maximum_emissions == expected


def test_linear_budget_rejects_before_allocating():
    with pytest.raises(MidiLimitError, match="budget"):
        plan(lane(curve="linear", resolution=1, points=((0, 0), (29999, 127))),
             max_events=25)


@pytest.mark.parametrize("tick,value", [(0, 10), (1, 11), (2, 11), (3, 12),
                                       (4, 12), (5, 13), (6, 13), (7, 14),
                                       (8, 14), (9, 15), (10, 15)])
def test_exact_linear_half_up_numerics(tick, value):
    left = AutomationPoint(0, 10)
    right = AutomationPoint(10, 15)
    assert interpolate_integer(left, right, tick) == value


@pytest.mark.parametrize("tick,value", [(0, 15), (1, 14), (2, 14), (3, 13),
                                       (4, 13), (5, 12), (6, 12), (7, 11),
                                       (8, 11), (9, 10), (10, 10)])
def test_negative_slope_half_away_from_zero(tick, value):
    assert interpolate_integer(AutomationPoint(0, 15), AutomationPoint(10, 10), tick) == value


@pytest.mark.parametrize("invalid", ["{}", "[]", "null", "123", "true", "bad"])
def test_reject_invalid_top_level_json(invalid):
    with pytest.raises(MidiWorkstationError):
        decode_automation_plan(invalid.encode())


def test_reject_duplicate_json_fields():
    raw = encode_automation_plan(plan(lane()))
    raw = raw.replace(b'"protocol":', b'"protocol":"unexpected","protocol":')
    with pytest.raises(MidiFormatError, match="Duplicate"):
        decode_automation_plan(raw)


def test_reject_noncanonical_text_when_requested():
    raw = encode_automation_plan(plan(lane()))
    with pytest.raises(MidiFormatError, match="canonical"):
        decode_automation_plan(raw.replace(b'"protocol"', b' "protocol"'))
    assert decode_automation_plan(raw.replace(b'"protocol"', b' "protocol"'),
                                   require_canonical=False) == plan(lane())


def test_schema_rejects_unknown_fields():
    obj = plan(lane()).to_json_obj()
    obj["exec"] = "print('this is not a plugin')"
    with pytest.raises(MidiFormatError):
        decode_automation_plan(json.dumps(obj).encode(), require_canonical=False)


def test_schema_rejects_oversized_json():
    with pytest.raises(MidiWorkstationError):
        decode_automation_plan(b" " * 600_000)


def test_schema_rejects_nonfinite_numbers():
    raw = encode_automation_plan(plan(lane()))
    with pytest.raises(MidiFormatError):
        decode_automation_plan(raw.replace(b'"resolution":120', b'"resolution":NaN'))


def test_one_point_is_valid_constant_step():
    value = lane(points=((481, 64),))
    assert value.start == value.stop == 481
    assert value.maximum_emissions == 1


def test_zero_lanes_are_rejected():
    with pytest.raises(MidiWorkstationError):
        AutomationPlan(HASH, ())


def test_too_many_points_are_rejected():
    with pytest.raises(MidiWorkstationError):
        lane(points=tuple((i, i % 128) for i in range(2049)))


def test_no_hash_leaks_in_decoding_error():
    with pytest.raises(MidiWorkstationError):
        plan(lane(), digest="not-a-digest")
