"""Immutable multi-lane automation edit operations, collision and clock policy."""
from hashlib import sha256
from dataclasses import replace
from fractions import Fraction
import random

import pytest
from sonumio.midi_workstation.automation_lanes import (
    AutomationLane, AutomationPlan, AutomationPoint,
)
from sonumio.midi_workstation.automation_operations import (
    replace_lane, add_lanes, remove_lanes, trim_plan, shift_plan,
    stretch_plan, scale_lane_values, transpose_pressure_pitch,
    compare_automation_plans,
)
from sonumio.midi_workstation.contracts import (
    MidiIntegrityError, MidiWorkstationError, MidiFormatError,
)

HASH = 'b' * 64


def lane(number=7, points=((0, 0), (200, 50), (400, 100)),
         curve='step', track=0, channel=0, parameter='cc'):
    if parameter in ('pitch_bend', 'channel_pressure'):
        number = None
    return AutomationLane(track, channel, parameter, number, curve, 20,
                          tuple(AutomationPoint(*p) for p in points))


def plan(*lanes):
    return AutomationPlan(HASH, tuple(sorted(lanes, key=lambda x: x.key)))


def test_replace_lane_changes_only_target_route():
    source = plan(lane(7), lane(10))
    changed = lane(7, points=((0, 30), (400, 90)))
    after, report = replace_lane(source, changed)
    assert after.lanes == (changed, lane(10))
    assert report.operation == 'replace_lane'
    assert report.source_pin_preserved
    assert source.lanes[0] == lane(7)


def test_replace_missing_lane_fails_closed():
    with pytest.raises(MidiWorkstationError):
        replace_lane(plan(lane(7)), lane(10))


def test_add_unique_lanes_and_canonical_order():
    source = plan(lane(10))
    after, report = add_lanes(source, (lane(7),))
    assert [x.number for x in after.lanes] == [7, 10]
    assert report.after_lanes == 2


def test_add_duplicate_route_fails():
    with pytest.raises(MidiFormatError):
        add_lanes(plan(lane(7)), (lane(7),))


def test_remove_lane_preserves_remaining():
    source = plan(lane(7), lane(10))
    after, report = remove_lanes(source, (lane(7).key,))
    assert after.lanes == (lane(10),)
    assert report.after_lanes == 1


def test_removing_last_lane_requires_nonempty_plan():
    with pytest.raises(MidiWorkstationError):
        remove_lanes(plan(lane(7)), (lane(7).key,))


def test_ambiguous_removal_routes_are_rejected():
    source = plan(lane(7), lane(10))
    with pytest.raises(MidiWorkstationError):
        remove_lanes(source, (lane(7).key, lane(7).key))


def test_trim_inserts_exact_interpolated_boundary_points():
    source = plan(lane(7, curve='linear', points=((0, 0), (100, 100))))
    after, report = trim_plan(source, 20, 80)
    assert [(x.tick, x.value) for x in after.lanes[0].points] == [(20, 20), (80, 80)]
    assert report.source_pin_preserved


def test_trim_step_hold_follows_original_value_before_next_point():
    source = plan(lane(7, points=((0, 50), (200, 90))))
    after, _ = trim_plan(source, 50, 100)
    assert [(p.tick, p.value) for p in after.lanes[0].points] == [(50, 50), (100, 50)]


def test_trim_drops_lanes_outside_window():
    source = plan(lane(7, points=((0, 10),)), lane(10, points=((100, 30),)))
    after, report = trim_plan(source, 90, 200)
    assert len(after.lanes) == 1
    assert after.lanes[0].number == 10
    assert report.after_lanes == 1


def test_trim_nonoverlapping_window_fails():
    with pytest.raises(MidiWorkstationError):
        trim_plan(plan(lane(7, points=((0, 1),))), 100, 200)


def test_shift_is_absolute_and_deterministic():
    source = plan(lane(7), lane(10))
    after, receipt = shift_plan(source, 120)
    assert after.lanes[0].start == 120
    assert after.lanes[0].stop == 520
    assert receipt.before_sha256 == source.sha256
    assert receipt.after_sha256 == after.sha256
    assert receipt.before_sha256 != receipt.after_sha256


def test_shift_past_zero_fails_without_partial_edit():
    source = plan(lane(7))
    with pytest.raises(MidiWorkstationError):
        shift_plan(source, -1)
    assert source.lanes[0].start == 0


def test_shifting_by_zero_is_a_no_op():
    source = plan(lane(7))
    assert shift_plan(source, 0)[0] == source


def test_stretch_double_is_exact():
    source = plan(lane(7))
    after, report = stretch_plan(source, 2, 1)
    assert [p.tick for p in after.lanes[0].points] == [0, 400, 800]
    assert after.lanes[0].resolution == 40
    assert report.operation == 'stretch'


def test_stretch_scale_half_is_exact():
    source = plan(lane(7))
    after, _ = stretch_plan(source, 1, 2)
    assert [p.tick for p in after.lanes[0].points] == [0, 100, 200]
    assert after.lanes[0].resolution == 10


def test_stretch_collision_after_quantization_fails_closed():
    source = plan(lane(7, points=((0, 0), (1, 2), (2, 4))))
    with pytest.raises(MidiFormatError):
        stretch_plan(source, 1, 4)


def test_stretch_origin_keeps_reference_tick_stationary():
    source = plan(lane(7, points=((100, 10), (200, 30))))
    after, _ = stretch_plan(source, 2, 1, origin_tick=100)
    assert [p.tick for p in after.lanes[0].points] == [100, 300]


def test_stretch_cannot_exceed_negative_time():
    source = plan(lane(7, points=((100, 10), (200, 30))))
    with pytest.raises(MidiWorkstationError):
        stretch_plan(source, 3, 1, origin_tick=300)


def test_gain_scaling_exact_positive():
    source = plan(lane(7, points=((0, 0), (100, 20), (400, 50))))
    after, report = scale_lane_values(source, lane(7).key, 2, 1)
    assert [p.value for p in after.lanes[0].points] == [0, 40, 100]
    assert report.source_pin_preserved


def test_gain_scaling_overflow_fails_closed_by_default():
    source = plan(lane(7))
    with pytest.raises(MidiWorkstationError):
        scale_lane_values(source, lane(7).key, 2, 1)


def test_gain_scaling_explicit_clip():
    source = plan(lane(7))
    after, report = scale_lane_values(source, lane(7).key, 2, 1, clip=True)
    assert [p.value for p in after.lanes[0].points] == [0, 100, 127]
    assert report.source_pin_preserved


def test_gain_scaling_bend_defaults_to_center_8192():
    source = plan(lane(points=((0, 8192), (20, 8193), (40, 8191)), parameter='pitch_bend'))
    after, _ = scale_lane_values(source, source.lanes[0].key, 2, 1)
    assert [p.value for p in after.lanes[0].points] == [8192, 8194, 8190]


def test_gain_scaling_rejects_invalid_denominator():
    source = plan(lane(7))
    with pytest.raises(MidiWorkstationError):
        scale_lane_values(source, lane(7).key, 10, 0)


def test_poly_pressure_pitch_transposition_only_affects_pitch_targets():
    source = plan(lane(10), lane(60, points=((0, 10),), parameter='poly_pressure'))
    after, report = transpose_pressure_pitch(source, 2)
    assert [l.number for l in after.lanes] == [10, 62]
    assert report.operation == 'transpose_poly_pressure'


def test_poly_pressure_overflow_fails_closed():
    source = plan(lane(127, points=((0, 10),), parameter='poly_pressure'))
    with pytest.raises(MidiWorkstationError):
        transpose_pressure_pitch(source, 1)


def test_compare_reports_added_removed_and_changed_routes():
    before = plan(lane(7), lane(10))
    after = plan(lane(10, points=((0, 80),)), lane(11))
    report = compare_automation_plans(before, after)
    assert report['routes_removed'] == [lane(7).key]
    assert report['routes_added'] == [lane(11).key]
    assert report['routes_changed'] == [lane(10).key]
    assert report['routes_unchanged'] == 0


def test_compare_rejects_different_source_pins():
    before = plan(lane(7))
    other = replace(before, source_sha256='a'*64)
    with pytest.raises(MidiIntegrityError):
        compare_automation_plans(before, other)


def test_edit_sequence_preserves_source_sha_and_does_not_mutate_inputs():
    source = plan(lane(7), lane(10))
    first, _ = trim_plan(source, 20, 380)
    second, _ = shift_plan(first, 50)
    third, _ = scale_lane_values(second, second.lanes[0].key, 1, 2)
    assert third.source_sha256 == source.source_sha256
    assert source.lanes[0].points[0].tick == 0
    assert third.lanes[0].points[0].tick == 70
    assert len(third.lanes) == 2


def test_random_shift_then_inverse_is_bit_exact():
    rng = random.Random(9088)
    for _ in range(80):
        start = rng.randint(0, 500)
        end = rng.randint(start+1, 900)
        base = plan(lane(points=((start, rng.randrange(128)),
                                 (end, rng.randrange(128)))))
        amount = rng.randint(-start, 960-end)
        shifted, _ = shift_plan(base, amount)
        restored, _ = shift_plan(shifted, -amount)
        assert restored == base
        assert restored.sha256 == base.sha256
