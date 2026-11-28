"""Read-only control lane extraction and deterministic schema replay."""
import random
from hashlib import sha256
import pytest
from sonumio.midi_workstation.automation_extract import (
    AutomationExtractOptions, extract_automation,
)
from sonumio.midi_workstation.automation_lanes import (
    encode_automation_plan, decode_automation_plan,
)
from sonumio.midi_workstation.automation_render import apply_automation
from sonumio.midi_workstation.contracts import MidiFormatError, MidiLimitError, MidiWorkstationError
from sonumio.midi_workstation.model import MidiEvent, MidiFile, MidiTrack, TimeDivision
from sonumio.midi_workstation.smf import parse_smf, encode_smf


def event(tick, kind, channel, *values):
    return MidiEvent.channel(tick, kind, channel, *values)


def make(*tracks):
    if not tracks:
        tracks = ((event(0, 0xB, 0, 7, 50), event(120, 0xB, 0, 7, 60)),)
    source = MidiFile(1, TimeDivision(480),
                      tuple(MidiTrack.from_events(tuple(events), end=960) for events in tracks))
    return parse_smf(encode_smf(source))


def test_basic_controller_extract():
    source = make()
    plan, report = extract_automation(source)
    assert len(plan.lanes) == 1
    assert plan.lanes[0].parameter == 'cc'
    assert plan.lanes[0].number == 7
    assert [(x.tick, x.value) for x in plan.lanes[0].points] == [(0, 50), (120, 60)]
    assert report.extracted_points == 2
    assert report.source_events_unchanged


def test_generated_plan_can_be_replayed_as_same_midi_semantics():
    source = make((event(0, 0xB, 0, 7, 50), event(120, 0xB, 0, 7, 60),
                   event(230, 0xE, 0, 1, 64)))
    plan, report = extract_automation(source)
    result = apply_automation(source, plan)
    assert len(result.midi.events) == len(source.midi.events)
    assert set(result.midi.events) == set(source.midi.events)
    assert parse_smf(result.binary).midi == result.midi
    assert report.skipped_stateful_messages == 0


def test_extract_reports_no_supported_control_events():
    source = make((event(0, 0x9, 0, 60, 100), event(100, 0x8, 0, 60, 0)))
    plan, report = extract_automation(source)
    assert plan is None
    assert report.lanes == 0
    assert report.plan_sha256 is None


def test_reserved_bank_and_mode_are_skipped_by_default():
    source = make((event(0, 0xB, 0, 0, 4), event(1, 0xB, 0, 32, 9),
                   event(2, 0xB, 0, 99, 4), event(3, 0xB, 0, 123, 0),
                   event(4, 0xB, 0, 7, 77)))
    plan, report = extract_automation(source)
    assert report.skipped_stateful_messages == 4
    assert report.extracted_points == 1
    assert plan.lanes[0].number == 7


def test_strict_stateful_policy_rejects_silent_loss():
    source = make((event(0, 0xB, 0, 0, 8),))
    with pytest.raises(MidiWorkstationError):
        extract_automation(source, AutomationExtractOptions(skip_reserved_cc=False))


def test_channel_filter_excludes_all_other_channels():
    source = make((event(0, 0xB, 1, 7, 11), event(10, 0xB, 0, 7, 22)))
    plan, report = extract_automation(source, AutomationExtractOptions(channel_filter=(1,)))
    assert plan.lanes[0].channel == 1
    assert report.skipped_filtered_messages == 1


def test_controller_filter_is_only_applied_to_cc_family():
    source = make((event(0, 0xB, 0, 7, 50), event(10, 0xB, 0, 10, 65),
                   event(30, 0xE, 0, 0, 64)))
    plan, report = extract_automation(source,
                   AutomationExtractOptions(controller_filter=(10,)))
    assert {lane.parameter for lane in plan.lanes} == {'cc', 'pitch_bend'}
    assert report.skipped_filtered_messages == 1


def test_parameter_filter_only_extracts_requested_family():
    source = make((event(0, 0xB, 0, 7, 80), event(10, 0xE, 0, 3, 62),
                   event(20, 0xD, 0, 40)))
    plan, report = extract_automation(source, AutomationExtractOptions(
                       parameter_filter=('pitch_bend',)))
    assert len(plan.lanes) == 1
    assert plan.lanes[0].parameter == 'pitch_bend'
    assert report.skipped_filtered_messages == 2


def test_duplicate_same_tick_values_rejected():
    source = make((event(10, 0xB, 0, 7, 100), event(10, 0xB, 0, 7, 30)))
    with pytest.raises(MidiFormatError, match='duplicate'):
        extract_automation(source)


def test_duplicate_same_route_across_tracks_is_two_lanes():
    source = make((event(0, 0xB, 0, 7, 90),),
                  (event(100, 0xB, 0, 7, 70),))
    plan, report = extract_automation(source)
    assert report.lanes == 2
    assert [lane.track for lane in plan.lanes] == [0, 1]


def test_maximum_point_budget_is_enforced():
    source = make((event(0, 0xB, 0, 7, 90), event(100, 0xB, 0, 7, 70)))
    with pytest.raises(MidiLimitError):
        extract_automation(source, AutomationExtractOptions(maximum_points=1))


@pytest.mark.parametrize('bad', [True, '3', -1, 16])
def test_invalid_channel_filter_is_rejected(bad):
    with pytest.raises(MidiWorkstationError):
        AutomationExtractOptions(channel_filter=(bad,))


def test_unsorted_or_duplicate_filter_rejected():
    with pytest.raises(MidiWorkstationError):
        AutomationExtractOptions(channel_filter=(2, 1))
    with pytest.raises(MidiWorkstationError):
        AutomationExtractOptions(controller_filter=(7, 7))


def test_extract_is_reproducible_after_encoding():
    source = make((event(0, 0xB, 0, 7, 32), event(10, 0xB, 0, 7, 90),
                   event(20, 0xA, 0, 60, 70), event(30, 0xE, 0, 2, 100)))
    first, _ = extract_automation(source)
    second, _ = extract_automation(parse_smf(encode_smf(source.midi)))
    assert first.sha256 == second.sha256
    assert first == second
    assert decode_automation_plan(encode_automation_plan(first)) == first


def test_randomized_extract_replay_for_multiple_supported_controllers():
    rng = random.Random(10203)
    for _ in range(70):
        rows = []
        for cc in (1, 7, 10, 11):
            ticks = sorted(set(rng.randrange(0, 950) for _ in range(7)))
            rows.extend(event(tick, 0xB, 0, cc, rng.randrange(0, 128)) for tick in ticks)
        rows.sort(key=lambda e: e.tick)
        source = make(tuple(rows))
        plan, report = extract_automation(source)
        assert len(plan.lanes) == 4
        assert report.extracted_points == len(rows)
        result = apply_automation(source, plan)
        assert set(result.midi.events) == set(source.midi.events)
