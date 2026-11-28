"""MIDI rendering and source-event preservation regression suite."""
from hashlib import sha256
import random
import pytest
from sonumio.midi_workstation.automation_lanes import AutomationPoint, AutomationLane, AutomationPlan
from sonumio.midi_workstation.automation_render import (
    apply_automation, render_lane, event_route, route_value, lane_event,
)
from sonumio.midi_workstation.contracts import MidiLimitError, MidiWorkstationError, MidiIntegrityError
from sonumio.midi_workstation.model import MidiEvent, MidiFile, MidiTrack, TimeDivision
from sonumio.midi_workstation.smf import encode_smf, parse_smf


def note(tick, kind, channel=0, pitch=60, velocity=100):
    return MidiEvent.channel(tick, kind, channel, pitch, velocity)


def fixture(*tracks, fmt=1, end=960):
    if not tracks:
        tracks = ((note(0, 9), note(960, 8)),)
    midi = MidiFile(fmt, TimeDivision(480),
                    tuple(MidiTrack.from_events(tuple(events), end=end) for events in tracks))
    return parse_smf(encode_smf(midi))


def lane(*, track=0, channel=0, parameter="cc", number=7,
         curve="step", points=((0, 0), (480, 127)), resolution=120):
    if parameter in ("pitch_bend", "channel_pressure"):
        number = None
    return AutomationLane(track, channel, parameter, number, curve, resolution,
                          tuple(AutomationPoint(*p) for p in points))


def apply(snapshot, *lanes, policy="replace"):
    return apply_automation(snapshot, AutomationPlan(snapshot.sha256,
                  tuple(sorted(lanes, key=lambda item: item.key)), policy))


@pytest.mark.parametrize("parameter,number,values,kind", [
    ("cc", 7, (0, 127), 0xB),
    ("cc", 10, (64, 0), 0xB),
    ("cc", 64, (127, 0), 0xB),
    ("channel_pressure", None, (0, 127), 0xD),
    ("poly_pressure", 61, (8, 90), 0xA),
    ("pitch_bend", None, (0, 16383), 0xE),
])
def test_render_midi_parameter_families(parameter, number, values, kind):
    control = lane(parameter=parameter, number=number,
                   points=((0, values[0]), (100, values[1])))
    events = render_lane(control)
    assert len(events) == 2
    assert all(event.kind == kind for event in events)
    assert [route_value(e) for e in events] == list(values)
    assert all(event.channel_number == 0 for event in events)


def test_empty_segments_still_emit_anchor():
    events = render_lane(lane(points=((0, 12),)))
    assert len(events) == 1
    assert route_value(events[0]) == 12


@pytest.mark.parametrize("resolution", [1, 2, 3, 7, 15, 120, 1000])
def test_interpolation_grid_and_exact_endpoint(resolution):
    control = lane(curve="linear", resolution=resolution,
                   points=((10, 0), (1000, 127)))
    events = render_lane(control)
    assert events[0].tick == 10
    assert events[-1].tick == 1000
    assert all(events[i].tick < events[i+1].tick for i in range(len(events)-1))
    assert all(0 <= route_value(e) <= 127 for e in events)
    assert len(events) <= control.maximum_emissions


def test_repeated_midi_values_are_compressed_with_endpoints_retained():
    control = lane(curve="linear", resolution=1, points=((0, 0), (1000, 1)))
    events = render_lane(control)
    assert len(events) <= 3
    assert events[0].tick == 0
    assert events[-1].tick == 1000
    assert events[-1].data[-1] == 1


def test_replay_is_bit_identical():
    snapshot = fixture()
    lanes = (lane(number=7, curve="linear"), lane(number=10, points=((0, 64),)))
    a = apply(snapshot, *lanes)
    b = apply(snapshot, *lanes)
    assert a.binary == b.binary
    assert a.report.as_dict() == b.report.as_dict()
    assert snapshot.sha256 == sha256(encode_smf(snapshot.midi)).hexdigest()


def test_sustain_and_pitch_bend_are_preserved_with_unrelated_lane():
    snapshot = fixture((note(0, 9), MidiEvent.channel(20, 0xB, 0, 64, 127),
                        MidiEvent.channel(100, 0xE, 0, 0, 64),
                        note(200, 8)))
    result = apply(snapshot, lane(number=7, points=((0, 80), (200, 90))))
    unchanged = tuple(x for x in snapshot.midi.events
                      if x.kind in (0x8, 0x9, 0xE) or x.kind == 0xB and x.data[0] == 64)
    unchanged_result = tuple(x for x in result.midi.events
                             if x.kind in (0x8, 0x9, 0xE) or x.kind == 0xB and x.data[0] == 64)
    assert unchanged_result == unchanged


def test_automation_event_precedes_same_tick_note_on():
    snapshot = fixture()
    output = apply(snapshot, lane(points=((0, 100),)))
    assert output.midi.tracks[0].events[0].kind == 0xB
    assert output.midi.tracks[0].events[1].is_note_on


def test_reject_collisions_on_selected_track():
    source = fixture((note(0, 9), MidiEvent.channel(100, 0xB, 0, 7, 64), note(300, 8)))
    with pytest.raises(MidiWorkstationError, match="already contains"):
        apply(source, lane(points=((0, 10), (200, 40))), policy="reject")


def test_replacement_removes_only_selected_controller_and_interval():
    source = fixture((MidiEvent.channel(50, 0xB, 0, 7, 3),
                     MidiEvent.channel(100, 0xB, 0, 7, 4),
                     MidiEvent.channel(200, 0xB, 0, 10, 5),
                     MidiEvent.channel(800, 0xB, 0, 7, 6)))
    result = apply(source, lane(points=((100, 30), (200, 40))))
    values = [(x.tick, x.data[1]) for x in result.midi.events
              if x.kind == 0xB and x.data[0] == 7]
    assert values == [(50, 3), (100, 30), (200, 40), (800, 6)]
    assert result.report.removed_events == 1


def test_cross_track_same_controller_interval_is_rejected():
    source = fixture((note(0, 9), note(100, 8)),
                     (MidiEvent.channel(50, 0xB, 0, 7, 48),))
    with pytest.raises(MidiWorkstationError, match="Another MIDI track"):
        apply(source, lane(points=((0, 10), (200, 90))))


def test_nonmatching_channel_in_other_track_is_safe():
    source = fixture((note(0, 9), note(100, 8)),
                     (MidiEvent.channel(50, 0xB, 1, 7, 48),))
    result = apply(source, lane(points=((0, 10), (200, 90))))
    assert result.midi.tracks[1] == source.midi.tracks[1]


def test_track_end_is_enforced():
    source = fixture((note(0, 9), note(200, 8)), end=480)
    with pytest.raises(MidiWorkstationError, match="end marker"):
        apply(source, lane(points=((0, 40), (900, 100))))


def test_wrong_source_sha_fails_before_processing():
    source = fixture()
    bad = AutomationPlan("a"*64, (lane(),))
    with pytest.raises(MidiIntegrityError, match="stale"):
        apply_automation(source, bad)


def test_multiple_lanes_same_track_have_canonical_order():
    source = fixture()
    result = apply(source, lane(number=7), lane(number=10))
    assert result.midi.tracks[0].events[0].kind == 0xB
    assert result.midi.tracks[0].events[1].kind == 0xB
    assert result.midi.tracks[0].events[0].data[0] == 7
    assert result.midi.tracks[0].events[1].data[0] == 10


def test_preserves_sysex_opaque_metadata_and_unknown_ccs():
    source = fixture((MidiEvent.meta(0, 1, b"original composition"),
                     MidiEvent.sysex(20, 0xF0, b"\x01\x02\xF7"),
                     MidiEvent.channel(100, 0xB, 0, 99, 3)))
    result = apply(source, lane(number=11, points=((50, 20),)))
    for old in source.midi.events:
        if not old.is_eot:
            assert old in result.midi.events


def test_explicit_format_zero_works():
    source = fixture(fmt=0)
    result = apply(source, lane())
    assert result.midi.format == 0
    assert len(result.midi.tracks) == 1


def test_format_two_silent_parallel_track_untouched():
    source = fixture((note(0, 9), note(200, 8)),
                     (note(0, 9, 0, 64), note(200, 8, 0, 64)), fmt=2)
    output = apply(source, lane(track=1, points=((0, 80),)))
    assert output.midi.tracks[0] == source.midi.tracks[0]


def test_randomized_control_survives_encode_decode_semantics():
    rng = random.Random(1127)
    source = fixture()
    for _ in range(120):
        values = sorted(set(rng.randrange(0, 960) for i in range(6)))
        points = tuple((tick, rng.randrange(128)) for tick in values)
        control = lane(number=11, curve=rng.choice(("step", "linear")),
                       resolution=rng.randrange(1, 100), points=points)
        output = apply(source, control)
        assert parse_smf(output.binary).midi == output.midi
        assert output.report.added_events >= len(points)


def test_stale_plan_does_not_change_original_data():
    source = fixture()
    original = encode_smf(source.midi)
    with pytest.raises(MidiIntegrityError):
        apply_automation(source, AutomationPlan("0"*64, (lane(),)))
    assert encode_smf(source.midi) == original
