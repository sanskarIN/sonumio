"""State-chase regression tests; seeking never triggers external MIDI playback."""
from hashlib import sha256
from fractions import Fraction
import pytest

from sonumio.midi_workstation.contracts import MidiWorkstationError
from sonumio.midi_workstation.midi_seek import (
    inspect_midi_seek, MidiSeekOptions, MidiSeekResult,
)
from sonumio.midi_workstation.model import MidiEvent, MidiFile, MidiTrack, TimeDivision
from sonumio.midi_workstation.smf import parse_smf, encode_smf


def cc(tick, number, value, channel=0):
    return MidiEvent.channel(tick, 0xB, channel, number, value)


def msg(tick, family, channel, *data):
    return MidiEvent.channel(tick, family, channel, *data)


def midi(*tracks, fmt=1, end=960, ppqn=480):
    if not tracks:
        tracks = ((msg(0, 0x9, 0, 60, 100), msg(200, 0x8, 0, 60, 0)),)
    source = MidiFile(fmt, TimeDivision(ppqn), tuple(
        MidiTrack.from_events(tuple(track), end=end) for track in tracks))
    return parse_smf(encode_smf(source))


def seek(source, tick, **kwargs):
    return inspect_midi_seek(source, MidiSeekOptions(tick, **kwargs))


def routes(result):
    return tuple((e.tick, e.kind, e.channel_number, e.data) for e in result.chase_events)


def test_start_of_song_does_not_chase_events_at_same_tick():
    source = midi((cc(0, 7, 98), msg(0, 0xC, 0, 12)))
    result = seek(source, 0)
    assert result.chase_events == ()
    assert result.held_notes == ()
    assert result.report.seek_microseconds_numerator == 0


def test_controller_before_tick_is_restored():
    source = midi((cc(0, 7, 91), cc(20, 7, 75), cc(80, 11, 127)))
    result = seek(source, 40)
    assert routes(result) == ((40, 0xB, 0, b'\x07K'),)
    assert result.report.scanned_events == 2


def test_controller_exactly_at_seek_tick_is_not_restored():
    source = midi((cc(10, 7, 90), cc(20, 7, 10)))
    assert seek(source, 20).chase_events[0].data[-1] == 90
    assert seek(source, 21).chase_events[0].data[-1] == 10


def test_multiple_channels_and_controllers_chase_canonically():
    source = midi((cc(0, 11, 50, 1), cc(0, 7, 70, 0), cc(0, 10, 64, 0),
                   cc(0, 7, 44, 1), msg(0, 0xE, 1, 0, 64)))
    result = seek(source, 100)
    assert [(e.channel_number, e.kind, e.data[0]) for e in result.chase_events] == [
        (0, 0xB, 7), (0, 0xB, 10), (1, 0xB, 7), (1, 0xB, 11), (1, 0xE, 0),
    ]


def test_bank_select_precedes_program_and_expression():
    source = midi((cc(0, 0, 2), cc(1, 32, 44), msg(2, 0xC, 0, 18), cc(3, 7, 99)))
    result = seek(source, 5)
    assert [(e.kind, e.data) for e in result.chase_events] == [
        (0xB, b'\x00\x02'), (0xB, b'\x20\x2c'),
        (0xC, b'\x12'), (0xB, b'\x07\x63'),
    ]


def test_unsafe_rpn_and_nrpn_are_excluded_from_chase():
    source = midi((cc(0, 99, 1), cc(1, 98, 2), cc(2, 6, 64),
                   cc(3, 38, 20), cc(4, 7, 70)))
    result = seek(source, 10)
    assert len(result.chase_events) == 1
    assert result.chase_events[0].data == bytes((7, 70))
    assert result.report.stateful_parameter_messages_not_restored == 4


def test_channel_modes_do_not_get_replayed():
    source = midi((cc(0, 123, 0), cc(1, 7, 55), cc(2, 120, 0)))
    result = seek(source, 3)
    assert len(result.chase_events) == 1
    assert result.report.channel_mode_events_seen == 2
    assert all(e.data[0] not in (120, 123) for e in result.chase_events)


def test_held_note_is_reported_without_midi_note_on():
    source = midi((msg(0, 0x9, 0, 67, 111), msg(200, 0x8, 0, 67, 40)))
    result = seek(source, 100)
    assert result.chase_events == ()
    assert len(result.held_notes) == 1
    note = result.held_notes[0]
    assert (note.pitch, note.velocity, note.start_tick) == (67, 111, 0)
    assert note.key_release_tick is None
    assert result.report.original_note_ons_replayed is False


def test_note_off_removes_held_note_after_tick():
    source = midi((msg(10, 0x9, 0, 60, 100), msg(100, 0x8, 0, 60, 10)))
    assert len(seek(source, 99).held_notes) == 1
    assert len(seek(source, 100).held_notes) == 1
    assert seek(source, 101).held_notes == ()


def test_stale_external_source_is_not_mutated():
    source = midi()
    prior = encode_smf(source.midi)
    assert seek(source, 80).report.source_sha256 == source.sha256
    assert encode_smf(source.midi) == prior


def test_cross_track_note_off_closes_same_channel_note():
    source = midi((msg(0, 0x9, 0, 64, 110),),
                  (msg(50, 0x8, 0, 64, 0),))
    assert len(seek(source, 50).held_notes) == 1
    assert seek(source, 51).held_notes == ()


def test_overlapping_same_pitch_uses_first_on_first_off():
    source = midi((msg(0, 0x9, 0, 60, 100), msg(10, 0x9, 0, 60, 120),
                   msg(20, 0x8, 0, 60, 0), msg(30, 0x8, 0, 60, 0)))
    result = seek(source, 25)
    assert [(n.start_tick, n.velocity) for n in result.held_notes] == [(10, 120)]


def test_pedal_keeps_key_audible_after_key_release():
    source = midi((cc(0, 64, 127), msg(10, 0x9, 1, 60, 100),
                   msg(20, 0x8, 1, 60, 0), cc(30, 64, 0)))
    # CC pedal is on channel zero, while note is channel one: no sustain.
    assert len(seek(source, 25).held_notes) == 0


def test_matching_channel_pedal_retains_sustained_key():
    source = midi((cc(0, 64, 127), msg(10, 0x9, 0, 60, 100),
                   msg(20, 0x8, 0, 60, 0), cc(30, 64, 0)))
    result = seek(source, 25)
    assert result.report.active_keys == 0
    assert result.report.sustained_keys == 1
    assert result.held_notes[0].key_released
    assert result.held_notes[0].key_release_tick == 20
    assert seek(source, 31).held_notes == ()


def test_repress_same_pitch_under_sustain_has_two_active_envelopes():
    source = midi((cc(0, 64, 127), msg(10, 0x9, 0, 60, 90),
                   msg(20, 0x8, 0, 60, 0), msg(30, 0x9, 0, 60, 120)))
    result = seek(source, 40)
    assert result.report.active_keys == 1
    assert result.report.sustained_keys == 1
    assert {n.velocity for n in result.held_notes} == {90, 120}


def test_all_sound_off_closes_active_and_sustained():
    source = midi((cc(0, 64, 127), msg(10, 0x9, 0, 60, 90),
                   msg(20, 0x8, 0, 60, 0), cc(30, 120, 0)))
    assert seek(source, 31).held_notes == ()
    assert seek(source, 31).report.channel_mode_events_seen == 1


def test_reset_all_controllers_releases_pedal_and_clears_expression():
    source = midi((cc(0, 64, 127), cc(2, 7, 80),
                   msg(10, 0x9, 0, 60, 90), msg(20, 0x8, 0, 60, 0),
                   cc(30, 121, 0)))
    result = seek(source, 31)
    assert result.held_notes == ()
    assert all(e.data[0] != 7 for e in result.chase_events)


def test_poly_pressure_is_never_replayed():
    source = midi((msg(0, 0xA, 0, 60, 100), msg(2, 0xD, 0, 48)))
    result = seek(source, 4)
    assert len(result.chase_events) == 1
    assert result.chase_events[0].kind == 0xD
    assert result.report.unknown_poly_pressure_not_restored == 1


def test_no_sysex_is_executed_on_seek():
    source = midi((MidiEvent.sysex(20, 0xF0, b'\x01\xf7'),
                   MidiEvent.meta(30, 1, b'note')))
    result = seek(source, 50)
    assert result.report.opaque_sysex_not_executed == 1
    assert result.chase_events == ()


@pytest.mark.parametrize("include_name,excluded_kind", [
    ("include_bank_program", 0xC),
    ("include_cc", 0xB),
    ("include_pitch_bend", 0xE),
    ("include_channel_pressure", 0xD),
])
def test_chase_option_disables_family(include_name, excluded_kind):
    source = midi((msg(0, 0xC, 0, 9), cc(1, 7, 88),
                   msg(2, 0xE, 0, 0, 64), msg(3, 0xD, 0, 20)))
    out = seek(source, 4, **{include_name: False})
    assert all(e.kind != excluded_kind for e in out.chase_events)


def test_metadata_does_not_cause_synthetic_program_or_tempo():
    source = midi((MidiEvent.meta(0, 0x51, (375000).to_bytes(3, 'big')),))
    result = seek(source, 480)
    assert result.report.seek_microseconds_numerator == 375000
    assert result.report.seek_microseconds_denominator == 1
    assert result.chase_events == ()


def test_explicit_format_two_track_is_required():
    source = midi((cc(0, 7, 25),), (cc(0, 7, 35),), fmt=2)
    with pytest.raises(MidiWorkstationError, match="requires one explicit"):
        seek(source, 20)
    assert seek(source, 20, track=1).chase_events[0].data[-1] == 35


def test_track_index_bounds_are_checked():
    source = midi()
    with pytest.raises(MidiWorkstationError):
        seek(source, 20, track=10)


def test_seek_past_track_end_rejected():
    source = midi(end=240)
    with pytest.raises(MidiWorkstationError):
        seek(source, 241)


def test_active_note_report_can_be_excluded_without_replaying_notes():
    source = midi()
    result = seek(source, 50, report_held_notes=False)
    assert result.held_notes == ()
    assert result.report.active_keys == 1


@pytest.mark.parametrize("tick", [0, 1, 40, 90, 200, 400, 959, 960])
def test_all_seek_boundaries_are_deterministic(tick):
    source = midi((cc(0, 7, 20), cc(120, 7, 65),
                   msg(20, 0x9, 0, 61, 110), msg(240, 0x8, 0, 61, 0)))
    a = seek(source, tick)
    b = seek(source, tick)
    assert a == b
    assert all(x.tick == tick for x in a.chase_events)


def test_unrelated_channels_preserve_independent_sustain():
    source = midi((cc(0, 64, 127, 1), msg(10, 0x9, 1, 60, 90),
                   msg(20, 0x8, 1, 60, 0), msg(30, 0x9, 0, 65, 80)))
    result = seek(source, 40)
    assert result.report.active_keys == 1
    assert result.report.sustained_keys == 1
    assert {(x.channel, x.pitch) for x in result.held_notes} == {(0, 65), (1, 60)}
