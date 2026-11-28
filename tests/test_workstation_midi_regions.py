"""MIDI region ownership, clipping, edit atomicity and event-order regressions."""
from dataclasses import replace
from hashlib import sha256
import json
import random

import pytest
from sonumio.midi_workstation.contracts import (
    MidiWorkstationError, MidiFormatError, MidiIntegrityError, MidiLimitError,
)
from sonumio.midi_workstation.model import MidiEvent, MidiFile, MidiTrack, TimeDivision
from sonumio.midi_workstation.smf import encode_smf, parse_smf
from sonumio.midi_workstation.midi_regions import (
    ClipControl, ClipNote, MidiRegion, MidiRegionExtractOptions,
    MidiRegionPasteOptions, encode_region, decode_region, extract_midi_region,
    paste_midi_region,
)


def evt(tick, kind, channel, *data):
    return MidiEvent.channel(tick, kind, channel, *data)


def snapshot(*tracks, fmt=1, end=960):
    if not tracks:
        tracks = ((evt(120, 0x9, 0, 60, 100), evt(240, 0x8, 0, 60, 48),
                   evt(220, 0xB, 0, 7, 78), evt(350, 0x9, 0, 65, 90),
                   evt(460, 0x8, 0, 65, 29)),)
    midi = MidiFile(fmt, TimeDivision(480), tuple(MidiTrack.from_events(tuple(t), end=end) for t in tracks))
    return parse_smf(encode_smf(midi))


def selection(start=0, stop=480, track=0, channel=0, **kw):
    return MidiRegionExtractOptions(track, channel, start, stop, **kw)


def clip(snap=None, **kw):
    source = snapshot() if snap is None else snap
    return extract_midi_region(source, selection(**kw))


def opts(snap, tick=0, track=0, channel=0, **kw):
    return MidiRegionPasteOptions(snap.sha256, track, channel, tick, **kw)


def note_events(midi, ch=0):
    return tuple(e for e in midi.events if e.channel_number == ch and (e.is_note_on or e.is_note_off))


def test_canonical_clip_roundtrip_and_source_identity():
    s = snapshot()
    x = clip(s)
    assert len(x.notes) == 2 and len(x.controls) == 1
    assert [(n.offset, n.stop, n.pitch) for n in x.notes] == [(120, 240, 60), (350, 460, 65)]
    assert decode_region(encode_region(x)) == x
    assert x.sha256 == sha256(encode_region(x)).hexdigest()
    assert x.source_sha256 == s.sha256
    assert x.controls[0] == ClipControl(220, 'cc', 7, 78)


def test_boundary_reject_does_not_mutate_source():
    s = snapshot()
    original = encode_smf(s.midi)
    with pytest.raises(MidiWorkstationError, match='crossing'):
        extract_midi_region(s, selection(start=200, stop=430))
    assert encode_smf(s.midi) == original


def test_boundary_trim_preserves_velocity_and_release():
    s = snapshot()
    x = extract_midi_region(s, selection(start=200, stop=430, boundary='trim'))
    assert x.clipped_boundary_notes == 2
    assert x.notes == (ClipNote(0, 40, 60, 100, 48), ClipNote(150, 80, 65, 90, 29))
    assert x.controls == (ClipControl(20, 'cc', 7, 78),)


def test_boundary_excludes_controllers_exactly_at_stop():
    s = snapshot((evt(0, 0xB, 0, 7, 5), evt(120, 0xB, 0, 7, 12),
                  evt(240, 0xB, 0, 7, 34)))
    x = extract_midi_region(s, selection(stop=240))
    assert [c.value for c in x.controls] == [5, 12]


def test_extract_controls_only_and_note_only():
    s = snapshot((evt(220, 0xB, 0, 7, 78),))
    x = extract_midi_region(s, selection(start=210, stop=230))
    assert not x.notes and len(x.controls) == 1
    y = extract_midi_region(snapshot(), selection(include_controls=False))
    assert len(y.notes) == 2 and not y.controls


def test_paste_into_new_channel_with_repeat_and_pitch_transform():
    source = snapshot()
    dest = snapshot((evt(5, 0xC, 2, 77),), end=1920)
    original = encode_smf(dest.midi)
    x = paste_midi_region(dest, clip(source), opts(dest, tick=500, channel=2, repeats=2, transpose=3, velocity_percent=50))
    assert x.receipt.placed_notes == 4 and x.receipt.placed_controllers == 2
    assert [(e.tick, e.data[0], e.data[1]) for e in note_events(x.midi, 2)] == [
        (620, 63, 50), (740, 63, 48), (850, 68, 45), (960, 68, 29),
        (1100, 63, 50), (1220, 63, 48), (1330, 68, 45), (1440, 68, 29)]
    assert encode_smf(dest.midi) == original
    assert parse_smf(x.encoded).midi == x.midi


def test_paste_rejects_wrong_target_digest():
    s = snapshot()
    with pytest.raises(MidiIntegrityError):
        paste_midi_region(s, clip(), replace(opts(s), target_sha256='f'*64))


def test_paste_rejects_missing_track_or_past_end():
    s = snapshot()
    with pytest.raises(MidiWorkstationError, match='does not exist'):
        paste_midi_region(s, clip(), opts(s, track=2))
    with pytest.raises(MidiLimitError, match='extends'):
        paste_midi_region(s, clip(), opts(s, tick=600))


def test_paste_rejects_same_pitch_conflict():
    s = snapshot()
    with pytest.raises(MidiWorkstationError, match='overlaps'):
        paste_midi_region(s, clip(), opts(s, tick=0))


def test_paste_replaces_fully_contained_notes_and_preserves_boundary():
    s = snapshot()
    x = paste_midi_region(s, clip(), opts(s, tick=0, policy='replace'))
    assert x.receipt.removed_existing_notes == 2
    assert x.receipt.removed_existing_controllers == 1
    assert len(note_events(x.midi)) == 4


def test_pasting_controls_only_never_removes_notes_even_in_replace_mode():
    s = snapshot()
    controls = extract_midi_region(snapshot((evt(220, 0xB, 0, 7, 78),)), selection(start=210, stop=230))
    result = paste_midi_region(s, controls, opts(s, tick=210, policy='replace'))
    assert result.receipt.removed_existing_notes == 0
    assert note_events(result.midi) == note_events(s.midi)


def test_midi_clip_fails_on_dangling_note():
    s = snapshot((evt(10, 0x9, 0, 60, 99),))
    with pytest.raises(MidiWorkstationError, match='dangling'):
        extract_midi_region(s, selection())


def test_midi_clip_rejects_reserved_cc():
    s = snapshot((evt(120, 0xB, 0, 0, 100),))
    with pytest.raises(MidiFormatError, match='Stateful'):
        extract_midi_region(s, selection())
    with pytest.raises(MidiWorkstationError):
        extract_midi_region(s, selection(include_controls=False))


@pytest.mark.parametrize('parameter,number,value', [
    ('cc', 7, 1), ('pitch_bend', None, 8192),
    ('channel_pressure', None, 52), ('poly_pressure', 60, 33),
])
def test_control_roundtrip(parameter, number, value):
    x = ClipControl(5, parameter, number, value)
    e = x.event(40, 5)
    assert e.channel_number == 5
    assert e.tick == 40


def test_clip_rejects_same_time_duplicate_controller():
    x = ClipControl(4, 'cc', 7, 10)
    with pytest.raises(MidiFormatError, match='Conflicting'):
        MidiRegion('0'*64, 0, 0, 10, (), (x, x))


def test_clip_rejects_overlapping_same_pitch():
    with pytest.raises(MidiFormatError, match='Overlapping'):
        MidiRegion('0'*64, 0, 0, 200,
                   (ClipNote(10, 100, 60, 50, 0), ClipNote(40, 100, 60, 60, 0)), ())


def test_decode_rejects_unsupported_and_unknown_json_fields():
    x = clip()
    row = x.to_json_obj()
    row['filesystem_path'] = '../secrets'
    with pytest.raises(MidiFormatError):
        decode_region(json.dumps(row).encode(), require_canonical=False)
    bad = x.to_json_obj()
    bad['protocol'] = 'untrusted'
    with pytest.raises(MidiFormatError):
        decode_region(json.dumps(bad).encode(), require_canonical=False)


def test_decode_rejects_noncanonical_and_duplicate_keys():
    raw = encode_region(clip())
    with pytest.raises(MidiFormatError):
        decode_region(raw.replace(b'"duration":', b' "duration":'))
    with pytest.raises(MidiFormatError):
        decode_region(raw.replace(b'"protocol":', b'"protocol":"x","protocol":'))


@pytest.mark.parametrize('wrong', [b'', b'null', b'[]', b'NaN', b'{}', b'x'*(1100000)])
def test_decode_rejects_oversize_and_malformed_bytes(wrong):
    with pytest.raises(MidiWorkstationError):
        decode_region(wrong)


def test_paste_controller_collision_rejected():
    s = snapshot()
    controller_only = extract_midi_region(snapshot((evt(220, 0xB, 0, 7, 78),)), selection(start=210, stop=230))
    with pytest.raises(MidiWorkstationError, match='controller conflicts'):
        paste_midi_region(s, controller_only, opts(s, tick=210))


def test_controller_clip_noop_other_source_track_preserved():
    s = snapshot((evt(120, 0x9, 0, 60, 100), evt(240, 0x8, 0, 60, 0)),
                 (evt(100, 0xB, 1, 7, 30),), end=960)
    one = snapshot((evt(200, 0xB, 1, 7, 99),), end=960)
    clip_control = extract_midi_region(one, selection(track=0, channel=1, start=190, stop=210))
    result = paste_midi_region(s, clip_control, opts(s, track=1, channel=1, tick=300))
    assert result.midi.tracks[0] == s.midi.tracks[0]


def test_cross_track_same_channel_conflict_fails_closed():
    s = snapshot((evt(200, 0x9, 0, 67, 99), evt(250, 0x8, 0, 67, 0)),
                 (evt(100, 0xC, 0, 2),), end=960)
    original = snapshot((evt(120, 0x9, 0, 67, 100), evt(240, 0x8, 0, 67, 0)), end=960)
    clip_notes = extract_midi_region(original, selection(stop=240))
    with pytest.raises(MidiWorkstationError, match='another track'):
        paste_midi_region(s, clip_notes, opts(s, track=1, channel=0, tick=100))


def test_randomized_transpose_roundtrip_and_source_integrity():
    rng = random.Random(43210)
    for i in range(80):
        pitch = rng.randint(30, 70)
        start = rng.randint(10, 300)
        duration = rng.randint(10, 100)
        base = snapshot((evt(start, 0x9, 0, pitch, 88),
                         evt(start+duration, 0x8, 0, pitch, 12)), end=960)
        x = extract_midi_region(base, selection())
        target = snapshot((evt(0, 0xC, 3, 10),), end=960)
        output = paste_midi_region(target, x, opts(target, channel=3, tick=100,
                                                 transpose=1, velocity_percent=100))
        assert len(note_events(output.midi, 3)) == 2
        assert note_events(output.midi, 3)[0].data[0] == pitch + 1
        assert base.sha256 == sha256(encode_smf(base.midi)).hexdigest()
        assert parse_smf(output.encoded).midi == output.midi
