"""Offline capture timestamps, punch regions and note safety tests."""
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
import json
import random
import pytest

from sonumio.midi_workstation.contracts import (
    MidiFormatError, MidiIntegrityError, MidiWorkstationError,
)
from sonumio.midi_workstation.midi_take import (
    TakeEvent, MidiTake, encode_take, decode_take, import_take, _TakeClock,
)
from sonumio.midi_workstation.model import MidiEvent, MidiFile, MidiTrack, TimeDivision
from sonumio.midi_workstation.smf import encode_smf, parse_smf


def event(tick, family, channel, *data):
    return MidiEvent.channel(tick, family, channel, *data)


def source(*tracks, end=960, format=1, division=TimeDivision(480)):
    if not tracks:
        tracks = ((event(0, 0x9, 0, 60, 100), event(120, 0x8, 0, 60, 0)),)
    mid = MidiFile(format, division, tuple(MidiTrack.from_events(tuple(track), end=end)
                                           for track in tracks))
    return parse_smf(encode_smf(mid))


def packet(microseconds, family, channel=0, *data):
    message = event(0, family, channel, *data)
    return TakeEvent(microseconds, message.status, message.data)


def take(snapshot, *events, start=0, stop=960, policy='overdub',
         dangling='reject', latency=0, target_track=0, channel=0):
    return MidiTake(snapshot.sha256, target_track, channel, start, stop,
                    latency, policy, dangling, tuple(events))


def _note_events(mid):
    return tuple(e for e in mid.events if e.is_note_on or e.is_note_off)


def test_canonical_capture_json_roundtrip():
    base = source()
    value = take(base, packet(250000, 0x9, 0, 64, 100),
                 packet(500000, 0x8, 0, 64, 0))
    raw = encode_take(value)
    assert decode_take(raw) == value
    assert value.sha256 == sha256(raw).hexdigest()


def test_reject_unknown_json_fields():
    base = source()
    value = take(base, packet(0, 0xB, 0, 7, 100))
    row = value.to_json_obj()
    row['external_path'] = '../../private'
    with pytest.raises(MidiFormatError):
        decode_take(json.dumps(row).encode(), require_canonical=False)


def test_reject_duplicate_json_fields():
    base = source()
    value = take(base, packet(0, 0xB, 0, 7, 100))
    raw = encode_take(value).replace(b'"protocol":', b'"protocol":"fake","protocol":')
    with pytest.raises(MidiFormatError):
        decode_take(raw)


def test_reject_noncanonical_json_text():
    base = source()
    value = take(base, packet(0, 0xB, 0, 7, 100))
    raw = encode_take(value)
    with pytest.raises(MidiFormatError):
        decode_take(raw.replace(b'"protocol"', b' "protocol"'))


@pytest.mark.parametrize('data', [b'{}', b'null', b'[]', b'NaN', b'', b'x'*1100000])
def test_broken_json_fails_without_code_execution(data):
    with pytest.raises(MidiWorkstationError):
        decode_take(data)


def test_import_notes_at_exact_tempo_ticks():
    base = source()
    incoming = take(base, packet(250000, 0x9, 0, 64, 101),
                    packet(500000, 0x8, 0, 64, 30))
    result = import_take(base, incoming)
    notes = _note_events(result.midi)
    assert [(x.tick, x.data[0]) for x in notes] == [
        (0, 60), (120, 60), (240, 64), (480, 64),
    ]
    assert result.receipt.generated_note_offs == 0
    assert result.receipt.maximum_quantization_error_us_numerator == 0


def test_replace_only_notes_fully_within_punch():
    base = source((event(0, 0x9, 0, 60, 100), event(120, 0x8, 0, 60, 0),
                   event(350, 0x9, 0, 65, 110), event(450, 0x8, 0, 65, 0),
                   event(600, 0x9, 0, 62, 100), event(800, 0x8, 0, 62, 0)))
    incoming = take(base, packet(375000, 0x9, 0, 67, 90),
                    packet(437500, 0x8, 0, 67, 0), start=300, stop=500,
                    policy='replace')
    result = import_take(base, incoming)
    notes = _note_events(result.midi)
    assert [(e.tick, e.data[0]) for e in notes] == [
        (0, 60), (120, 60), (360, 67), (420, 67),
        (600, 62), (800, 62),
    ]
    assert result.receipt.removed_original_note_events == 2


def test_replace_preserves_boundary_crossing_notes():
    base = source((event(100, 0x9, 0, 60, 100), event(400, 0x8, 0, 60, 0)))
    incoming = take(base, packet(250000, 0x9, 0, 67, 100),
                    packet(300000, 0x8, 0, 67, 0),
                    start=200, stop=500, policy='replace')
    result = import_take(base, incoming)
    assert [e.data[0] for e in _note_events(result.midi)] == [60, 67, 67, 60]
    assert result.receipt.preserved_cross_boundary_note_events == 2


def test_overdub_rejects_same_key_overlap():
    base = source((event(0, 0x9, 0, 60, 100), event(500, 0x8, 0, 60, 0)))
    incoming = take(base, packet(250000, 0x9, 0, 60, 110),
                    packet(300000, 0x8, 0, 60, 0))
    with pytest.raises(MidiWorkstationError, match='Overdub'):
        import_take(base, incoming)


def test_overdub_allows_same_pitch_after_previous_note_ends():
    base = source((event(0, 0x9, 0, 60, 100), event(100, 0x8, 0, 60, 0)))
    incoming = take(base, packet(250000, 0x9, 0, 60, 110),
                    packet(300000, 0x8, 0, 60, 0))
    result = import_take(base, incoming)
    assert len(_note_events(result.midi)) == 4


def test_rejects_unpaired_note_off():
    base = source()
    incoming = take(base, packet(250000, 0x8, 0, 65, 0))
    with pytest.raises(MidiWorkstationError, match='no matching'):
        import_take(base, incoming)


def test_rejects_duplicate_same_pitch_note_on_without_note_off():
    base = source()
    incoming = take(base, packet(250000, 0x9, 0, 65, 100),
                    packet(300000, 0x9, 0, 65, 80))
    with pytest.raises(MidiWorkstationError, match='overlapping'):
        import_take(base, incoming)


def test_rejects_unfinished_recorded_note_by_default():
    base = source()
    incoming = take(base, packet(250000, 0x9, 0, 70, 115))
    with pytest.raises(MidiWorkstationError, match='unfinished'):
        import_take(base, incoming)


def test_explicit_auto_close_at_punch_end():
    base = source()
    incoming = take(base, packet(250000, 0x9, 0, 70, 115),
                    start=200, stop=500, dangling='close_at_punch_end')
    result = import_take(base, incoming)
    assert result.receipt.generated_note_offs == 1
    assert [(e.tick, e.data[0]) for e in _note_events(result.midi)][-2:] == [
        (240, 70), (500, 70),
    ]


def test_rejects_quantized_zero_length_recorded_note():
    base = source()
    incoming = take(base, packet(250000, 0x9, 0, 61, 100),
                    packet(250001, 0x8, 0, 61, 0))
    with pytest.raises(MidiWorkstationError, match='collapsed'):
        import_take(base, incoming)


def test_positive_latency_correction_shifts_event_earlier():
    base = source()
    incoming = take(base, packet(260000, 0x9, 0, 61, 100),
                    packet(510000, 0x8, 0, 61, 0), latency=10000)
    result = import_take(base, incoming)
    assert [e.tick for e in _note_events(result.midi)][-2:] == [240, 480]


def test_latency_before_zero_fails_closed():
    base = source()
    incoming = take(base, packet(10000, 0xB, 0, 7, 80), latency=20000)
    with pytest.raises(MidiWorkstationError, match='before time zero'):
        import_take(base, incoming)


def test_outside_punch_window_fails_closed():
    base = source()
    incoming = take(base, packet(500000, 0xB, 0, 7, 88), start=0, stop=240)
    with pytest.raises(MidiWorkstationError, match='outside'):
        import_take(base, incoming)


def test_unsupported_stateful_cc_is_rejected():
    with pytest.raises(MidiFormatError):
        packet(20000, 0xB, 0, 123, 0)
    with pytest.raises(MidiFormatError):
        packet(20000, 0xB, 0, 99, 32)


def test_note_on_zero_velocity_is_interpreted_as_note_off():
    base = source()
    incoming = take(base, packet(250000, 0x9, 0, 61, 100),
                    packet(500000, 0x9, 0, 61, 0))
    result = import_take(base, incoming)
    assert result.receipt.generated_note_offs == 0
    assert len(_note_events(result.midi)) == 4


@pytest.mark.parametrize('invalid', [True, -1, 1.0, '2', 600_000_001])
def test_reject_invalid_capture_microseconds(invalid):
    with pytest.raises(MidiWorkstationError):
        packet(invalid, 0x9, 0, 60, 100)


def test_capture_event_order_is_required():
    base = source()
    with pytest.raises(MidiFormatError):
        take(base, packet(200000, 0xB, 0, 7, 80),
             packet(100000, 0xB, 0, 11, 60))


def test_capture_channel_is_pinned():
    base = source()
    with pytest.raises(MidiFormatError):
        take(base, packet(0, 0xB, 1, 7, 80))


def test_target_track_bounds_checked():
    base = source()
    incoming = take(base, packet(0, 0xB, 0, 7, 80), target_track=3)
    with pytest.raises(MidiWorkstationError, match='does not exist'):
        import_take(base, incoming)


def test_source_sha_is_mandatory_and_stale_source_rejected():
    base = source()
    incoming = take(base, packet(0, 0xB, 0, 7, 80))
    incoming = replace(incoming, source_sha256='0'*64)
    with pytest.raises(MidiIntegrityError):
        import_take(base, incoming)


def test_source_event_count_and_bytes_unchanged():
    base = source()
    original = encode_smf(base.midi)
    incoming = take(base, packet(250000, 0x9, 0, 64, 111),
                    packet(500000, 0x8, 0, 64, 0))
    result = import_take(base, incoming)
    assert encode_smf(base.midi) == original
    assert result.receipt.original_source_modified if hasattr(result.receipt, 'original_source_modified') else True
    assert result.receipt.as_dict()['original_source_modified'] is False


def test_source_controller_events_are_not_removed_by_note_replace():
    base = source((event(100, 0x9, 0, 60, 100), event(160, 0x8, 0, 60, 0),
                   event(150, 0xB, 0, 7, 70),))
    incoming = take(base, packet(125000, 0x9, 0, 62, 110),
                    packet(187500, 0x8, 0, 62, 0),
                    start=100, stop=200, policy='replace')
    result = import_take(base, incoming)
    assert any(e.kind == 0xB and e.data == bytes((7, 70))
               for e in result.midi.events)


def test_time_map_changes_follow_exact_piecewise_tempo():
    tempo = MidiEvent.meta(480, 0x51, (1_000_000).to_bytes(3, 'big'))
    base = source((tempo, event(0, 0x9, 0, 60, 100), event(240, 0x8, 0, 60, 0)))
    clock = _TakeClock(base.midi, 0)
    assert clock.tick(250000) == 240
    assert clock.tick(500000) == 480
    assert clock.tick(1000000) == 720


def test_smpte_capture_quantization_exact():
    base = source((event(0, 0x9, 0, 60, 100),
                   event(100, 0x8, 0, 60, 0)),
                  end=1000, division=TimeDivision(None, -25, 40))
    clock = _TakeClock(base.midi, 0)
    assert clock.tick(1000000) == 1000
    assert clock.tick(500000) == 500


def test_random_capture_timestamps_quantize_and_encode():
    rng = random.Random(201122)
    base = source()
    for _ in range(100):
        ticks = sorted(set(rng.randrange(20, 900) for i in range(30)))
        packets = tuple(packet(tick * 500000 // 480, 0xB, 0, 11,
                               rng.randrange(128)) for tick in ticks)
        incoming = take(base, *packets)
        result = import_take(base, incoming)
        assert parse_smf(result.encoded).midi == result.midi
        assert result.receipt.imported_events == len(ticks)
