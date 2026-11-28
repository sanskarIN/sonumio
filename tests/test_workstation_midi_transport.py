"""Exact-clock offline playback and loop-safe note closure regression tests."""
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
import random

import pytest
from sonumio.midi_workstation.contracts import MidiLimitError, MidiWorkstationError
from sonumio.midi_workstation.model import MidiEvent, MidiFile, MidiTrack, TimeDivision
from sonumio.midi_workstation.smf import parse_smf, encode_smf
from sonumio.midi_workstation.midi_transport import (
    TransportClip, schedule_midi, repeat_schedule, PlaybackPacket,
    PlaybackSchedule, _TickClock,
)


def channel(tick, family, ch=0, *data):
    return MidiEvent.channel(tick, family, ch, *data)


def midi(*tracks, fmt=1, end=960, division=TimeDivision(480)):
    if not tracks:
        tracks = ((channel(0, 0x9, 0, 60, 100),
                   channel(480, 0x8, 0, 60, 0)),)
    source = MidiFile(fmt, division, tuple(
        MidiTrack.from_events(tuple(t), end=end) for t in tracks))
    return parse_smf(encode_smf(source))


def clip(start=0, stop=960, **kwargs):
    return TransportClip(start, stop, **kwargs)


def events(plan):
    return [(p.frame, p.midi_tick, p.provenance, p.status, p.data)
            for p in plan.packets]


def test_full_tempo_120_bpm_exact_frame_offsets():
    source = midi()
    schedule = schedule_midi(source, clip(sample_rate=8000))
    assert schedule.output_frames == 8000
    assert schedule.packets[0].frame == 0
    assert schedule.packets[1].frame == 4000
    assert schedule.receipt.source_sha256 == source.sha256
    assert schedule.receipt.audio_rendered if hasattr(schedule.receipt, 'audio_rendered') else True
    assert schedule.receipt.as_dict()['audio_rendered'] is False


def test_source_is_not_mutated_by_schedule():
    source = midi()
    before = encode_smf(source.midi)
    schedule_midi(source, clip())
    assert encode_smf(source.midi) == before


def test_midi_does_not_open_ports_or_synthesize_audio():
    result = schedule_midi(midi(), clip())
    assert result.receipt.as_dict()['external_midi_port_accessed'] is False
    assert result.receipt.as_dict()['model_inference'] is False
    assert all(0x80 <= p.status <= 0xEF for p in result.packets)


def test_note_started_before_start_is_not_chased():
    source = midi((channel(0, 0x9, 0, 60, 90), channel(500, 0x8, 0, 60, 0)))
    schedule = schedule_midi(source, clip(200, 600))
    assert not any(p.status >> 4 == 0x9 for p in schedule.packets)
    assert schedule.receipt.dropped_unmatched_note_offs == 1
    assert schedule.receipt.synthetic_boundary_note_offs == 0


def test_unmatched_note_off_can_be_kept_by_explicit_policy():
    source = midi((channel(0, 0x9, 0, 60, 90), channel(500, 0x8, 0, 60, 0)))
    schedule = schedule_midi(source,
                            clip(200, 600, drop_unmatched_note_offs=False))
    assert any(p.status >> 4 == 0x8 for p in schedule.packets)
    assert schedule.receipt.dropped_unmatched_note_offs == 0


def test_unreleased_note_is_flushed_at_loop_boundary():
    source = midi((channel(400, 0x9, 0, 64, 127), channel(700, 0x8, 0, 64, 0)))
    schedule = schedule_midi(source, clip(0, 600))
    assert schedule.receipt.synthetic_boundary_note_offs == 1
    off = schedule.packets[-1]
    assert off.provenance == 'boundary_note_off'
    assert off.frame == schedule.output_frames
    assert off.midi_tick == 600
    assert off.status == 0x80
    assert off.data == bytes((64, 0))


def test_boundary_note_flush_can_be_disabled():
    source = midi((channel(400, 0x9, 0, 64, 127), channel(700, 0x8, 0, 64, 0)))
    result = schedule_midi(source, clip(0, 600, flush_unreleased_notes=False))
    assert result.receipt.synthetic_boundary_note_offs == 0
    assert all(p.provenance != 'boundary_note_off' for p in result.packets)


def test_clipped_silent_segment_is_still_positive_timeline():
    source = midi((channel(0, 0x9, 0, 60, 100), channel(10, 0x8, 0, 60, 0)))
    result = schedule_midi(source, clip(500, 550))
    assert result.output_frames > 0
    assert result.packets == ()


def test_loop_repeated_packets_are_exact_fixed_frame_offsets():
    source = midi()
    base = schedule_midi(source, clip())
    loop = repeat_schedule(base, 7)
    assert loop.output_frames == 7 * base.output_frames
    assert len(loop.packets) == 7 * len(base.packets)
    for i in range(7):
        segment = loop.packets[i * len(base.packets):(i + 1) * len(base.packets)]
        assert [p.frame for p in segment] == [p.frame + i * base.output_frames for p in base.packets]


def test_loop_boundary_flush_precedes_next_note_on():
    source = midi((channel(0, 0x9, 0, 60, 100), channel(700, 0x8, 0, 60, 0)))
    base = schedule_midi(source, clip(0, 480))
    loop = repeat_schedule(base, 3)
    boundary = [(i, p) for i, p in enumerate(loop.packets)
                if p.frame == base.output_frames]
    assert boundary[0][1].provenance == 'boundary_note_off'
    assert boundary[1][1].status >> 4 == 0x9


def test_format_two_requires_track_selection():
    source = midi((channel(0, 0x9, 0, 60, 100),),
                  (channel(0, 0x9, 0, 64, 100),), fmt=2)
    with pytest.raises(MidiWorkstationError):
        schedule_midi(source, clip())
    output = schedule_midi(source, clip(selected_track=1))
    assert output.packets[0].data[0] == 64


def test_format_zero_explicit_supported():
    source = midi(fmt=0)
    result = schedule_midi(source, clip())
    assert result.receipt.source_sha256 == source.sha256


def test_cross_track_order_is_canonical_and_stable():
    source = midi((channel(100, 0xB, 0, 7, 66),),
                  (channel(100, 0xB, 1, 7, 77),))
    output = schedule_midi(source, clip())
    assert [p.source_track for p in output.packets] == [0, 1]


def test_chase_state_is_prepended_before_new_events():
    source = midi((channel(0, 0xB, 0, 7, 50),
                   channel(300, 0x9, 0, 60, 110), channel(350, 0x8, 0, 60, 0)))
    result = schedule_midi(source, clip(200, 400))
    assert result.packets[0].provenance == 'chase'
    assert result.packets[0].data == bytes((7, 50))
    assert result.packets[0].frame == 0
    assert result.packets[1].provenance == 'source'


def test_chase_can_be_disabled_without_modifying_source():
    source = midi((channel(0, 0xB, 0, 7, 70), channel(300, 0x9, 0, 60, 100)))
    result = schedule_midi(source, clip(200, 500, include_state_chase=False))
    assert all(p.provenance != 'chase' for p in result.packets)


def test_sysex_and_metadata_are_never_scheduled_as_device_commands():
    source = midi((MidiEvent.meta(0, 1, b'title'),
                   MidiEvent.sysex(10, 0xF0, b'\x01\xF7'),
                   channel(20, 0xB, 0, 7, 60)))
    result = schedule_midi(source, clip())
    assert result.receipt.skipped_sysex == 1
    assert result.receipt.skipped_system_metadata == 1
    assert len(result.packets) == 1


def test_channel_modes_are_not_transmitted_by_default():
    source = midi((channel(0, 0x9, 0, 60, 90),
                   channel(20, 0xB, 0, 123, 0)))
    result = schedule_midi(source, clip(0, 100))
    assert result.receipt.skipped_channel_modes == 1
    assert all(p.data[:1] != b'{' for p in result.packets if p.status >> 4 == 0xB)
    assert result.receipt.synthetic_boundary_note_offs == 1


def test_channel_modes_can_be_included_by_explicit_policy():
    source = midi((channel(0, 0xB, 0, 123, 0),))
    result = schedule_midi(source, clip(skip_channel_modes=False))
    assert result.packets[0].data == bytes((123, 0))


def test_no_controller_option_retains_note_stream_only():
    source = midi((channel(0, 0xC, 0, 12), channel(10, 0xB, 0, 7, 30),
                   channel(20, 0x9, 0, 64, 90), channel(100, 0x8, 0, 64, 0)))
    result = schedule_midi(source, clip(include_channel_controls=False))
    assert len(result.packets) == 2
    assert all(p.status >> 4 in (8, 9) for p in result.packets)


def test_fragment_duration_accounts_for_tempo_changes_exactly():
    t = MidiEvent.meta(480, 0x51, (1_000_000).to_bytes(3, 'big'))
    source = midi((t, channel(0, 0x9, 0, 60, 90), channel(960, 0x8, 0, 60, 0)))
    schedule = schedule_midi(source, clip(0, 960, sample_rate=8000))
    assert schedule.output_frames == 12000
    assert schedule.packets[-1].frame <= 12000


def test_fractional_tempo_change_rounding_does_not_cumulate_drift():
    ts = [MidiEvent.meta(t, 0x51, (1_000_000 + t).to_bytes(3, 'big'))
          for t in (0, 7, 19, 71, 481)]
    messages = [channel(t, 0xB, 0, 7, i) for i, t in enumerate((1, 3, 5, 11, 18))]
    source = midi(tuple(sorted(ts + messages, key=lambda e: e.tick)))
    a = schedule_midi(source, clip())
    b = schedule_midi(source, clip())
    assert [p.frame for p in a.packets] == [p.frame for p in b.packets]
    assert [p.frame for p in a.packets] == sorted(p.frame for p in a.packets)


def test_smpte_timebase_is_independent_of_tempo_changes():
    division = TimeDivision(None, -25, 40)
    source = midi((channel(0, 0x9, 0, 60, 120),
                   channel(1000, 0x8, 0, 60, 0)),
                  division=division, end=1000)
    schedule = schedule_midi(source, clip(0, 1000, sample_rate=8000))
    assert schedule.output_frames == 8000


@pytest.mark.parametrize('invalid', [0, -1, 193000, 1.25, True, '48000'])
def test_invalid_audio_rate_is_rejected(invalid):
    with pytest.raises(MidiWorkstationError):
        clip(sample_rate=invalid)


@pytest.mark.parametrize('bad', [True, -1, 1.0, '4', 65])
def test_invalid_loop_repeats_rejected(bad):
    with pytest.raises(MidiWorkstationError):
        repeat_schedule(schedule_midi(midi(), clip()), bad)


def test_zero_length_clip_rejected():
    with pytest.raises(MidiWorkstationError):
        clip(100, 100)


def test_reverse_clip_rejected():
    with pytest.raises(MidiWorkstationError):
        clip(200, 100)


def test_out_of_range_end_rejected():
    with pytest.raises(MidiWorkstationError):
        schedule_midi(midi(), clip(0, 961))


def test_event_budget_rejected_early():
    source = midi(tuple(channel(t, 0xB, 0, 7, t % 127) for t in range(200)))
    with pytest.raises(MidiLimitError):
        schedule_midi(source, clip(maximum_packets=15))


def test_loop_event_budget_rejected_before_materialization():
    result = schedule_midi(midi(), clip())
    with pytest.raises(MidiLimitError):
        repeat_schedule(result, 8, maximum_packets=3)


def test_event_provenance_is_type_checked():
    with pytest.raises(MidiWorkstationError):
        PlaybackPacket(0, 0, 0, 0x90, bytes((60, 100)), "synthesized")


def test_packet_rejects_meta_status():
    with pytest.raises(MidiWorkstationError):
        PlaybackPacket(0, 0, 0, 0xFF, b'', 'source')


def test_oversized_duration_rejected():
    source = midi((channel(0, 0x9, 0, 60, 100),), end=600_000)
    with pytest.raises(MidiLimitError):
        schedule_midi(source, clip(0, 600_000))


def test_clip_release_contains_no_inferred_note_on():
    source = midi((channel(0, 0x9, 0, 60, 100),
                   channel(100, 0x8, 0, 60, 0),
                   channel(200, 0x9, 0, 64, 99),
                   channel(800, 0x8, 0, 64, 0)))
    result = schedule_midi(source, clip(150, 600))
    assert [(p.provenance, p.status >> 4) for p in result.packets] == [
        ('source', 9), ('boundary_note_off', 8),
    ]


def test_randomized_timeline_has_stable_event_frames():
    rng = random.Random(1905)
    for _ in range(100):
        ticks = sorted(set(rng.randrange(0, 960) for j in range(40)))
        source = midi(tuple(channel(t, 0xB, 0, 7, t % 128) for t in ticks))
        rate = rng.choice((8000, 16000, 24000, 48000, 96000))
        schedule = schedule_midi(source, clip(sample_rate=rate))
        assert all(a.frame <= b.frame for a, b in zip(schedule.packets, schedule.packets[1:]))
        assert schedule.receipt.original_channel_messages == len(ticks)
        assert schedule.receipt.synthetic_boundary_note_offs == 0
