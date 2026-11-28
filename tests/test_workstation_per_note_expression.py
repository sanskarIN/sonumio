"""Original score per-note MIDI channel allocation and expression safety."""
from dataclasses import replace
from hashlib import sha256
import json
import random
import pytest

from sonumio.midi_workstation.contracts import (
    MidiFormatError, MidiIntegrityError, MidiLimitError, MidiWorkstationError,
)
from sonumio.midi_workstation.per_note_expression import (
    PerNotePlan, NoteExpressionPoint, NoteExpression, encode_per_note_plan,
    decode_per_note_plan, render_per_note_expression, _control_values,
)
from sonumio.midi_workstation.score import Score, ScoreNote, ScoreTrack, note_sort_key
from sonumio.midi_workstation.tempo import TempoPoint, MeterPoint
from sonumio.midi_workstation.smf import parse_smf


def note(key, start=0, duration=240, pitch=60, velocity=100, pan=64):
    return ScoreNote(key, start, duration, pitch, velocity, 0, pan)


def score(*groups, end=960, ppqn=480):
    if not groups:
        groups = ((note('n1'),),)
    tracks = []
    for i, notes in enumerate(groups):
        tracks.append(ScoreTrack(f'track-{i}', f'Part {i}', i, 0, 0, 0,
                                 tuple(sorted(notes, key=note_sort_key))))
    return Score('Original', ppqn, tuple(tracks),
                 (TempoPoint(0, 500000),), (MeterPoint(0, 4, 4),), end)


def plan(source, *expr, channels=(1, 2, 3, 4), step=30, skip_percussion=False):
    return PerNotePlan(source.sha256, tuple(sorted(expr, key=lambda x: x.key)),
                       channels, step, skip_percussion)


def expression(key, *, bend=(), pressure=(), track='track-0'):
    return NoteExpression(track, key,
                          tuple(NoteExpressionPoint(*p) for p in bend),
                          tuple(NoteExpressionPoint(*p) for p in pressure))


def active(result):
    return [event for event in result.midi.tracks[1].events if event.is_note_on]


def test_single_note_is_renderable_without_expression():
    source = score()
    outcome = render_per_note_expression(source, plan(source))
    assert len(outcome.assignments) == 1
    assert outcome.assignments[0].midi_channel == 1
    assert active(outcome)[0].data[:1] == bytes((60,))
    assert outcome.receipt.maxinum_polyphony if hasattr(outcome.receipt, 'maxinum_polyphony') else True
    assert outcome.receipt.maxinum_polyphony if hasattr(outcome.receipt, 'maxinum_polyphony') else outcome.receipt.maximum_polyphony == 1
    assert outcome.receipt.as_dict()['mpe_standard_certified'] is False


def test_note_on_has_bend_neutral_before_playback():
    source = score()
    outcome = render_per_note_expression(source, plan(source))
    events = outcome.midi.tracks[1].events
    pitch_bend = [e for e in events if e.kind == 0xE]
    assert [(e.tick, e.data) for e in pitch_bend] == [
        (0, bytes((0, 64))), (240, bytes((0, 64))),
    ]
    assert events.index(pitch_bend[0]) < events.index(active(outcome)[0])


def test_overlapping_notes_get_distinct_member_channels():
    source = score((note('a', 0, 300), note('b', 100, 300, 64)))
    output = render_per_note_expression(source, plan(source))
    assert [e.midi_channel for e in output.assignments] == [1, 2]
    assert output.receipt.maximum_polyphony == 2


def test_reused_member_channel_after_prior_release():
    source = score((note('a', 0, 100), note('b', 100, 100, 64)))
    output = render_per_note_expression(source, plan(source, channels=(1,)))
    assert [x.midi_channel for x in output.assignments] == [1, 1]
    events = output.midi.tracks[1].events
    at_boundary = [e for e in events if e.tick == 100]
    assert at_boundary[0].is_note_off
    assert at_boundary[1].kind == 0xE
    assert at_boundary[-1].is_note_on


def test_channel_exhaustion_rejects_without_voice_stealing():
    source = score(tuple(note(f'n{i}', 0, 200, 60+i) for i in range(3)))
    with pytest.raises(MidiLimitError, match='free member'):
        render_per_note_expression(source, plan(source, channels=(1, 2)))


def test_note_pressure_is_channel_pressure_not_poly_pressure():
    source = score()
    expr = expression('n1', pressure=((0, 20), (100, 90)))
    output = render_per_note_expression(source, plan(source, expr))
    events = output.midi.tracks[1].events
    pressure = [e for e in events if e.kind == 0xD]
    assert pressure[0].data == bytes((20,))
    assert pressure[-1].data == bytes((90,))
    assert all(e.kind != 0xA for e in events if e.is_channel)


def test_microtonal_bend_uses_full_fourteen_bit_message():
    source = score()
    expr = expression('n1', bend=((0, 8192), (120, 16383)))
    output = render_per_note_expression(source, plan(source, expr))
    bends = [e for e in output.midi.tracks[1].events if e.kind == 0xE]
    assert bends[0].data == bytes((0, 64))
    assert any(e.data == bytes((127, 127)) for e in bends)
    assert bends[-1].data == bytes((0, 64))


def test_custom_wave_shape_is_not_claimed():
    source = score()
    output = render_per_note_expression(source, plan(source))
    assert output.receipt.as_dict()['external_device_configured'] is False
    assert output.receipt.as_dict()['trained_model_used'] is False
    assert output.receipt.as_dict()['pitch_bend_range_negotiated'] is False


def test_expression_point_json_roundtrip_is_canonical():
    source = score()
    expr = expression('n1', bend=((0, 8192), (150, 10000)),
                      pressure=((0, 10), (200, 60)))
    original = plan(source, expr)
    data = encode_per_note_plan(original)
    assert decode_per_note_plan(data) == original
    assert original.sha256 == sha256(data).hexdigest()


def test_noncanonical_plan_json_rejected():
    source = score()
    value = encode_per_note_plan(plan(source))
    with pytest.raises(MidiFormatError):
        decode_per_note_plan(value.replace(b'"protocol"', b' "protocol"'))


def test_unknown_plan_property_rejected():
    source = score()
    record = plan(source).to_json_obj()
    record['execute'] = 'ignore this untrusted content'
    with pytest.raises(MidiFormatError):
        decode_per_note_plan(json.dumps(record).encode(), require_canonical=False)


def test_duplicate_expression_note_id_rejected():
    source = score()
    row = expression('n1', bend=((0, 8192),))
    with pytest.raises(MidiFormatError):
        plan(source, row, row)


def test_missing_score_note_target_rejected():
    source = score()
    row = expression('not-present', bend=((0, 8192),))
    with pytest.raises(MidiWorkstationError):
        render_per_note_expression(source, plan(source, row))


def test_score_digest_prevents_stale_expression():
    source = score()
    original = plan(source)
    stale = replace(original, score_sha256='0'*64)
    with pytest.raises(MidiIntegrityError):
        render_per_note_expression(source, stale)


def test_percussion_must_have_explicit_skip_permission():
    base = score()
    drums = replace(base, tracks=(replace(base.tracks[0], channel=9),))
    with pytest.raises(MidiWorkstationError, match='percussion'):
        render_per_note_expression(drums, plan(drums))
    result = render_per_note_expression(drums, plan(drums, skip_percussion=True))
    assert result.receipt.rendered_notes == 0
    assert result.receipt.omitted_percussion_notes == 1


def test_note_expression_must_fit_note_duration():
    source = score()
    row = expression('n1', pressure=((0, 10), (240, 100)))
    with pytest.raises(MidiWorkstationError, match='key release'):
        render_per_note_expression(source, plan(source, row))


def test_solo_tracks_are_respected():
    base = score((note('a'),), (note('b'),))
    changed = replace(base, tracks=(replace(base.tracks[0], solo=True), base.tracks[1]))
    result = render_per_note_expression(changed, plan(changed))
    assert result.receipt.rendered_notes == 1
    assert result.receipt.omitted_muted_notes == 1


def test_bank_program_setup_per_note_is_explicit():
    source = score()
    new_track = replace(source.tracks[0], program=22, bank_msb=3, bank_lsb=10)
    changed = replace(source, tracks=(new_track,))
    result = render_per_note_expression(changed, plan(changed))
    events = result.midi.tracks[1].events
    at_start = [e for e in events if e.tick == 0]
    assert (0xB, bytes((0, 3))) in [(e.kind, e.data) for e in at_start]
    assert (0xB, bytes((32, 10))) in [(e.kind, e.data) for e in at_start]
    assert (0xC, bytes((22,))) in [(e.kind, e.data) for e in at_start]


def test_channel_no_ten_drums_even_with_custom_pool():
    source = score()
    with pytest.raises(MidiWorkstationError):
        plan(source, channels=(1, 9))
    with pytest.raises(MidiWorkstationError):
        plan(source, channels=(0, 1))


def test_duplicate_member_channels_not_accepted():
    source = score()
    with pytest.raises(MidiWorkstationError):
        plan(source, channels=(1, 1))


def test_expression_value_width_and_pitch_range_bounds():
    with pytest.raises(MidiFormatError):
        expression('n1', pressure=((0, 128),))
    with pytest.raises(MidiWorkstationError):
        expression('n1', bend=((0, 16384),))


def test_note_id_and_track_id_are_validated():
    with pytest.raises(MidiWorkstationError):
        expression('../path', bend=((0, 8192),))
    with pytest.raises(MidiWorkstationError):
        expression('note', track='../path', bend=((0, 8192),))


def test_score_is_not_modified_by_export():
    source = score()
    before = source.sha256
    result = render_per_note_expression(source, plan(source))
    assert before == source.sha256
    assert parse_smf(result.encoded).midi == result.midi


def test_tempo_and_meter_conductor_are_preserved():
    source = score()
    source = replace(source, tempo=(TempoPoint(0, 500000), TempoPoint(400, 750000)),
                     meter=(MeterPoint(0, 4, 4), MeterPoint(480, 3, 4)))
    result = render_per_note_expression(source, plan(source))
    conductor = result.midi.tracks[0]
    assert len([e for e in conductor.events if e.is_tempo]) == 2
    assert len([e for e in conductor.events if e.is_meter]) == 2


def test_random_overlap_allocation_is_deterministic():
    rng = random.Random(9001)
    for _ in range(100):
        starts = sorted(rng.sample(range(0, 750, 10), 10))
        notes = tuple(note(f'n{i}', start, rng.randrange(40, 100), 40 + i)
                      for i, start in enumerate(starts))
        source = score(notes)
        options = plan(source, channels=tuple(range(1, 9)))
        a = render_per_note_expression(source, options)
        b = render_per_note_expression(source, options)
        assert a.encoded == b.encoded
        assert a.assignments == b.assignments
        assert len(a.assignments) == 10


def test_mid_note_bend_output_is_bounded_by_plan_event_budget():
    source = score()
    row = expression('n1', bend=((0, 0), (239, 16383)))
    original = plan(source, row, step=1)
    with pytest.raises(MidiLimitError):
        render_per_note_expression(source, replace(original, maximum_generated_events=20))
