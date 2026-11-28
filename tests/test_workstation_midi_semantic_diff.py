"""Source/target MIDI semantic diff to exact replayable event patch."""
from dataclasses import replace
from hashlib import sha256
import json
import random
import pytest

from sonumio.midi_workstation.midi_semantic_diff import (
    SemanticDiffOptions,semantic_diff,
)
from sonumio.midi_workstation.midi_event_patch import apply_event_patch,encode_event_patch,decode_event_patch
from sonumio.midi_workstation.model import MidiFile,MidiTrack,MidiEvent,TimeDivision
from sonumio.midi_workstation.smf import encode_smf,parse_smf
from sonumio.midi_workstation.contracts import (
    MidiIntegrityError,MidiLimitError,MidiWorkstationError,
)


def e(tick,kind,channel,*values):return MidiEvent.channel(tick,kind,channel,*values)


def snapshot(notes=((100,200,60),(400,500,64)),*,controls=(),program=0,fmt=0,end=960):
    events=[e(0,0xc,0,program),*controls]
    for start,stop,pitch in notes:
        events.extend((e(start,0x9,0,pitch,100),e(stop,0x8,0,pitch,0)))
    tracks=(MidiTrack.from_events(tuple(events),end=end),)
    if fmt==1:tracks+=(MidiTrack.from_events((e(0,0xb,2,7,100),),end=end),)
    return parse_smf(encode_smf(MidiFile(fmt,TimeDivision(480),tracks)))


def replay(a,b,options=SemanticDiffOptions()):
    generated=semantic_diff(a,b,options)
    final=apply_event_patch(a,generated.patch)
    assert final.midi==b.midi
    assert final.encoded==encode_smf(b.midi)
    assert final.receipt.output_sha256==generated.report.target_canonical_sha256
    return generated


def test_attack_velocity_revision_produces_semantic_patch():
    a=snapshot();b=snapshot()
    track=list(b.midi.tracks[0].events[:-1])
    track[1]=e(100,0x9,0,60,80)
    b=parse_smf(encode_smf(MidiFile(0,b.midi.division,(MidiTrack.from_events(tuple(track),end=960),))))
    result=replay(a,b)
    assert result.report.replaced_events==1
    assert result.report.changed_tracks==(0,)
    assert result.report.added_events==0
    assert result.report.removed_events==0
    assert not result.report.as_dict()['performance_grade_assigned']


def test_removed_note_pair_yields_two_remove_operations():
    a=snapshot()
    b=snapshot(notes=((400,500,64),))
    result=replay(a,b)
    assert result.report.removed_events==2
    assert result.report.resulting_notes==1


def test_added_note_pair_yields_two_insert_operations():
    a=snapshot(notes=((100,200,60),))
    b=snapshot(notes=((100,200,60),(400,500,64)))
    result=replay(a,b)
    assert result.report.added_events==2
    assert len(result.patch.operations)==2


def test_source_target_with_identical_typed_content_declines_noop_patch():
    a=snapshot()
    with pytest.raises(MidiWorkstationError,match='identical'):
        semantic_diff(a,a)


def test_change_channel_program_requires_explicit_authorization():
    a=snapshot(program=0);b=snapshot(program=48)
    with pytest.raises(MidiWorkstationError,match='Stateful'):
        semantic_diff(a,b)
    result=replay(a,b,SemanticDiffOptions(allow_stateful_controller_edits=True))
    assert result.report.replaced_events==1


def test_sysex_creation_requires_explicit_authorization():
    a=snapshot()
    b=snapshot(controls=(MidiEvent.sysex(50,0xf0,b'\x7d\xf7'),))
    with pytest.raises(MidiWorkstationError,match='SysEx'):
        semantic_diff(a,b)
    result=replay(a,b,SemanticDiffOptions(allow_sysex_edits=True))
    assert result.report.added_events==1


def test_tempo_meta_requires_conductor_edit_permission():
    a=snapshot()
    b=snapshot(controls=(MidiEvent.meta(0,0x51,(500000).to_bytes(3,'big')),))
    with pytest.raises(MidiWorkstationError,match='Conductor'):
        semantic_diff(a,b)
    result=replay(a,b,SemanticDiffOptions(allow_conductor_edits=True))
    assert result.report.added_events==1


def test_change_note_pitch_requires_both_note_on_and_off():
    a=snapshot()
    b=snapshot(notes=((100,200,67),(400,500,64)))
    result=replay(a,b)
    assert result.report.replaced_events>=2


def test_change_timing_onset_requires_positive_duration():
    a=snapshot()
    b=snapshot(notes=((130,200,60),(400,500,64)))
    result=replay(a,b)
    assert result.report.replaced_events>=1


def test_move_note_across_another_without_changing_pairing():
    a=snapshot()
    b=snapshot(notes=((100,200,60),(350,450,64)))
    result=replay(a,b)
    assert result.report.replaced_events>=1


def test_diff_requires_matching_ppqn():
    a=snapshot()
    b=source_bad_ppqn(a)
    with pytest.raises(MidiWorkstationError,match='matching MIDI format'):
        semantic_diff(a,b)


def source_bad_ppqn(a):
    m=MidiFile(a.midi.format,TimeDivision(960),a.midi.tracks)
    return parse_smf(encode_smf(m))


def test_diff_rejects_track_end_changes():
    a=snapshot(end=960);b=snapshot(end=1200)
    with pytest.raises(MidiWorkstationError,match='duration'):
        semantic_diff(a,b)


def test_diff_rejects_track_count_changes():
    a=snapshot(fmt=0);b=snapshot(fmt=1)
    with pytest.raises(MidiWorkstationError,match='format'):
        semantic_diff(a,b)


def test_operation_budget_rejected_when_difference_large():
    a=snapshot(notes=((100,200,60),(300,400,64)))
    b=snapshot(notes=((110,210,61),(310,410,65)))
    with pytest.raises(MidiLimitError,match='operation budget'):
        semantic_diff(a,b,SemanticDiffOptions(maximum_operations=1))


def test_invalid_numeric_budget_rejected_at_configuration():
    with pytest.raises(MidiWorkstationError):SemanticDiffOptions(maximum_operations=0)


def test_invalid_boolean_policy_rejected():
    with pytest.raises(MidiWorkstationError):SemanticDiffOptions(allow_sysex_edits=1)


def test_report_refs_pinned_canonical_target():
    a=snapshot();b=snapshot(notes=((100,200,60),(400,500,67)))
    result=replay(a,b)
    assert result.report.base_sha256==a.sha256
    assert result.report.target_sha256==b.sha256
    assert result.report.patch_sha256==result.patch.sha256


def test_generated_patch_roundtrips_canonical_schema():
    a=snapshot();b=snapshot(notes=((100,200,60),(400,500,67)))
    result=replay(a,b)
    encoded=encode_event_patch(result.patch)
    assert decode_event_patch(encoded)==result.patch


def test_source_midi_bytes_remain_identical():
    a=snapshot();b=snapshot(notes=((100,200,60),(400,500,67)))
    raw=encode_smf(a.midi)
    replay(a,b)
    assert encode_smf(a.midi)==raw


def test_format_one_editing_one_track_leaves_second_unchanged():
    a=snapshot(fmt=1)
    b=snapshot(fmt=1,notes=((100,200,61),(400,500,64)))
    result=replay(a,b)
    assert result.report.changed_tracks==(0,)


def test_typed_diff_handles_an_event_insertion_and_removal():
    a=snapshot(controls=(e(350,0xb,0,1,20),))
    b=snapshot(controls=(e(360,0xb,0,1,20),))
    result=replay(a,b)
    assert sum(op.action=='insert' for op in result.patch.operations)+sum(
         op.action=='replace' for op in result.patch.operations)>=1


def test_randomized_note_velocity_changes_are_exact():
    rng=random.Random(94)
    for i in range(100):
        first=rng.randrange(1,126)
        second=rng.randrange(1,126)
        a=snapshot()
        orig=a.midi.tracks[0]
        rows=list(orig.events[:-1])
        rows[1]=e(100,0x9,0,60,first)
        rows[3]=e(400,0x9,0,64,second)
        b=parse_smf(encode_smf(MidiFile(0,TimeDivision(480),(
            MidiTrack.from_events(tuple(rows),end=960),))))
        replay(a,b)


def test_randomized_nonstateful_cc_insertion():
    rng=random.Random(144)
    for i in range(80):
        value=rng.randrange(128)
        a=snapshot()
        b=snapshot(controls=(e(350,0xb,0,1,value),))
        replay(a,b)
