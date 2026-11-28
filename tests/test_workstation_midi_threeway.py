"""Three-way MIDI revision merge, disjoint, conflict and source verification."""
import hashlib
from dataclasses import replace
import pytest
from sonumio.midi_workstation.midi_threeway import ThreeWayOptions,merge_midi_revisions
from sonumio.midi_workstation.midi_semantic_diff import SemanticDiffOptions
from sonumio.midi_workstation.model import MidiEvent,MidiFile,MidiTrack,TimeDivision
from sonumio.midi_workstation.smf import encode_smf,parse_smf
from sonumio.midi_workstation.contracts import MidiIntegrityError,MidiWorkstationError,MidiLimitError


def e(t,k,c,*values):return MidiEvent.channel(t,k,c,*values)


def midi(first=100,second=100,*,extra=(),program=0):
    base=MidiFile(0,TimeDivision(480),(
      MidiTrack.from_events((e(0,0xc,0,program),
        e(100,0x9,0,60,first),e(200,0x8,0,60,0),
        e(400,0x9,0,64,second),e(500,0x8,0,64,0),*extra),end=960),))
    return parse_smf(encode_smf(base))


def execute(base,left,right,settings=ThreeWayOptions()):
    merged=merge_midi_revisions(base,left,right,settings)
    assert hashlib.sha256(merged.encoded).hexdigest()==merged.report.output_sha256
    assert parse_smf(merged.encoded).midi==merged.midi
    return merged


def ons(snap):return [(x.tick,x.data[0],x.data[1]) for x in snap.midi.events if x.is_note_on]


def test_disjoint_velocity_edits_on_two_source_notes_merge():
    base=midi();left=midi(first=75);right=midi(second=65)
    result=execute(base,left,right)
    assert [(x.tick,x.data[0],x.data[1]) for x in result.midi.events if x.is_note_on]==[
       (100,60,75),(400,64,65)]
    assert result.report.applied_total_operations==2
    assert result.report.affected_tracks==(0,)


def test_conflicting_edit_of_same_event_is_rejected():
    with pytest.raises(MidiWorkstationError,match='same original MIDI event'):
        execute(midi(),midi(first=60),midi(first=90))


def test_identical_edit_can_be_deduplicated():
    result=execute(midi(),midi(first=80),midi(first=80))
    assert result.report.shared_identical_operations==1
    assert result.report.applied_total_operations==1
    assert [(x.tick,x.data[1]) for x in result.midi.events if x.is_note_on]==[
        (100,80),(400,100)]


def test_identical_change_needs_optin_deduplication_when_disabled():
    settings=ThreeWayOptions(deduplicate_identical_edits=False)
    with pytest.raises(MidiWorkstationError,match='same original MIDI event'):
        execute(midi(),midi(first=80),midi(first=80),settings)


def test_left_unmodified_source_allows_right_exact_revision():
    base=midi();left=midi();right=midi(first=80)
    merged=execute(base,left,right)
    assert merged.encoded==encode_smf(right.midi)
    assert merged.report.left_unchanged is True


def test_right_unmodified_source_allows_left_exact_revision():
    base=midi();left=midi(first=80);right=midi()
    merged=execute(base,left,right)
    assert merged.encoded==encode_smf(left.midi)
    assert merged.report.right_unchanged is True


def test_both_unmodified_is_not_a_change_request():
    with pytest.raises(MidiWorkstationError,match='identical to the original'):
        execute(midi(),midi(),midi())


def test_source_files_are_not_mutated():
    base=midi();left=midi(first=70);right=midi(second=90)
    original=tuple(encode_smf(m.midi) for m in (base,left,right))
    execute(base,left,right)
    assert tuple(encode_smf(m.midi) for m in (base,left,right))==original


def test_conductor_edit_needs_explicit_permission():
    base=midi();left=midi(first=80)
    right=midi(extra=(MidiEvent.meta(600,0x51,(480000).to_bytes(3,'big')),))
    with pytest.raises(MidiWorkstationError,match='Conductor'):
        execute(base,left,right)
    allowed=ThreeWayOptions(diff=SemanticDiffOptions(allow_conductor_edits=True))
    merged=execute(base,left,right,allowed)
    assert merged.report.applied_total_operations==2


def test_program_edit_requires_explicit_policy():
    base=midi();left=midi(first=70);right=midi(program=10)
    with pytest.raises(MidiWorkstationError,match='Stateful'):
        execute(base,left,right)
    flags=ThreeWayOptions(diff=SemanticDiffOptions(allow_stateful_controller_edits=True))
    assert execute(base,left,right,flags).report.applied_total_operations==2


def test_maximum_combined_operations_enforced():
    settings=ThreeWayOptions(maximum_combined_operations=1)
    with pytest.raises(MidiLimitError,match='budget'):
        execute(midi(),midi(first=75),midi(second=75),settings)


def test_unrelated_midi_division_rejected():
    base=midi();left=midi(first=75)
    other=midi(second=75)
    wrong=parse_smf(encode_smf(MidiFile(0,TimeDivision(960),other.midi.tracks)))
    with pytest.raises(MidiWorkstationError,match='division'):
        execute(base,left,wrong)


def test_mismatched_track_count_rejected():
    base=midi();left=midi(first=75)
    other=midi(second=75)
    modified=parse_smf(encode_smf(MidiFile(1,other.midi.division,(
       other.midi.tracks[0],MidiTrack.from_events((),end=960)))))
    with pytest.raises(MidiWorkstationError,match='formats'):
        execute(base,left,modified)


def test_invalid_deduplication_flag_rejected():
    with pytest.raises(MidiWorkstationError):ThreeWayOptions(deduplicate_identical_edits=1)


def test_invalid_max_operations_rejected():
    with pytest.raises(MidiWorkstationError):ThreeWayOptions(maximum_combined_operations=0)


def test_two_insertions_at_same_anchor_conflict_safely():
    base=midi();left=midi(extra=(e(700,0xb,0,1,20),));right=midi(extra=(e(710,0xb,0,1,40),))
    with pytest.raises(MidiWorkstationError,match='same original anchor'):
        execute(base,left,right)


def test_disjoint_insertions_and_replacement_can_merge():
    base=midi();left=midi(first=85)
    right=midi(extra=(e(700,0xb,0,1,35),))
    result=execute(base,left,right)
    assert any(x.tick==700 and x.kind==0xb for x in result.midi.events)
    assert any(x.tick==100 and x.data[1]==85 for x in result.midi.events if x.is_note_on)


def test_duplicate_insertion_deduplicates_to_one_event():
    base=midi();left=midi(extra=(e(700,0xb,0,1,35),));right=midi(extra=(e(700,0xb,0,1,35),))
    result=execute(base,left,right)
    assert result.report.shared_identical_operations==1
    assert len([x for x in result.midi.events if x.kind==0xb])==1
