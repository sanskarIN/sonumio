"""Atomic original-index MIDI semantic patching and concurrent merge audits."""
from dataclasses import replace
from hashlib import sha256
import json
import pytest

from sonumio.midi_workstation.midi_event_patch import (
    MidiEventPatch,EventPatchOperation,event_sha,event_record,parse_event_record,
    encode_event_patch,decode_event_patch,apply_event_patch,merge_event_patches,
)
from sonumio.midi_workstation.model import MidiEvent,MidiFile,MidiTrack,TimeDivision
from sonumio.midi_workstation.smf import encode_smf,parse_smf
from sonumio.midi_workstation.contracts import (
    MidiFormatError,MidiIntegrityError,MidiWorkstationError,MidiLimitError,
)


def evt(tick,kind,channel,*values):return MidiEvent.channel(tick,kind,channel,*values)


def midi(*,fmt=0,extra=(),end=960):
    events=[MidiEvent.meta(0,0x03,b'Original source'),
            evt(0,0xc,0,10),evt(100,0x9,0,60,100),evt(300,0x8,0,60,22),
            evt(400,0x9,0,64,100),evt(600,0x8,0,64,22),*extra]
    tracks=(MidiTrack.from_events(tuple(events),end=end),)
    if fmt==1:tracks+=(MidiTrack.from_events((evt(50,0xb,2,7,100),),end=end),)
    return parse_smf(encode_smf(MidiFile(fmt,TimeDivision(480),tracks)))


def mk(src,index,action,ev=None,track=0,ordinal=0):
    original=src.midi.tracks[track].events
    return EventPatchOperation(track,index,action,
             None if action=='insert' else event_sha(original[index]),ev,ordinal)


def patch(src,*ops,**flags):return MidiEventPatch(src.sha256,tuple(sorted(ops,key=lambda x:x.identity)),**flags)


def note_ons(mid):return [(e.tick,e.data[0],e.data[1]) for e in mid.events if e.is_note_on]


def test_replace_note_velocity_preserves_timing_and_pairing():
    src=midi();op=mk(src,2,'replace',evt(100,0x9,0,60,75))
    result=apply_event_patch(src,patch(src,op))
    assert note_ons(result.midi)==[(100,60,75),(400,64,100)]
    assert result.receipt.replaced==1
    assert result.receipt.output_notes==2
    assert result.receipt.source_notes==2
    assert result.receipt.output_sha256==sha256(result.encoded).hexdigest()


def test_insert_unrelated_controller_without_modifying_existing_notes():
    src=midi();op=mk(src,4,'insert',evt(350,0xb,0,1,74))
    out=apply_event_patch(src,patch(src,op))
    assert note_ons(out.midi)==note_ons(src.midi)
    assert out.receipt.inserted==1
    assert any(e.kind==0xb and e.data==bytes((1,74)) for e in out.midi.events)


def test_remove_note_pair_in_atomic_transaction():
    src=midi();op1=mk(src,2,'remove');op2=mk(src,3,'remove')
    out=apply_event_patch(src,patch(src,op1,op2))
    assert note_ons(out.midi)==[(400,64,100)]
    assert out.receipt.removed==2
    assert out.receipt.output_notes==1


def test_removing_only_one_note_end_rejected():
    src=midi();op=mk(src,3,'remove')
    with pytest.raises(MidiWorkstationError,match='Unterminated|unfinished|dangling'):
        apply_event_patch(src,patch(src,op))


def test_removing_only_note_start_rejected():
    src=midi();op=mk(src,2,'remove')
    with pytest.raises(MidiWorkstationError,match='matching|unmatched'):
        apply_event_patch(src,patch(src,op))


def test_atomic_insert_complete_note_pair_into_empty_gap():
    src=midi()
    a=mk(src,4,'insert',evt(325,0x9,0,71,80),ordinal=0)
    b=mk(src,4,'insert',evt(375,0x8,0,71,0),ordinal=1)
    out=apply_event_patch(src,patch(src,a,b))
    assert note_ons(out.midi)==[(100,60,100),(325,71,80),(400,64,100)]
    assert out.receipt.inserted==2 and out.receipt.output_notes==3


def test_insert_with_after_last_event_anchor():
    src=midi();n=len(src.midi.tracks[0].events)-1
    op=mk(src,n,'insert',evt(800,0xb,0,1,12))
    out=apply_event_patch(src,patch(src,op))
    assert any(e.tick==800 and e.kind==0xb for e in out.midi.events)


def test_end_marker_may_never_be_replaced():
    src=midi();index=len(src.midi.tracks[0].events)-1
    op=EventPatchOperation(0,index,'replace',event_sha(src.midi.tracks[0].events[index]),
                           evt(800,0xb,0,1,55))
    with pytest.raises(MidiWorkstationError,match='outside'):
        apply_event_patch(src,patch(src,op))


def test_source_event_sha_guard_rejects_stale_index():
    src=midi()
    op=EventPatchOperation(0,2,'replace','f'*64,evt(100,0x9,0,60,75))
    with pytest.raises(MidiIntegrityError,match='changed'):
        apply_event_patch(src,patch(src,op))


def test_source_sha_guard_rejects_stale_document():
    src=midi();op=mk(src,2,'replace',evt(100,0x9,0,60,75))
    with pytest.raises(MidiIntegrityError,match='stale'):
        apply_event_patch(src,replace(patch(src,op),source_sha256='f'*64))


def test_wrong_output_sha_guard_rejects_before_publish():
    src=midi();op=mk(src,2,'replace',evt(100,0x9,0,60,75))
    with pytest.raises(MidiIntegrityError,match='SHA256'):
        apply_event_patch(src,replace(patch(src,op),expected_output_sha256='f'*64))


def test_correct_output_sha_replays_bit_exact():
    src=midi();op=mk(src,2,'replace',evt(100,0x9,0,60,75));p=patch(src,op)
    first=apply_event_patch(src,p)
    second=apply_event_patch(src,replace(p,
          expected_output_sha256=first.receipt.output_sha256))
    assert second.encoded==first.encoded


def test_patch_operations_are_sorted_by_original_index():
    src=midi();a=mk(src,2,'remove');b=mk(src,3,'remove')
    with pytest.raises(MidiFormatError,match='canonical'):
        MidiEventPatch(src.sha256,(b,a))


def test_duplicate_touched_index_rejected():
    src=midi();op=mk(src,2,'remove')
    with pytest.raises(MidiFormatError,match='unique'):
        MidiEventPatch(src.sha256,(op,op))


def test_malformed_patch_json_rejected():
    src=midi();op=mk(src,2,'replace',evt(100,0x9,0,60,75))
    raw=encode_event_patch(patch(src,op))
    with pytest.raises(MidiFormatError):
        decode_event_patch(raw.replace(b'"protocol":',b' "protocol":'))
    with pytest.raises(MidiFormatError):
        decode_event_patch(raw.replace(b'"protocol":',b'"protocol":"x","protocol":'))


def test_event_record_exact_roundtrip_and_sha():
    original=evt(200,0xe,3,55,63)
    assert parse_event_record(event_record(original))==original
    assert len(event_sha(original))==64
    assert event_sha(original)!=event_sha(evt(201,0xe,3,55,63))


def test_event_record_unknown_keys_rejected():
    obj=event_record(evt(100,0x9,0,65,100));obj['script']='no'
    with pytest.raises(MidiFormatError):parse_event_record(obj)


def test_event_record_uppercase_hex_rejected():
    obj=event_record(evt(100,0x9,0,60,127));obj['payload_hex']='3C7F'
    with pytest.raises(MidiFormatError):parse_event_record(obj)


def test_eot_injected_rejected_immediately():
    src=midi()
    with pytest.raises(MidiFormatError):mk(src,3,'insert',MidiEvent.meta(900,0x2f,b''))


def test_stateful_program_changes_rejected_by_default():
    src=midi();op=mk(src,1,'replace',evt(0,0xc,0,20))
    with pytest.raises(MidiWorkstationError,match='Stateful'):
        apply_event_patch(src,patch(src,op))


def test_stateful_program_change_can_be_explicitly_allowed():
    src=midi();op=mk(src,1,'replace',evt(0,0xc,0,20))
    result=apply_event_patch(src,patch(src,op,allow_stateful_controller_edits=True))
    assert result.midi.tracks[0].events[1].data==b'\x14'


def test_bank_selection_rejected_by_default():
    src=midi();op=mk(src,2,'insert',evt(30,0xb,0,0,2))
    with pytest.raises(MidiWorkstationError,match='Stateful'):
        apply_event_patch(src,patch(src,op))


def test_sustain_controller_rejected_by_default():
    src=midi();op=mk(src,2,'insert',evt(30,0xb,0,64,127))
    with pytest.raises(MidiWorkstationError,match='Stateful'):
        apply_event_patch(src,patch(src,op))


def test_conductor_tempo_edit_rejected_without_permission():
    src=midi();op=mk(src,2,'insert',MidiEvent.meta(0,0x51,(500000).to_bytes(3,'big')))
    with pytest.raises(MidiWorkstationError,match='Conductor'):
        apply_event_patch(src,patch(src,op))


def test_conductor_tempo_edit_opted_in():
    src=midi();op=mk(src,2,'insert',MidiEvent.meta(0,0x51,(500000).to_bytes(3,'big')))
    out=apply_event_patch(src,patch(src,op,allow_conductor_edits=True))
    assert len(out.midi.tempo_events)==1


def test_sysex_insert_requires_explicit_permission():
    src=midi();op=mk(src,2,'insert',MidiEvent.sysex(20,0xf0,b'\x7d\xf7'))
    with pytest.raises(MidiWorkstationError,match='SysEx'):
        apply_event_patch(src,patch(src,op))


def test_sysex_preserved_with_explicit_optin():
    src=midi();op=mk(src,2,'insert',MidiEvent.sysex(20,0xf0,b'\x7d\xf7'))
    out=apply_event_patch(src,patch(src,op,allow_sysex_edits=True))
    assert out.midi.events[2].is_sysex
    assert out.receipt.as_dict()['external_hardware_used'] is False


def test_multiple_tracks_preserve_untouched_ones():
    src=midi(fmt=1)
    op=mk(src,2,'replace',evt(100,0x9,0,60,75))
    out=apply_event_patch(src,patch(src,op))
    assert out.midi.tracks[1]==src.midi.tracks[1]
    assert out.receipt.unchanged_tracks==1


def test_source_midi_binary_never_modified():
    src=midi();before=encode_smf(src.midi)
    op=mk(src,2,'replace',evt(100,0x9,0,60,75))
    apply_event_patch(src,patch(src,op))
    assert encode_smf(src.midi)==before


def test_patch_json_exact_roundtrip():
    src=midi();op=mk(src,2,'replace',evt(100,0x9,0,60,75))
    p=patch(src,op)
    assert decode_event_patch(encode_event_patch(p))==p
    assert p.sha256==sha256(encode_event_patch(p)).hexdigest()


def test_patch_unknown_json_field_rejected():
    src=midi();op=mk(src,2,'replace',evt(100,0x9,0,60,75))
    raw=json.loads(encode_event_patch(patch(src,op)))
    raw['untrusted_code']='eval(...)'
    with pytest.raises(MidiFormatError):decode_event_patch(json.dumps(raw).encode())


def test_patch_bad_index_rejected_no_event_removed():
    src=midi();op=EventPatchOperation(0,120,'remove','f'*64)
    with pytest.raises(MidiWorkstationError,match='outside'):
        apply_event_patch(src,patch(src,op))


def test_merge_independent_original_indices():
    src=midi()
    a=patch(src,mk(src,2,'replace',evt(100,0x9,0,60,88)))
    b=patch(src,mk(src,4,'replace',evt(400,0x9,0,64,93)))
    merged=merge_event_patches(a,b)
    out=apply_event_patch(src,merged)
    assert note_ons(out.midi)==[(100,60,88),(400,64,93)]


def test_merge_refuses_conflicting_same_original_index():
    src=midi()
    a=patch(src,mk(src,2,'replace',evt(100,0x9,0,60,88)))
    b=patch(src,mk(src,2,'replace',evt(100,0x9,0,60,93)))
    with pytest.raises(MidiWorkstationError,match='same original'):
        merge_event_patches(a,b)


def test_merge_refuses_duplicate_insert_order_at_same_anchor():
    src=midi()
    a=patch(src,mk(src,2,'insert',evt(50,0xb,0,1,20)))
    b=patch(src,mk(src,2,'insert',evt(75,0xb,0,1,40)))
    with pytest.raises(MidiWorkstationError,match='same original anchor'):
        merge_event_patches(a,b)


def test_merge_distinct_insert_order_at_same_anchor():
    src=midi()
    a=patch(src,mk(src,2,'insert',evt(50,0xb,0,1,20),ordinal=0))
    b=patch(src,mk(src,2,'insert',evt(75,0xb,0,1,40),ordinal=1))
    out=apply_event_patch(src,merge_event_patches(a,b))
    assert [e.data[1] for e in out.midi.events if e.kind==0xb]==[20,40]


def test_merge_different_source_revision_rejected():
    src=midi();another=midi(extra=(evt(800,0xb,0,1,20),))
    a=patch(src,mk(src,2,'replace',evt(100,0x9,0,60,88)))
    b=patch(another,mk(another,2,'replace',evt(100,0x9,0,60,93)))
    with pytest.raises(MidiIntegrityError,match='different revisions'):
        merge_event_patches(a,b)


def test_merge_safety_policy_must_agree():
    src=midi();op=mk(src,2,'replace',evt(100,0x9,0,60,88))
    a=patch(src,op)
    b=patch(src,mk(src,4,'replace',evt(400,0x9,0,64,93)),
            allow_sysex_edits=True)
    with pytest.raises(MidiWorkstationError,match='incompatible safety'):
        merge_event_patches(a,b)


def test_merge_declines_fixed_output_digest():
    src=midi();op=mk(src,2,'replace',evt(100,0x9,0,60,88))
    a=replace(patch(src,op),expected_output_sha256='f'*64)
    b=patch(src,mk(src,4,'replace',evt(400,0x9,0,64,93)))
    with pytest.raises(MidiWorkstationError,match='fixed output'):
        merge_event_patches(a,b)
