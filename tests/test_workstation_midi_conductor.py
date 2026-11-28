"""Conductor metadata editing, source identity and exact clock comparison."""
from dataclasses import replace
import json
import random
import pytest
from sonumio.midi_workstation.contracts import (
    MidiWorkstationError,MidiFormatError,MidiIntegrityError,MidiLimitError,
)
from sonumio.midi_workstation.midi_conductor import (
    ConductorOperation,ConductorEditPlan,edit_conductor,
    encode_conductor_plan,decode_conductor_plan,conductor_inspection,
)
from sonumio.midi_workstation.model import (
    MidiEvent,MidiTrack,MidiFile,TimeDivision,
)
from sonumio.midi_workstation.smf import encode_smf,parse_smf


def event(tick,kind,channel,*data):
    return MidiEvent.channel(tick,kind,channel,*data)


def tempo(tick=0,value=500000):
    return MidiEvent.meta(tick,0x51,value.to_bytes(3,'big'))


def meter(tick=0,n=4,d=4):
    return MidiEvent.meta(tick,0x58,bytes((n,d.bit_length()-1,24,8)))


def source(*tracks,end=960,fmt=1):
    if not tracks:
        tracks=((tempo(),meter(),event(120,0x9,0,60,100),
                 event(360,0x8,0,60,4),event(400,0xB,0,7,90)),)
    midi=MidiFile(fmt,TimeDivision(480),tuple(
        MidiTrack.from_events(tuple(seq),end=end) for seq in tracks))
    return parse_smf(encode_smf(midi))


def set_tempo(tick,value):
    return ConductorOperation(tick,'tempo','set',tempo_us_per_quarter=value)


def remove_tempo(tick):
    return ConductorOperation(tick,'tempo','remove')


def set_meter(tick,n,d):
    return ConductorOperation(tick,'meter','set',meter_numerator=n,
                              meter_denominator=d,clocks_per_metronome=24,
                              thirtyseconds_per_quarter=8)


def set_key(tick,fifths,minor):
    return ConductorOperation(tick,'key','set',key_fifths=fifths,key_minor=minor)


def edit(snap,*ops,track=0,**kw):
    return edit_conductor(snap,ConductorEditPlan(snap.sha256,track,tuple(ops),**kw))


def test_set_tempo_preserves_notes_and_reports_real_duration_change():
    s=source()
    result=edit(s,set_tempo(0,250000))
    assert result.receipt.tempo_clock_changed
    assert result.receipt.original_end_microseconds_numerator==1000000
    assert result.receipt.new_end_microseconds_numerator==500000
    assert [e.tick for e in result.midi.events if e.is_note_on]==[120]
    assert [e.tick for e in result.midi.events if e.is_note_off]==[360]
    assert parse_smf(result.raw).midi==result.midi
    assert encode_smf(s.midi)!=result.raw


def test_midi_set_meter_and_key_at_multiple_ticks():
    s=source()
    result=edit(s,set_key(480,-3,True),set_meter(480,7,8))
    report=conductor_inspection(parse_smf(result.raw))
    assert [(x['family'],x['tick']) for x in report['events']]==[
        ('meter',0),('tempo',0),('key',480),('meter',480)]
    assert report['events'][2]['fifths']==-3
    assert report['events'][3]['numerator']==7
    assert report['events'][3]['denominator']==8
    assert result.receipt.original_end_microseconds_numerator==result.receipt.new_end_microseconds_numerator


def test_delete_existing_tempo_uses_explicit_default_clock():
    s=source()
    result=edit(s,remove_tempo(0))
    assert result.receipt.tempo_event_count==0
    assert not result.receipt.tempo_clock_changed


def test_delete_missing_conductor_event_fails_closed():
    s=source()
    with pytest.raises(MidiWorkstationError,match='does not exist'):
        edit(s,remove_tempo(600))
    # The deletion can intentionally be idempotent when explicitly requested.
    report=edit(s,remove_tempo(600),require_existing_on_remove=False)
    assert report.receipt.original_meta_removed==0


def test_source_digest_pin_is_mandatory():
    s=source()
    p=ConductorEditPlan('0'*64,0,(set_tempo(0,300000),))
    with pytest.raises(MidiIntegrityError,match='does not match'):
        edit_conductor(s,p)


def test_transaction_rejects_change_after_end():
    s=source(end=960)
    with pytest.raises(MidiLimitError,match='end marker'):
        edit(s,set_tempo(961,400000))


def test_transaction_preserves_raw_sysex_and_text():
    s=source((tempo(),MidiEvent.sysex(70,0xf0,b'\x7d\x10\x20'),
              MidiEvent.meta(90,0x01,b'inert'),
              event(120,0x9,0,60,100),event(200,0x8,0,60,20)))
    result=edit(s,set_tempo(0,550000))
    old=[e for e in s.midi.events if e.is_sysex or e.status==0xff and e.meta_type==1]
    new=[e for e in result.midi.events if e.is_sysex or e.status==0xff and e.meta_type==1]
    assert old==new
    assert result.receipt.unchanged_nonconductor_messages


def test_format_two_only_selected_sequence_changes():
    s=source((tempo(0,300000),event(0,0x9,0,60,100),event(80,0x8,0,60,0)),
             (tempo(0,700000),event(0,0x9,0,72,100),event(80,0x8,0,72,0)),fmt=2)
    result=edit(s,set_tempo(0,500000),track=1)
    assert result.midi.tracks[0]==s.midi.tracks[0]
    assert result.midi.tracks[1]!=s.midi.tracks[1]


def test_format_one_rejects_conductor_ownership_on_other_track():
    s=source((event(0,0x9,0,60,100),event(100,0x8,0,60,0)),
             (tempo(0,400000),))
    with pytest.raises(MidiWorkstationError,match='Another MIDI track'):
        edit(s,set_tempo(0,500000))


def test_conductor_plan_has_canonical_json_and_digest():
    s=source()
    p=ConductorEditPlan(s.sha256,0,(set_tempo(0,300000),set_key(300,5,False)))
    raw=encode_conductor_plan(p)
    assert decode_conductor_plan(raw)==p
    assert p.sha256==__import__('hashlib').sha256(raw).hexdigest()


def test_reject_unknown_plan_fields_and_protocol():
    s=source()
    p=ConductorEditPlan(s.sha256,0,(set_tempo(0,300000),))
    obj=p.as_dict()
    obj['exec']='import os'
    with pytest.raises(MidiFormatError):
        decode_conductor_plan(json.dumps(obj).encode(),require_canonical=False)
    obj=p.as_dict();obj['protocol']='unknown'
    with pytest.raises(MidiFormatError):
        decode_conductor_plan(json.dumps(obj).encode(),require_canonical=False)


def test_reject_noncanonical_and_duplicate_json_keys():
    p=ConductorEditPlan(source().sha256,0,(set_tempo(0,300000),))
    raw=encode_conductor_plan(p)
    with pytest.raises(MidiFormatError):
        decode_conductor_plan(raw.replace(b'"protocol":',b' "protocol":'))
    with pytest.raises(MidiFormatError):
        decode_conductor_plan(raw.replace(b'"protocol":',b'"protocol":0,"protocol":'))


def test_reject_duplicate_or_unsorted_operations():
    s=source()
    with pytest.raises(MidiFormatError):
        edit(s,set_tempo(0,500000),set_tempo(0,450000))
    with pytest.raises(MidiFormatError):
        edit(s,set_meter(400,3,4),set_tempo(0,400000))


@pytest.mark.parametrize('bad',[
    dict(tempo_us_per_quarter=0),dict(tempo_us_per_quarter=0x1000000),
    dict(tempo_us_per_quarter=True),dict(tempo_us_per_quarter=1.2),
])
def test_invalid_tempo_rejected(bad):
    with pytest.raises(MidiWorkstationError):
        set_tempo(0,bad['tempo_us_per_quarter'])


@pytest.mark.parametrize('bad',[
    (0,4),(4,3),(256,4),(3,256),(4,0),
])
def test_invalid_meter_rejected(bad):
    with pytest.raises(MidiWorkstationError):
        set_meter(0,*bad)


@pytest.mark.parametrize('bad',[-8,8,100,0.5,True])
def test_invalid_key_fifths_rejected(bad):
    with pytest.raises(MidiWorkstationError):
        set_key(0,bad,False)


def test_delete_operation_must_not_carry_values():
    with pytest.raises(MidiFormatError):
        ConductorOperation(0,'tempo','remove',tempo_us_per_quarter=500000)


def test_unrelated_key_and_meter_payload_on_tempo_refused():
    with pytest.raises(MidiFormatError):
        ConductorOperation(0,'tempo','set',tempo_us_per_quarter=500000,key_fifths=0)


def test_invalid_target_track_fails():
    s=source()
    with pytest.raises(MidiWorkstationError,match='does not exist'):
        edit(s,set_tempo(0,400000),track=1)


def test_conductor_inspection_includes_old_payload_without_edit():
    s=source()
    old=encode_smf(s.midi)
    report=conductor_inspection(s)
    assert report['events'][0]['family']=='meter'
    assert report['events'][1]['family']=='tempo'
    assert old==encode_smf(s.midi)


def test_randomized_tempo_edit_integrity_and_clock():
    rng=random.Random(33212)
    s=source()
    for _ in range(90):
        tempo_us=rng.randrange(200000,800000)
        result=edit(s,set_tempo(0,tempo_us))
        assert result.receipt.original_end_microseconds_numerator==1000000
        assert result.receipt.new_end_microseconds_numerator==tempo_us*2
        assert parse_smf(result.raw).midi==result.midi
        assert result.receipt.output_sha256==__import__('hashlib').sha256(result.raw).hexdigest()


def test_meter_change_does_not_move_tempo_or_pitch():
    s=source()
    result=edit(s,set_meter(0,3,8))
    assert [(e.tick,e.data) for e in s.midi.events if e.is_tempo]==[
        (e.tick,e.data) for e in result.midi.events if e.is_tempo]
    assert [(e.tick,e.data) for e in s.midi.events if e.is_note_on]==[
        (e.tick,e.data) for e in result.midi.events if e.is_note_on]
