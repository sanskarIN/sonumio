"""PPQN and SMPTE retiming contracts, drift, metadata and note safety."""
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
import json
import random
import pytest

from sonumio.midi_workstation.model import MidiEvent,MidiFile,MidiTrack,TimeDivision
from sonumio.midi_workstation.smf import encode_smf,parse_smf
from sonumio.midi_workstation.tempo import TempoMap
from sonumio.midi_workstation.midi_retime import (
    RetimePlan,decode_retime_plan,encode_retime_plan,retime_midi,round_exact,
)
from sonumio.midi_workstation.contracts import (
    MidiWorkstationError,MidiFormatError,MidiLimitError,MidiIntegrityError,
)


def evt(tick,kind,channel,*data):return MidiEvent.channel(tick,kind,channel,*data)


def source(*,ppqn=480,end=1920,tempo_points=(),fmt=0,smpte=False,notes=((100,500,60),)):
    events=[]
    for start,stop,pitch in notes:
        events.extend([evt(start,0x9,0,pitch,99),evt(stop,0x8,0,pitch,5)])
    for tick,value in tempo_points:
        events.append(MidiEvent.meta(tick,0x51,value.to_bytes(3,'big')))
    div=TimeDivision(None,-25,80) if smpte else TimeDivision(ppqn)
    tracks=(MidiTrack.from_events(tuple(events),end=end),)
    if fmt==1:tracks+=(MidiTrack.from_events((),end=end),)
    if fmt==2:tracks+=(MidiTrack.from_events((),end=end),)
    return parse_smf(encode_smf(MidiFile(fmt,div,tracks)))


def plan(src,**kwargs):return RetimePlan(src.sha256,kwargs.pop('destination_ppqn',960),**kwargs)


def note_pair(mid):
    events=[e for e in mid.events if e.is_note_on or e.is_note_off]
    return [(e.tick,e.kind,e.data[0]) for e in events]


def test_beats_mode_doubles_note_positions_and_track_end():
    src=source()
    result=retime_midi(src,plan(src,destination_ppqn=960))
    assert note_pair(result.midi)==[(200,9,60),(1000,8,60)]
    assert result.midi.end==3840
    assert result.receipt.time_mode=='beats'
    assert result.receipt.source_note_count==1
    assert result.receipt.output_note_count==1
    assert result.midi.division.ppqn==960


def test_beats_mode_preserves_tempo_map_events_without_reinterpretation():
    src=source(tempo_points=((0,500000),(900,350000)))
    result=retime_midi(src,plan(src,destination_ppqn=960))
    assert [(e.tick,int.from_bytes(e.data,'big')) for e in result.midi.tempo_events]==[
        (0,500000),(1800,350000)]
    a=TempoMap.from_midi(src.midi)
    b=TempoMap.from_midi(result.midi)
    for tick in (0,100,500,900,1100,1920):
        assert a.tick_to_microseconds(tick)==b.tick_to_microseconds(tick*2)


def test_beats_mode_exact_division_rejects_subticks_when_requested():
    src=source(ppqn=480,notes=((101,501,60),))
    p=plan(src,destination_ppqn=240,rounding='exact')
    with pytest.raises(MidiIntegrityError,match='exact MIDI tick'):
        retime_midi(src,p)


def test_beats_mode_rounding_is_declared_and_bounded():
    src=source(ppqn=480,notes=((101,501,60),))
    result=retime_midi(src,plan(src,destination_ppqn=240,rounding='nearest'))
    assert result.receipt.rounded_event_ticks>=1
    assert result.receipt.maximum_rounding_error_numerator==1
    assert result.receipt.maximum_rounding_error_denominator==2
    assert note_pair(result.midi)==[(51,9,60),(251,8,60)]


def test_floor_and_ceil_differ_as_explicit_policies():
    src=source(ppqn=480,notes=((101,501,60),))
    f=retime_midi(src,plan(src,destination_ppqn=240,rounding='floor'))
    c=retime_midi(src,plan(src,destination_ppqn=240,rounding='ceil'))
    assert note_pair(f.midi)==[(50,9,60),(250,8,60)]
    assert note_pair(c.midi)==[(51,9,60),(251,8,60)]


def test_seconds_mode_flattens_variable_tempo_and_preserves_time():
    src=source(tempo_points=((0,500000),(900,250000)),notes=((400,1300,60),))
    p=plan(src,time_mode='seconds',constant_tempo_microseconds=500000,
           destination_ppqn=960)
    result=retime_midi(src,p)
    assert len(result.midi.tempo_events)==1
    assert result.midi.tempo_events[0].tick==0
    assert result.midi.tempo_events[0].data==(500000).to_bytes(3,'big')
    a=TempoMap.from_midi(src.midi)
    b=TempoMap.from_midi(result.midi)
    for old_tick,new_tick in ((400,800),(1300,2200),(1920,2820)):
        assert abs(a.tick_to_microseconds(old_tick)-b.tick_to_microseconds(new_tick))<=Fraction(500000,960)


def test_seconds_mode_exact_matches_constant_tempo_with_matching_rate():
    src=source(tempo_points=((0,500000),))
    p=plan(src,time_mode='seconds',constant_tempo_microseconds=500000,
           destination_ppqn=480,rounding='exact')
    result=retime_midi(src,p)
    assert note_pair(result.midi)==note_pair(src.midi)
    assert result.midi.end==src.midi.end


def test_seconds_mode_smpte_to_ppqn():
    src=source(smpte=True,end=1200,notes=((200,800,60),))
    p=plan(src,time_mode='seconds',constant_tempo_microseconds=500000,
           destination_ppqn=480)
    result=retime_midi(src,p)
    # 25 frames/s * 80 ticks/frame => 2000 ticks per second.
    assert note_pair(result.midi)==[(96,9,60),(384,8,60)]
    assert result.midi.end==576
    assert result.receipt.source_smpte


def test_smpte_cannot_preserve_musical_beats():
    src=source(smpte=True)
    with pytest.raises(MidiWorkstationError,match='SMPTE'):
        retime_midi(src,plan(src))


def test_format_two_requires_independent_sequence_workflow():
    src=source(fmt=2)
    with pytest.raises(MidiWorkstationError,match='Format-2'):
        retime_midi(src,plan(src))


def test_zero_duration_note_due_to_clock_compression_rejected():
    src=source(ppqn=480,notes=((100,101,60),))
    with pytest.raises(MidiIntegrityError,match='collapsed'):
        retime_midi(src,plan(src,destination_ppqn=1,rounding='floor'))


def test_negative_or_invalid_plan_rejected():
    src=source()
    with pytest.raises(MidiWorkstationError):plan(src,destination_ppqn=0)
    with pytest.raises(MidiWorkstationError):plan(src,time_mode='unsupported')
    with pytest.raises(MidiWorkstationError):plan(src,rounding='trunc')
    with pytest.raises(MidiWorkstationError):plan(src,constant_tempo_microseconds=0)
    with pytest.raises(MidiWorkstationError):plan(src,reject_timing_collapse=0)


def test_retime_plan_roundtrip_and_strict_canonical_json():
    src=source()
    p=plan(src)
    raw=encode_retime_plan(p)
    assert decode_retime_plan(raw)==p
    assert p.sha256==sha256(raw).hexdigest()
    with pytest.raises(MidiFormatError):decode_retime_plan(raw.replace(b'"time_mode":',b' "time_mode":'))


def test_retime_plan_duplicate_keys_fails():
    src=source();raw=encode_retime_plan(plan(src))
    with pytest.raises(MidiFormatError):decode_retime_plan(raw.replace(b'"time_mode":',b'"time_mode":"beats","time_mode":'))


def test_retime_plan_unknown_field_fails():
    src=source();body=json.loads(encode_retime_plan(plan(src)))
    body['network_host']='example.invalid'
    with pytest.raises(MidiFormatError):decode_retime_plan(json.dumps(body).encode())


def test_zero_denominator_in_schema_rejected():
    src=source();body=json.loads(encode_retime_plan(plan(src)))
    body['maximum_tick_error']['denominator']=0
    with pytest.raises(MidiFormatError):decode_retime_plan(json.dumps(body).encode())


def test_float_error_fraction_in_schema_rejected():
    src=source();body=json.loads(encode_retime_plan(plan(src)))
    body['maximum_tick_error']['numerator']=.5
    with pytest.raises(MidiFormatError):decode_retime_plan(json.dumps(body).encode())


def test_source_digest_pin_fails_before_transform():
    src=source()
    with pytest.raises(MidiIntegrityError,match='stale'):
        retime_midi(src,replace(plan(src),source_sha256='f'*64))


def test_output_digest_pin_rejects_wrong_result():
    src=source()
    with pytest.raises(MidiIntegrityError,match='SHA-256'):
        retime_midi(src,replace(plan(src),expected_output_sha256='f'*64))


def test_correct_output_digest_pin_replays_bit_exact():
    src=source();p=plan(src)
    output=retime_midi(src,p)
    verified=retime_midi(src,replace(p,expected_output_sha256=output.receipt.output_sha256))
    assert verified.encoded==output.encoded


def test_retiming_does_not_modify_source_midi():
    src=source(tempo_points=((0,500000),(500,430000)))
    a=encode_smf(src.midi)
    retime_midi(src,plan(src,time_mode='seconds'))
    assert encode_smf(src.midi)==a


def test_retime_report_serialization_is_provenance_truthful():
    src=source()
    report=retime_midi(src,plan(src)).receipt.as_dict()
    assert report['source_modified'] is False
    assert report['external_hardware_used'] is False
    assert report['absolute_real_time_preserved_exactly'] is False
    assert report['note_pitches_preserved'] is True


def test_smpte_offset_metadata_not_silently_rewritten():
    mid=source()
    extra=MidiEvent.meta(0,0x54,b'\x00\x00\x00\x00\x00')
    events=tuple(e for e in mid.midi.tracks[0].events if not e.is_eot)+(extra,)
    changed=MidiFile(0,TimeDivision(480),(MidiTrack.from_events(events,end=1920),))
    snap=parse_smf(encode_smf(changed))
    with pytest.raises(MidiWorkstationError,match='SMPTE offset'):
        retime_midi(snap,plan(snap))


def test_controller_sysex_and_key_metadata_survive_beats_mode():
    src=source()
    extra=(MidiEvent.sysex(250,0xf0,b'\x7e\x00\xf7'),
           MidiEvent.meta(0,0x59,b'\x00\x00'),
           evt(300,0xb,0,1,88))
    events=tuple(e for e in src.midi.tracks[0].events if not e.is_eot)+extra
    m=MidiFile(0,TimeDivision(480),(MidiTrack.from_events(events,end=1920),))
    start=parse_smf(encode_smf(m))
    out=retime_midi(start,plan(start))
    assert [(e.status,e.data,e.meta_type) for e in start.midi.events]==[
           (e.status,e.data,e.meta_type) for e in out.midi.events]


def test_round_exact_covers_all_modes():
    assert round_exact(Fraction(3,2),'floor')==1
    assert round_exact(Fraction(3,2),'ceil')==2
    assert round_exact(Fraction(3,2),'nearest')==2
    assert round_exact(Fraction(3,1),'exact')==3
    with pytest.raises(MidiIntegrityError):round_exact(Fraction(3,2),'exact')


def test_seconds_mode_with_tempo_map_is_deterministic():
    src=source(tempo_points=((0,440000),(250,650000),(1250,330000)))
    p=plan(src,time_mode='seconds',constant_tempo_microseconds=500000,
           destination_ppqn=960)
    x=retime_midi(src,p).encoded
    assert x==retime_midi(src,p).encoded


def test_randomized_retiming_preserves_notes_and_increasing_order():
    rng=random.Random(913)
    for _ in range(120):
        ppq=rng.choice((240,480,720,960))
        new=rng.choice((480,960,1920))
        start=rng.randrange(1,250)
        duration=rng.randrange(40,400)
        src=source(ppqn=ppq,end=1920,notes=((start,start+duration,60),))
        result=retime_midi(src,plan(src,destination_ppqn=new))
        assert result.receipt.output_note_count==1
        spans=[e.tick for e in result.midi.events if e.is_note_on or e.is_note_off]
        assert spans[0]<spans[1]
        assert result.midi.end>=spans[1]
