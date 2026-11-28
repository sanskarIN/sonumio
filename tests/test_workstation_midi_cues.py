"""Metadata only rehearsal cues and source-revision identity regression."""
from hashlib import sha256
import json
import random
from fractions import Fraction
import pytest
from sonumio.midi_workstation.midi_cues import (
    CueEdit,CueEditPlan,apply_cue_plan,encode_cue_plan,decode_cue_plan,
    inspect_cues,cue_sections,
)
from sonumio.midi_workstation.midi_event_patch import event_sha
from sonumio.midi_workstation.model import MidiEvent,MidiFile,MidiTrack,TimeDivision
from sonumio.midi_workstation.smf import encode_smf,parse_smf
from sonumio.midi_workstation.contracts import (
    MidiFormatError,MidiIntegrityError,MidiLimitError,MidiWorkstationError,
)


def meta(t,k,text):return MidiEvent.meta(t,k,text.encode('utf-8'))

def session(*,markers=((0,'Intro'),(480,'Chorus')),
            cues=((720,'Watch!'),), fmt=1):
    conductor=[MidiEvent.meta(0,0x58,bytes((4,2,24,8)))]
    conductor.extend(meta(t,0x06,label) for t,label in markers)
    conductor.extend(meta(t,0x07,label) for t,label in cues)
    music=[MidiEvent.channel(10,0x9,0,60,100),
           MidiEvent.channel(100,0x8,0,60,0)]
    if fmt==0:
        tracks=(MidiTrack.from_events(tuple(conductor+music),end=960),)
    else:
        tracks=(MidiTrack.from_events(tuple(conductor),end=960),
                MidiTrack.from_events(tuple(music),end=960))
    return parse_smf(encode_smf(MidiFile(fmt,TimeDivision(480),tracks)))


def plan_for(source,edits):
    return CueEditPlan(source.sha256,tuple(sorted(edits,key=lambda e:(e.track,e.index,e.action))))


def cue_at(source,label):
    events=source.midi.tracks[0].events[:-1]
    for i,event in enumerate(events):
        if event.status==0xff and event.meta_type in (6,7) and event.data.decode()==label:
            return i,event
    raise AssertionError('missing fixture cue')


def test_inspection_redacts_labels_by_default():
    source=session()
    report=inspect_cues(source)
    assert report['cue_count']==3
    assert all(x['label'] is None for x in report['rows'])
    assert report['labels_disclosed'] is False
    assert report['rows'][0]['bar']==1


def test_explicit_inspection_discloses_labels():
    report=inspect_cues(session(),include_labels=True)
    assert [x['label'] for x in report['rows']]==['Intro','Chorus','Watch!']
    assert report['rows'][1]['kind']=='marker'


def test_section_extraction_uses_exact_marker_ticks():
    report=cue_sections(session(),include_labels=True)
    assert report['segments']==[
        {'start':0,'stop':480,'length_ticks':480,'label':'Intro',
         'label_sha256':sha256(b'Intro').hexdigest(),'track':0,'event_index':1},
        {'start':480,'stop':960,'length_ticks':480,'label':'Chorus',
         'label_sha256':sha256(b'Chorus').hexdigest(),'track':0,'event_index':2},
    ]
    assert report['markers']==2


def test_simultaneous_sections_are_rejected():
    with pytest.raises(MidiWorkstationError,match='Simultaneous'):
        cue_sections(session(markers=((0,'A'),(0,'B'))))


def test_sections_without_any_marker_are_empty():
    assert cue_sections(session(markers=()))['segments']==[]


def test_changed_marker_insertion_preserves_pitched_notes():
    source=session(markers=((0,'Intro'),))
    p=plan_for(source,[CueEdit('insert',0,1,tick=480,kind='marker',label='Second')])
    output,receipt=apply_cue_plan(source,p)
    assert receipt['inserted']==1
    assert output.midi.tracks[1]==source.midi.tracks[1]
    assert [x['label'] for x in inspect_cues(parse_smf(output.encoded),include_labels=True)['rows']]==[
       'Intro','Second','Watch!']
    assert output.receipt.output_sha256==sha256(output.encoded).hexdigest()


def test_replace_one_cue_without_changing_others():
    s=session()
    idx,old=cue_at(s,'Watch!')
    p=plan_for(s,[CueEdit('replace',0,idx,tick=780,kind='cue',label='New cue',
                         expected_event_sha256=event_sha(old))])
    out,receipt=apply_cue_plan(s,p)
    assert receipt['replaced']==1
    assert out.midi.tracks[1]==s.midi.tracks[1]
    assert inspect_cues(parse_smf(out.encoded),include_labels=True)['rows'][-1]['label']=='New cue'


def test_remove_marker_without_touching_other_events():
    s=session();idx,old=cue_at(s,'Chorus')
    p=plan_for(s,[CueEdit('remove',0,idx,expected_event_sha256=event_sha(old))])
    out,report=apply_cue_plan(s,p)
    assert report['removed']==1
    assert cue_sections(parse_smf(out.encoded))['markers']==1
    assert out.midi.tracks[1]==s.midi.tracks[1]


def test_rejects_replacing_channel_note_instead_of_cue():
    s=session()
    note=s.midi.tracks[1].events[0]
    p=plan_for(s,[CueEdit('replace',1,0,tick=0,kind='cue',label='Wrong',
                         expected_event_sha256=event_sha(note))])
    with pytest.raises(MidiWorkstationError,match='target'):
        apply_cue_plan(s,p)


def test_cue_edit_requires_source_exact_digest():
    s=session()
    p=CueEditPlan('0'*64,(CueEdit('insert',0,1,tick=200,kind='marker',label='Hi'),))
    with pytest.raises(MidiIntegrityError,match='different MIDI source'):
        apply_cue_plan(s,p)


def test_cue_replacement_requires_original_event_digest():
    s=session();idx,old=cue_at(s,'Intro')
    p=plan_for(s,[CueEdit('replace',0,idx,tick=0,kind='marker',label='V2',
                         expected_event_sha256='0'*64)])
    with pytest.raises(MidiIntegrityError,match='identity'):
        apply_cue_plan(s,p)


def test_canonical_plan_roundtrip():
    s=session();p=plan_for(s,[CueEdit('insert',0,1,tick=240,kind='marker',label='Quiet')])
    raw=encode_cue_plan(p)
    assert decode_cue_plan(raw)==p
    assert sha256(raw).hexdigest()==p.sha256


def test_reject_noncanonical_cue_plan():
    s=session();p=plan_for(s,[CueEdit('insert',0,1,tick=240,kind='marker',label='Quiet')])
    with pytest.raises(MidiFormatError,match='canonical'):
        decode_cue_plan(encode_cue_plan(p)+b' ')


def test_prevent_duplicate_cue_source_edits():
    s=session();idx,old=cue_at(s,'Intro')
    with pytest.raises(MidiFormatError):
        CueEditPlan(s.sha256,(CueEdit('remove',0,idx,expected_event_sha256=event_sha(old)),
              CueEdit('replace',0,idx,tick=0,kind='marker',label='New',
                      expected_event_sha256=event_sha(old))))


def test_no_track_mutation_on_error():
    s=session()
    before=encode_smf(s.midi)
    p=plan_for(s,[CueEdit('insert',7,2,tick=240,kind='marker',label='Wrong track')])
    with pytest.raises(MidiWorkstationError):apply_cue_plan(s,p)
    assert encode_smf(s.midi)==before


def test_report_contains_only_hashes_until_disclosure():
    s=session(markers=((0,'someone private@example.org'),))
    obj=inspect_cues(s)
    assert 'private@example.org' not in str(obj)
    assert len(obj['rows'][0]['label_sha256'])==64


def test_cue_limit_enforced():
    s=session()
    with pytest.raises(MidiWorkstationError):inspect_cues(s,limit=257)


@pytest.mark.parametrize('bad',['', '  spaces  ', 'a\nb', '\0', 'b'*129])
def test_invalid_labels_are_rejected(bad):
    with pytest.raises((MidiWorkstationError,MidiLimitError)):
        CueEdit('insert',0,1,tick=100,kind='cue',label=bad)


@pytest.mark.parametrize('bad',[-1,129])
def test_invalid_track_or_budget(bad):
    with pytest.raises((MidiWorkstationError,MidiLimitError)):
        CueEditPlan('0'*64,(CueEdit('insert',0,0,tick=100,kind='marker',label='X'),)*bad)


def test_fractional_meter_position_shown_with_exact_numerators():
    s=session(markers=((15,'Opening'),))
    report=inspect_cues(s,include_labels=True)
    item=report['rows'][0]
    assert item['beat']==[1,32]


def test_many_randomized_marker_edits_replay_exactly():
    rng=random.Random(332)
    for i in range(80):
        s=session(markers=((0,'Opening'),))
        tick=rng.randrange(10,850)
        label='Sample'+str(i)
        p=plan_for(s,[CueEdit('insert',0,1,tick=tick,kind='marker',label=label)])
        output,receipt=apply_cue_plan(s,p)
        assert parse_smf(output.encoded).midi==output.midi
        assert receipt['inserted']==1


def test_boolean_track_selector_is_rejected():
    with pytest.raises(MidiWorkstationError):
        CueEdit('insert', True, 0, tick=100, kind='marker', label='Invalid')
