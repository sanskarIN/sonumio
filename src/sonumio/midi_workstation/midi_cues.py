"""Typed MIDI rehearsal cues and exact source-pinned annotation transactions.

Markers and cues are metadata, not audible musical events. Editing is always
atomic and keeps the entire original event stream (including track ordering
and end ticks) except the explicitly selected annotations. Review inspection
redacts human text by default, because MIDI metadata can contain names, lyrics
and other private information. Redaction never claims anonymization.
"""
from __future__ import annotations

from dataclasses import dataclass,asdict
from fractions import Fraction
from hashlib import sha256 as _sha256

from .contracts import (MidiFormatError,MidiIntegrityError,MidiLimitError,
    MidiWorkstationError,assert_keys,canonical_json,integer,parse_json,sha256)
from .midi_event_patch import (EventPatchOperation,MidiEventPatch,
    apply_event_patch,event_sha)
from .midi_meter_grid import build_musical_grid
from .model import MidiEvent,MidiSnapshot

CUE_PROTOCOL='sonumio-midi-rehearsal-cues-v1'
CUE_EDIT_PROTOCOL='sonumio-midi-rehearsal-cue-edit-v1'
CUE_TYPES={'marker':0x06,'cue':0x07}
TYPE_NAMES={value:key for key,value in CUE_TYPES.items()}
MAX_CUES=2048
MAX_CUE_EDITS=128
MAX_CUE_PLAN_BYTES=65536
MAX_CUE_LABEL_BYTES=128


def _text(value):
    if type(value) is not str or not value or value!=value.strip():
        raise MidiWorkstationError('Cue label must be nonempty trimmed UTF-8')
    if any(ord(ch)<32 or ord(ch)==127 for ch in value):
        raise MidiWorkstationError('Cue labels cannot contain control characters')
    if len(value.encode('utf-8'))>MAX_CUE_LABEL_BYTES:
        raise MidiLimitError('Cue label exceeds strict byte budget')
    return value


def _decode_label(data:bytes):
    try:value=data.decode('utf-8','strict')
    except UnicodeError as exc:
        raise MidiFormatError('MIDI cue metadata must be valid UTF-8') from exc
    return _text(value)


@dataclass(frozen=True,slots=True)
class CueRecord:
    track:int
    index:int
    tick:int
    kind:str
    label:str
    event_sha256:str

    def __post_init__(self):
        integer(self.track,'cue track',0,63)
        integer(self.index,'cue event index',0,45000)
        integer(self.tick,'cue tick',0,0x0fffffff)
        if self.kind not in CUE_TYPES:
            raise MidiFormatError('Unknown MIDI cue metadata type')
        _text(self.label)
        sha256(self.event_sha256,'cue original event identity')

    def as_dict(self,*,include_labels:bool=False):
        if type(include_labels) is not bool:
            raise MidiWorkstationError('Cue label-disclosure option must be boolean')
        return {'track':self.track,'index':self.index,'tick':self.tick,
            'kind':self.kind,'label_sha256':_sha256(self.label.encode()).hexdigest(),
            'label_bytes':len(self.label.encode('utf-8')),
            'label':self.label if include_labels else None,
            'event_sha256':self.event_sha256}


@dataclass(frozen=True,slots=True)
class CueEdit:
    action:str
    track:int
    index:int
    tick:int|None=None
    kind:str|None=None
    label:str|None=None
    expected_event_sha256:str|None=None

    def __post_init__(self):
        if self.action not in ('insert','remove','replace'):
            raise MidiWorkstationError('Cue edit must insert, remove or replace')
        integer(self.track,'cue edit track',0,63)
        integer(self.index,'original cue event index',0,45000)
        if self.action=='remove':
            if self.tick is not None or self.kind is not None or self.label is not None:
                raise MidiFormatError('Cue removal cannot contain replacement payload')
            sha256(self.expected_event_sha256,'removed cue event identity')
        else:
            integer(self.tick,'cue edit tick',0,0x0fffffff)
            if self.kind not in CUE_TYPES:
                raise MidiWorkstationError('Cue edit kind must be marker or cue')
            _text(self.label)
            if self.action=='replace':
                sha256(self.expected_event_sha256,'replaced cue event identity')
            elif self.expected_event_sha256 is not None:
                raise MidiFormatError('Cue insertion cannot claim a removed event identity')

    def as_dict(self):return asdict(self)


@dataclass(frozen=True,slots=True)
class CueEditPlan:
    source_sha256:str
    edits:tuple[CueEdit,...]
    expected_output_sha256:str|None=None

    def __post_init__(self):
        sha256(self.source_sha256,'original rehearsal MIDI SHA-256')
        if (type(self.edits) is not tuple or not 1<=len(self.edits)<=MAX_CUE_EDITS
                or any(not isinstance(x,CueEdit) for x in self.edits)):
            raise MidiWorkstationError('Cue plan requires 1..128 exact typed edits')
        identity=tuple((x.track,x.index,x.action) for x in self.edits)
        if identity!=tuple(sorted(set(identity))):
            raise MidiFormatError('Cue edits must be in canonical sorted order')
        touched=[(x.track,x.index) for x in self.edits if x.action!='insert']
        if len(touched)!=len(set(touched)):
            raise MidiFormatError('Cue cannot remove and replace an original event together')
        inserts=[(x.track,x.index) for x in self.edits if x.action=='insert']
        if len(inserts)!=len(set(inserts)):
            raise MidiFormatError('Insert identical cue slots through a single explicit event')
        if self.expected_output_sha256 is not None:
            sha256(self.expected_output_sha256,'expected output cue digest')

    def as_dict(self):
        return {'protocol':CUE_EDIT_PROTOCOL,'source_sha256':self.source_sha256,
            'edits':[x.as_dict() for x in self.edits],
            'expected_output_sha256':self.expected_output_sha256}

    @property
    def sha256(self):return _sha256(encode_cue_plan(self)).hexdigest()


def encode_cue_plan(plan:CueEditPlan)->bytes:
    if not isinstance(plan,CueEditPlan):
        raise MidiWorkstationError('Expected typed source-pinned cue plan')
    return canonical_json(plan.as_dict(),limit=MAX_CUE_PLAN_BYTES)


def decode_cue_plan(raw:bytes)->CueEditPlan:
    data=assert_keys(parse_json(raw,limit=MAX_CUE_PLAN_BYTES),
       {'protocol','source_sha256','edits','expected_output_sha256'},
       context='rehearsal cue edit plan')
    if data['protocol']!=CUE_EDIT_PROTOCOL:
        raise MidiFormatError('Unknown cue edit plan version')
    rows=data['edits']
    if type(rows) is not list or not 1<=len(rows)<=MAX_CUE_EDITS:
        raise MidiLimitError('Cue plan requires bounded edits')
    edits=[]
    for row in rows:
        attrs=assert_keys(row,{'action','track','index','tick','kind','label',
                               'expected_event_sha256'},context='cue edit operation')
        edits.append(CueEdit(**attrs))
    result=CueEditPlan(data['source_sha256'],tuple(edits),data['expected_output_sha256'])
    if encode_cue_plan(result)!=raw:
        raise MidiFormatError('Cue edit plan must be in canonical JSON encoding')
    return result


def inspect_cues(source:MidiSnapshot,*,include_labels=False,
                 first=0,limit=128,include_bar_positions=True)->dict:
    if not isinstance(source,MidiSnapshot):
        raise MidiWorkstationError('Expected verified MIDI snapshot for cue inspection')
    if type(include_labels) is not bool or type(include_bar_positions) is not bool:
        raise MidiWorkstationError('Cue inspection options must be booleans')
    integer(first,'first requested cue',0,MAX_CUES)
    integer(limit,'cue inspection page limit',1,256)
    rows=[]
    for t,track in enumerate(source.midi.tracks):
        for idx,event in enumerate(track.events[:-1]):
            if event.status==0xff and event.meta_type in TYPE_NAMES:
                if len(rows)>=MAX_CUES:
                    raise MidiLimitError('Cue count exceeds inspection resource budget')
                rows.append(CueRecord(t,idx,event.tick,TYPE_NAMES[event.meta_type],
                                      _decode_label(event.data),event_sha(event)))
    rows.sort(key=lambda x:(x.tick,x.track,x.index))
    grid=None
    if include_bar_positions and not source.midi.division.smpte and source.midi.format!=2 and source.midi.end:
        grid=build_musical_grid(source)
    page=[]
    for item in rows[first:first+limit]:
        result=item.as_dict(include_labels=include_labels)
        if grid is not None:
            beat=grid.at_tick(item.tick)
            result['bar']=beat.bar
            result['beat']=[beat.beat.numerator,beat.beat.denominator]
        page.append(result)
    return {'protocol':CUE_PROTOCOL,'source_sha256':source.sha256,
        'cue_count':len(rows),'rows':page,
        'first':first,'next':first+len(page) if first+len(page)<len(rows) else None,
        'labels_disclosed':include_labels,
        'source_modified':False,'privacy_guaranteed':False}


def cue_sections(source:MidiSnapshot,*,include_labels=False)->dict:
    if type(include_labels) is not bool:
        raise MidiWorkstationError('Cue sections label option must be bool')
    page=inspect_cues(source,include_labels=include_labels,first=0,
                      limit=256,include_bar_positions=False)
    if page['cue_count']>256:
        raise MidiLimitError('Cue section extraction exceeds bounded segment count')
    sorted_rows=page['rows']
    markers=[x for x in sorted_rows if x['kind']=='marker']
    if not markers:
        return {'protocol':'sonumio-midi-rehearsal-section-map-v1',
                'source_sha256':source.sha256,'segments':[],
                'markers':0,'source_modified':False}
    used=set()
    for item in markers:
        if item['tick'] in used:
            raise MidiWorkstationError('Simultaneous rehearsal markers make section identity ambiguous')
        used.add(item['tick'])
    segments=[]
    for i,item in enumerate(markers):
        stop=markers[i+1]['tick'] if i+1<len(markers) else source.midi.end
        if item['tick']<stop:
            segments.append({'start':item['tick'],'stop':stop,
                'length_ticks':stop-item['tick'],'label':item['label'],
                'label_sha256':item['label_sha256'],
                'track':item['track'],'event_index':item['index']})
    return {'protocol':'sonumio-midi-rehearsal-section-map-v1',
            'source_sha256':source.sha256,'segments':segments,
            'markers':len(markers),'labels_disclosed':include_labels,
            'source_modified':False}


def apply_cue_plan(source:MidiSnapshot,plan:CueEditPlan):
    if not isinstance(source,MidiSnapshot) or not isinstance(plan,CueEditPlan):
        raise MidiWorkstationError('Expected verified MIDI source and cue edit plan')
    if source.sha256!=plan.source_sha256:
        raise MidiIntegrityError('Cue edit plan is pinned to a different MIDI source')
    original=source.midi
    operations=[]
    for edit in plan.edits:
        if edit.track>=len(original.tracks):
            raise MidiWorkstationError('Cue destination track does not exist')
        events=original.tracks[edit.track].events[:-1]
        if edit.index>len(events) or edit.action!='insert' and edit.index==len(events):
            raise MidiWorkstationError('Cue original event index is out of bounds')
        before=None
        if edit.action!='insert':
            before=events[edit.index]
            if before.status!=0xff or before.meta_type not in TYPE_NAMES:
                raise MidiWorkstationError('Cue replacement must target an original marker or cue')
            if event_sha(before)!=edit.expected_event_sha256:
                raise MidiIntegrityError('Cue event identity mismatch; base was edited')
        after=(MidiEvent.meta(edit.tick,CUE_TYPES[edit.kind],edit.label.encode('utf-8'))
               if edit.action!='remove' else None)
        operations.append(EventPatchOperation(edit.track,edit.index,edit.action,
            edit.expected_event_sha256,after))
    patch=MidiEventPatch(source.sha256,tuple(sorted(operations,key=lambda x:x.identity)),
          expected_output_sha256=plan.expected_output_sha256)
    result=apply_event_patch(source,patch)
    assert result.midi.format==original.format
    assert result.midi.division==original.division
    assert tuple(t.end for t in result.midi.tracks)==tuple(t.end for t in original.tracks)
    report={'protocol':'sonumio-midi-rehearsal-cue-edit-receipt-v1',
            'source_sha256':source.sha256,'cue_plan_sha256':plan.sha256,
            'output_sha256':result.receipt.output_sha256,
            'operations':len(operations),'inserted':sum(x.action=='insert' for x in operations),
            'replaced':sum(x.action=='replace' for x in operations),
            'removed':sum(x.action=='remove' for x in operations),
            'source_note_stream_preserved':True,'source_files_modified':False,
            'model_inference':False}
    return result,report
