"""Atomic, source-pinned MIDI conductor metadata editing.

Conductor events are tempo, meter and key signature changes; this subsystem
never touches note/controller/SysEx messages or guesses missing time values.
Every requested change is an explicit add/replace/delete at a fixed MIDI tick.
The edit is atomic and preserves the event order of untouched messages.

All event ticks are preserved. Replacing tempo changes real playback times,
so the result records durations on both old and new clocks. The module does
NOT claim that existing audio exports remain aligned after a tempo edit.

Format-1 conductor ownership is intentionally restrictive: if a selected
meta family is already authored on another track, refuse to create a new
conflicting map instead of guessing which conductor wins. Format-2 tracks
are independent sequences and must be individually selected.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
from hashlib import sha256 as _sha256

from .contracts import (
    MAX_EVENTS_PER_TRACK, MAX_TICK, MidiFormatError, MidiIntegrityError,
    MidiLimitError, MidiWorkstationError, assert_keys, canonical_json,
    integer, parse_json, sha256,
)
from .model import (
    META_KEY, META_METER, META_TEMPO, MidiEvent, MidiFile, MidiSnapshot,
    MidiTrack,
)
from .smf import encode_smf, parse_smf
from .tempo import TempoMap

PROTOCOL='sonumio-source-pinned-midi-conductor-edit-v1'
MAX_CONDUCTOR_OPS=256
MAX_CONDUCTOR_PLAN_BYTES=65536
_FAMILY={'tempo':META_TEMPO,'meter':META_METER,'key':META_KEY}
_ACTIONS=frozenset(('set','remove'))


@dataclass(frozen=True,slots=True)
class ConductorOperation:
    tick:int
    family:str
    action:str
    tempo_us_per_quarter:int|None=None
    meter_numerator:int|None=None
    meter_denominator:int|None=None
    clocks_per_metronome:int|None=None
    thirtyseconds_per_quarter:int|None=None
    key_fifths:int|None=None
    key_minor:bool|None=None

    def __post_init__(self):
        integer(self.tick,'conductor change tick',0,MAX_TICK)
        if self.family not in _FAMILY:
            raise MidiWorkstationError('Unknown MIDI conductor event family')
        if self.action not in _ACTIONS:
            raise MidiWorkstationError('Conductor operation must set or remove')
        data=self._payload_fields()
        if self.action=='remove':
            if any(value is not None for value in data):
                raise MidiFormatError('Removal operation must not carry event payload')
            return
        if self.family=='tempo':
            integer(self.tempo_us_per_quarter,'conductor tempo',1,0xFFFFFF)
            if any(value is not None for value in data[1:]):
                raise MidiFormatError('Tempo operation contains unrelated meter/key data')
        elif self.family=='meter':
            integer(self.meter_numerator,'meter numerator',1,255)
            integer(self.meter_denominator,'meter denominator',1,128)
            if self.meter_denominator & (self.meter_denominator-1):
                raise MidiFormatError('MIDI time signature denominator must be power of two')
            integer(self.clocks_per_metronome,'metronome clocks',1,255)
            integer(self.thirtyseconds_per_quarter,'32nds per quarter',1,255)
            if any(value is not None for value in (self.tempo_us_per_quarter,
                    self.key_fifths,self.key_minor)):
                raise MidiFormatError('Meter operation contains unrelated tempo/key data')
        else:
            integer(self.key_fifths,'key fifths + 7',-7,7)
            if type(self.key_minor) is not bool:
                raise MidiFormatError('Key mode must be bool for minor')
            if any(value is not None for value in data[:5]):
                raise MidiFormatError('Key signature contains unrelated tempo/meter data')

    def _payload_fields(self):
        return (self.tempo_us_per_quarter,self.meter_numerator,
                self.meter_denominator,self.clocks_per_metronome,
                self.thirtyseconds_per_quarter,self.key_fifths,self.key_minor)

    def to_event(self):
        if self.action!='set':raise MidiWorkstationError('Deletion does not generate a MIDI event')
        if self.family=='tempo':
            value=self.tempo_us_per_quarter.to_bytes(3,'big')
        elif self.family=='meter':
            value=bytes((self.meter_numerator,
                         self.meter_denominator.bit_length()-1,
                         self.clocks_per_metronome,self.thirtyseconds_per_quarter))
        else:
            value=bytes((self.key_fifths%256,int(self.key_minor)))
        return MidiEvent.meta(self.tick,_FAMILY[self.family],value)

    def as_dict(self):return asdict(self)


@dataclass(frozen=True,slots=True)
class ConductorEditPlan:
    source_sha256:str
    target_track:int
    operations:tuple[ConductorOperation,...]
    require_existing_on_remove:bool=True
    preserve_midi_ticks:bool=True

    def __post_init__(self):
        sha256(self.source_sha256,'conductor source revision SHA256')
        integer(self.target_track,'conductor destination track',0,63)
        if (type(self.operations) is not tuple or not 1<=len(self.operations)<=MAX_CONDUCTOR_OPS
                or any(not isinstance(x,ConductorOperation) for x in self.operations)):
            raise MidiWorkstationError('Conductor edit plan requires 1..256 typed operations')
        keys=[(x.tick,x.family) for x in self.operations]
        if keys!=sorted(set(keys)):
            raise MidiFormatError('Conductor changes must be sorted with no duplicate (tick,family)')
        if type(self.require_existing_on_remove) is not bool or self.preserve_midi_ticks is not True:
            raise MidiWorkstationError('Conductor plan must preserve all original MIDI ticks')

    def as_dict(self):
        return {'protocol':PROTOCOL,'source_sha256':self.source_sha256,
                'target_track':self.target_track,
                'operations':[x.as_dict() for x in self.operations],
                'require_existing_on_remove':self.require_existing_on_remove,
                'preserve_midi_ticks':self.preserve_midi_ticks}

    @property
    def sha256(self):return _sha256(encode_conductor_plan(self)).hexdigest()


def encode_conductor_plan(plan):
    if not isinstance(plan,ConductorEditPlan):
        raise MidiWorkstationError('Expected typed conductor edit plan')
    return canonical_json(plan.as_dict(),limit=MAX_CONDUCTOR_PLAN_BYTES)


def decode_conductor_plan(raw,*,require_canonical=True):
    obj=parse_json(raw,limit=MAX_CONDUCTOR_PLAN_BYTES)
    attrs=assert_keys(obj,{'protocol','source_sha256','target_track','operations',
                           'require_existing_on_remove','preserve_midi_ticks'},
                      context='conductor edit plan')
    if attrs['protocol']!=PROTOCOL:raise MidiFormatError('Unknown MIDI conductor edit protocol')
    operations=attrs['operations']
    if type(operations) is not list or not 1<=len(operations)<=MAX_CONDUCTOR_OPS:
        raise MidiFormatError('Conductor operation array out of bounds')
    fields=set(ConductorOperation.__dataclass_fields__)
    parsed=[]
    for op in operations:
        row=assert_keys(op,{'tick','family','action'},fields-{'tick','family','action'},
                        context='conductor operation')
        parsed.append(ConductorOperation(**row))
    plan=ConductorEditPlan(attrs['source_sha256'],attrs['target_track'],
                           tuple(parsed),attrs['require_existing_on_remove'],
                           attrs['preserve_midi_ticks'])
    if type(require_canonical) is not bool:
        raise MidiWorkstationError('require_canonical must be bool')
    if require_canonical and encode_conductor_plan(plan)!=raw:
        raise MidiFormatError('Conductor edit plan requires canonical JSON')
    return plan


@dataclass(frozen=True,slots=True)
class ConductorEditReceipt:
    source_sha256:str
    plan_sha256:str
    output_sha256:str
    selected_track:int
    operations:int
    original_meta_removed:int
    new_meta_added:int
    tempo_event_count:int
    meter_event_count:int
    key_event_count:int
    original_end_microseconds_numerator:int
    original_end_microseconds_denominator:int
    new_end_microseconds_numerator:int
    new_end_microseconds_denominator:int
    tempo_clock_changed:bool
    unchanged_nonconductor_messages:bool
    protocol:str='sonumio-midi-conductor-edit-receipt-v1'

    def as_dict(self):
        return {**asdict(self),'midi_ticks_preserved':True,
                'source_modified':False,'external_hardware_accessed':False,
                'audio_retimed':False,'perceptual_quality_established':False}


@dataclass(frozen=True,slots=True)
class ConductorEditResult:
    midi:MidiFile
    raw:bytes
    receipt:ConductorEditReceipt

    def __post_init__(self):
        if not isinstance(self.midi,MidiFile) or type(self.raw) is not bytes:
            raise MidiWorkstationError('Conductor result requires typed MIDI and bytes')
        if _sha256(self.raw).hexdigest()!=self.receipt.output_sha256:
            raise MidiIntegrityError('Conductor result payload failed SHA256 verification')


def _is_target_meta(event,kind):
    return event.status==0xff and event.meta_type==kind


def _current_family_events(midi,kind):
    return tuple((i,j,e) for i,track in enumerate(midi.tracks)
                 for j,e in enumerate(track.events) if _is_target_meta(e,kind))


def _clock(midi,track):
    return TempoMap.from_midi(midi,track=track if midi.format==2 else None)


def edit_conductor(snapshot:MidiSnapshot,plan:ConductorEditPlan)->ConductorEditResult:
    if not isinstance(snapshot,MidiSnapshot) or not isinstance(plan,ConductorEditPlan):
        raise MidiWorkstationError('Expected verified MIDI and conductor plan')
    if snapshot.sha256!=plan.source_sha256:
        raise MidiIntegrityError('Conductor plan does not match source MIDI revision')
    source=snapshot.midi
    if plan.target_track>=len(source.tracks):
        raise MidiWorkstationError('Conductor target track does not exist')
    selected=source.tracks[plan.target_track]
    if any(x.tick>selected.end for x in plan.operations):
        raise MidiLimitError('Conductor change extends beyond the track end marker')
    oldclock=_clock(source,plan.target_track)
    changes={(op.tick,_FAMILY[op.family]):op for op in plan.operations}
    target_types={_FAMILY[op.family] for op in plan.operations}
    if source.format!=2:
        for kind in target_types:
            if any(i!=plan.target_track for i,j,e in _current_family_events(source,kind)):
                raise MidiWorkstationError('Another MIDI track owns edited conductor event family')
    existing={}
    for index,event in enumerate(selected.events):
        key=(event.tick,event.meta_type)
        if event.status==0xff and event.meta_type in target_types:
            if key in existing:
                raise MidiFormatError('Duplicate conductor event at identical tick')
            existing[key]=index
    if plan.require_existing_on_remove:
        for key,op in changes.items():
            if op.action=='remove' and key not in existing:
                raise MidiWorkstationError('Cannot remove conductor event that does not exist')
    # Retain untouched raw events exactly, keeping their original timestamp and
    # order. At a replaced tick the new meta event is emitted once at the old
    # event's position; otherwise an insertion is ordered immediately before
    # old events at the matching tick (including a final EOT).
    removed=0
    preserved=[]
    for index,event in enumerate(selected.events):
        key=(event.tick,event.meta_type)
        if event.status==0xff and key in changes:
            removed+=1
            if changes[key].action=='set':
                preserved.append((event.tick,0,index,changes[key].to_event()))
            continue
        preserved.append((event.tick,1,index,event))
    added=[]
    for key,op in changes.items():
        if op.action=='set' and key not in existing:
            added.append((op.tick,0,-1,op.to_event()))
    combined=sorted((*preserved,*added),key=lambda x:(x[0],x[1],x[2]))
    events=tuple(e for _,_,_,e in combined if not e.is_eot)
    if len(events)+1>MAX_EVENTS_PER_TRACK:
        raise MidiLimitError('Conductor operation would exceed MIDI track event budget')
    tracks=list(source.tracks)
    tracks[plan.target_track]=MidiTrack.from_events(events,end=selected.end)
    changed=source.with_tracks(tuple(tracks))
    encoded=encode_smf(changed)
    replay=parse_smf(encoded)
    if replay.midi!=changed:
        raise MidiIntegrityError('Conductor result changed during binary roundtrip')
    # Every ordinary message, SysEx payload and unrelated meta event must be
    # identical (including its originating track and chronological tick).
    def ordinary(midi):
        return tuple((track,e) for track,seq in enumerate(midi.tracks)
                     for e in seq.events if not (e.status==0xff and e.meta_type in target_types))
    if ordinary(source)!=ordinary(changed):
        raise MidiIntegrityError('Conductor edit modified unrelated original messages')
    newclock=_clock(changed,plan.target_track)
    oldtime=oldclock.tick_to_microseconds(source.end)
    newtime=newclock.tick_to_microseconds(changed.end)
    counts={family:len(_current_family_events(changed,kind))
            for family,kind in _FAMILY.items()}
    receipt=ConductorEditReceipt(snapshot.sha256,plan.sha256,replay.sha256,
           plan.target_track,len(plan.operations),removed,
           sum(op.action=='set' for op in plan.operations),
           counts['tempo'],counts['meter'],counts['key'],
           oldtime.numerator,oldtime.denominator,
           newtime.numerator,newtime.denominator,
           oldtime!=newtime,True)
    return ConductorEditResult(changed,encoded,receipt)


def conductor_inspection(snapshot:MidiSnapshot,*,track:int|None=None):
    if not isinstance(snapshot,MidiSnapshot):
        raise MidiWorkstationError('Conductor inspection requires verified MIDI')
    midi=snapshot.midi
    if track is not None:
        integer(track,'conductor inspection track',0,len(midi.tracks)-1)
    if midi.format==2 and track is None:
        raise MidiWorkstationError('Format-2 conductor inspection needs one track')
    selected=range(len(midi.tracks)) if track is None else (track,)
    rows=[]
    for i in selected:
        for event in midi.tracks[i].events:
            if event.status==0xff and event.meta_type in _FAMILY.values():
                row={'track':i,'tick':event.tick,'family':next(k for k,v in _FAMILY.items()
                        if v==event.meta_type),'payload_hex':event.data.hex()}
                if event.meta_type==META_TEMPO:
                    row['microseconds_per_quarter']=int.from_bytes(event.data,'big')
                elif event.meta_type==META_METER:
                    row['numerator']=event.data[0]
                    row['denominator']=2**event.data[1]
                else:
                    row['fifths']=event.data[0] if event.data[0]<128 else event.data[0]-256
                    row['minor']=bool(event.data[1])
                rows.append(row)
    rows.sort(key=lambda row:(row['tick'],row['track'],row['family']))
    return {'protocol':'sonumio-source-bound-conductor-inspection-v1',
            'source_sha256':snapshot.sha256,'midi_format':midi.format,
            'track':track,'events':rows,
            'source_modified':False,'model_inference':False,'audio_rendered':False}
