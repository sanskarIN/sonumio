"""Immutable event-level MIDI patches pinned to an exact source revision.

Operations address the ORIGINAL zero-based non-EOT event index. A group of
removals, replacements and insertions is staged as a single transaction:
indexes never shift between operations, no partial edits are published, and
the complete result is round-trip decoded and performance-note validated.

Unlike a general-purpose byte patch, this format cannot replace track ends,
change the MIDI clock, invoke external MIDI controllers, or silently modify
conductor metadata and device-oriented SysEx. Opt-in policy flags expose the
few high-risk semantic boundaries rather than implying perfect equivalence.
"""
from __future__ import annotations

from dataclasses import asdict,dataclass
from hashlib import sha256 as _sha256

from .contracts import (
    MAX_EVENTS,MAX_EVENTS_PER_TRACK,MAX_TICK,MidiFormatError,
    MidiIntegrityError,MidiLimitError,MidiWorkstationError,
    assert_keys,canonical_json,integer,parse_json,sha256,
)
from .model import MidiEvent,MidiFile,MidiSnapshot,MidiTrack
from .performance import reconstruct_performance,PerformanceSettings
from .smf import encode_smf,parse_smf

PROTOCOL='sonumio-source-pinned-midi-semantic-event-patch-v1'
MAX_PATCH_BYTES=512*1024
MAX_EVENT_OPERATIONS=1024
RISKY_CONTROLLERS=frozenset((0,32,6,38,64,96,97,98,99,100,101,120,121,122,123,124,125,126,127))


def event_sha(event:MidiEvent)->str:
    if not isinstance(event,MidiEvent):
        raise MidiWorkstationError('Expected typed MIDI event for revision digest')
    return _sha256(canonical_json({'tick':event.tick,'status':event.status,
                   'meta_type':event.meta_type,'payload_hex':event.data.hex()},
                   limit=1024*1024)).hexdigest()


def event_record(event:MidiEvent)->dict:
    return {'tick':event.tick,'status':event.status,
            'meta_type':event.meta_type,'payload_hex':event.data.hex()}


def parse_event_record(record:dict)->MidiEvent:
    values=assert_keys(record,{'tick','status','meta_type','payload_hex'},
                       context='patched MIDI event')
    raw=values['payload_hex']
    if (type(raw) is not str or len(raw)>512*1024 or len(raw)%2
            or any(c not in '0123456789abcdef' for c in raw)):
        raise MidiFormatError('Patched MIDI event payload must be lowercase bounded hex')
    if (type(values['status']) is not int or type(values['tick']) is not int):
        raise MidiFormatError('MIDI event fields must be exact integers')
    event=MidiEvent(values['tick'],values['status'],bytes.fromhex(raw),values['meta_type'])
    if event.is_eot:
        raise MidiFormatError('Event patches cannot inject end-of-track meta markers')
    return event


@dataclass(frozen=True,slots=True)
class EventPatchOperation:
    track:int
    index:int
    action:str
    expected_event_sha256:str|None=None
    event:MidiEvent|None=None
    insert_order:int=0

    def __post_init__(self):
        integer(self.track,'patch track',0,63)
        integer(self.index,'patch original event index',0,MAX_EVENTS_PER_TRACK)
        integer(self.insert_order,'patch insert order',0,1024)
        if self.action not in ('insert','remove','replace'):
            raise MidiWorkstationError('Unknown event patch action')
        if self.action=='insert':
            if self.expected_event_sha256 is not None:
                raise MidiFormatError('Insert event cannot claim an original event digest')
            if not isinstance(self.event,MidiEvent) or self.event.is_eot:
                raise MidiFormatError('Inserted MIDI event must be ordinary non-EOT event')
        else:
            sha256(self.expected_event_sha256,'original patched event digest')
            if self.action=='remove' and self.event is not None:
                raise MidiFormatError('Remove event cannot carry replacement content')
            if self.action=='replace' and (not isinstance(self.event,MidiEvent)
                                           or self.event.is_eot):
                raise MidiFormatError('Replace needs a typed non-EOT event')
            if self.insert_order!=0:
                raise MidiFormatError('Noninsert patch operations cannot have insert_order')

    @property
    def identity(self):
        return self.track,self.index,0 if self.action=='insert' else 1,self.insert_order

    def as_dict(self):
        return {'track':self.track,'index':self.index,'action':self.action,
                'expected_event_sha256':self.expected_event_sha256,
                'event':None if self.event is None else event_record(self.event),
                'insert_order':self.insert_order}


@dataclass(frozen=True,slots=True)
class MidiEventPatch:
    source_sha256:str
    operations:tuple[EventPatchOperation,...]
    allow_conductor_edits:bool=False
    allow_stateful_controller_edits:bool=False
    allow_sysex_edits:bool=False
    expected_output_sha256:str|None=None

    def __post_init__(self):
        sha256(self.source_sha256,'event patch base MIDI digest')
        if (type(self.operations) is not tuple or not 1<=len(self.operations)<=MAX_EVENT_OPERATIONS
                or any(not isinstance(op,EventPatchOperation) for op in self.operations)):
            raise MidiWorkstationError('Expected 1..1024 typed MIDI event operations')
        order=tuple(op.identity for op in self.operations)
        if order!=tuple(sorted(set(order))):
            raise MidiFormatError('Event patch operations must have unique canonical identities')
        touched=set()
        for op in self.operations:
            if op.action=='insert':continue
            key=op.track,op.index
            if key in touched:
                raise MidiFormatError('Cannot remove and replace the same MIDI source event')
            touched.add(key)
        for field in ('allow_conductor_edits','allow_stateful_controller_edits','allow_sysex_edits'):
            if type(getattr(self,field)) is not bool:
                raise MidiWorkstationError('MIDI patch safety policies must be explicit booleans')
        if self.expected_output_sha256 is not None:
            sha256(self.expected_output_sha256,'expected patched MIDI digest')

    def as_dict(self):return {'protocol':PROTOCOL,'source_sha256':self.source_sha256,
        'operations':[op.as_dict() for op in self.operations],
        'allow_conductor_edits':self.allow_conductor_edits,
        'allow_stateful_controller_edits':self.allow_stateful_controller_edits,
        'allow_sysex_edits':self.allow_sysex_edits,
        'expected_output_sha256':self.expected_output_sha256}

    @property
    def sha256(self):return _sha256(encode_event_patch(self)).hexdigest()


def encode_event_patch(plan:MidiEventPatch)->bytes:
    if not isinstance(plan,MidiEventPatch):
        raise MidiWorkstationError('Expected typed MIDI semantic patch')
    return canonical_json(plan.as_dict(),limit=MAX_PATCH_BYTES)


def decode_event_patch(raw:bytes)->MidiEventPatch:
    values=assert_keys(parse_json(raw,limit=MAX_PATCH_BYTES),{
        'protocol','source_sha256','operations','allow_conductor_edits',
        'allow_stateful_controller_edits','allow_sysex_edits','expected_output_sha256'
    },context='semantic MIDI patch')
    if values['protocol']!=PROTOCOL:raise MidiFormatError('Unknown MIDI event patch schema')
    entries=values['operations']
    if type(entries) is not list or not 1<=len(entries)<=MAX_EVENT_OPERATIONS:
        raise MidiFormatError('Invalid bounded MIDI event patch list')
    ops=[]
    for item in entries:
        fields=assert_keys(item,{'track','index','action','expected_event_sha256',
                                 'event','insert_order'},context='semantic patch operation')
        event=None if fields['event'] is None else parse_event_record(fields['event'])
        ops.append(EventPatchOperation(fields['track'],fields['index'],
                    fields['action'],fields['expected_event_sha256'],event,
                    fields['insert_order']))
    plan=MidiEventPatch(values['source_sha256'],tuple(ops),
        values['allow_conductor_edits'],values['allow_stateful_controller_edits'],
        values['allow_sysex_edits'],values['expected_output_sha256'])
    if encode_event_patch(plan)!=raw:
        raise MidiFormatError('MIDI event patch must be canonical JSON')
    return plan


def _risk(event:MidiEvent,plan:MidiEventPatch):
    if event.is_eot:raise MidiFormatError('End-of-track event may not be patched')
    if event.is_sysex and not plan.allow_sysex_edits:
        raise MidiWorkstationError('SysEx event patch requires explicit permission')
    if (event.is_tempo or event.is_meter or event.is_key or
            event.status==0xff and event.meta_type in (0x20,0x21,0x54)) and not plan.allow_conductor_edits:
        raise MidiWorkstationError('Conductor event patch requires explicit permission')
    if (event.kind in (0xc,) or event.kind==0xb and event.data[0] in RISKY_CONTROLLERS) and not plan.allow_stateful_controller_edits:
        raise MidiWorkstationError('Stateful channel patch requires explicit permission')


def _valid_performance(midi:MidiFile):
    result=reconstruct_performance(midi,PerformanceSettings(
          same_pitch='reject',unmatched_note_off='reject',
          dangling_note_on='reject',count_zero_duration=True))
    if any(n.key_release<=n.start for n in result.notes):
        raise MidiWorkstationError('MIDI patch creates a zero-duration note')
    return result


@dataclass(frozen=True,slots=True)
class EventPatchReceipt:
    source_sha256:str
    patch_sha256:str
    output_sha256:str
    output_bytes:int
    operations:int
    inserted:int
    removed:int
    replaced:int
    source_notes:int
    output_notes:int
    affected_tracks:tuple[int,...]
    unchanged_tracks:int
    protocol:str='sonumio-semantic-midi-event-patch-receipt-v1'

    def as_dict(self):return {**asdict(self),
         'original_source_modified':False,
         'event_indexes_refer_to_original_revision':True,
         'complete_file_published':False,
         'external_hardware_used':False,
         'trained_model_inference':False}


@dataclass(frozen=True,slots=True)
class EventPatchResult:
    midi:MidiFile
    encoded:bytes
    receipt:EventPatchReceipt

    def __post_init__(self):
        if not isinstance(self.midi,MidiFile) or type(self.encoded) is not bytes:
            raise MidiWorkstationError('Invalid MIDI event patch result')
        if _sha256(self.encoded).hexdigest()!=self.receipt.output_sha256:
            raise MidiIntegrityError('MIDI event patch receipt differs from encoded output')


def apply_event_patch(source:MidiSnapshot,plan:MidiEventPatch)->EventPatchResult:
    if not isinstance(source,MidiSnapshot) or not isinstance(plan,MidiEventPatch):
        raise MidiWorkstationError('Expected source MidiSnapshot and MIDI event patch')
    if source.sha256!=plan.source_sha256:
        raise MidiIntegrityError('Semantic MIDI patch references a stale source SHA256')
    before=_valid_performance(source.midi)
    grouped={i:[] for i in range(len(source.midi.tracks))}
    for op in plan.operations:
        if op.track>=len(source.midi.tracks):
            raise MidiWorkstationError('Patched track does not exist')
        track=source.midi.tracks[op.track]
        length=len(track.events)-1
        if op.index>(length if op.action=='insert' else length-1):
            raise MidiWorkstationError('Patch index is outside source track contents')
        if op.action=='insert':
            _risk(op.event,plan)
            if op.event.tick>track.end:
                raise MidiLimitError('Inserted MIDI event exceeds track end')
        else:
            existing=track.events[op.index]
            if event_sha(existing)!=op.expected_event_sha256:
                raise MidiIntegrityError('Patched original event has changed')
            _risk(existing,plan)
            if op.action=='replace':
                _risk(op.event,plan)
                if op.event.tick>track.end:
                    raise MidiLimitError('Replacement event exceeds track end')
        grouped[op.track].append(op)
    tracks=[]
    for i,track in enumerate(source.midi.tracks):
        original=track.events[:-1]
        additions={}
        touched={}
        for op in grouped[i]:
            if op.action=='insert':
                additions.setdefault(op.index,[]).append(op)
            else:touched[op.index]=op
        rebuilt=[]
        for index in range(len(original)+1):
            for op in sorted(additions.get(index,()),key=lambda x:x.insert_order):
                rebuilt.append(op.event)
            if index==len(original):break
            op=touched.get(index)
            if op is None:rebuilt.append(original[index])
            elif op.action=='replace':rebuilt.append(op.event)
            # For removal, deliberately add no event.
        if len(rebuilt)+1>MAX_EVENTS_PER_TRACK:
            raise MidiLimitError('Event patch destination track exceeds event budget')
        tracks.append(MidiTrack.from_events(tuple(rebuilt),end=track.end))
    output=MidiFile(source.midi.format,source.midi.division,tuple(tracks))
    after=_valid_performance(output)
    encoded=encode_smf(output)
    parsed=parse_smf(encoded)
    if parsed.midi!=output:
        raise MidiIntegrityError('Event patch changes after binary serialization')
    final=_sha256(encoded).hexdigest()
    if plan.expected_output_sha256 is not None and plan.expected_output_sha256!=final:
        raise MidiIntegrityError('MIDI event patch output SHA256 differs from requested digest')
    affected={op.track for op in plan.operations}
    return EventPatchResult(output,encoded,EventPatchReceipt(
        source.sha256,plan.sha256,final,len(encoded),len(plan.operations),
        sum(op.action=='insert' for op in plan.operations),
        sum(op.action=='remove' for op in plan.operations),
        sum(op.action=='replace' for op in plan.operations),
        len(before.notes),len(after.notes),tuple(sorted(affected)),
        len(source.midi.tracks)-len(affected)))


def merge_event_patches(left:MidiEventPatch,right:MidiEventPatch)->MidiEventPatch:
    """Merge independent concurrent edits, rejecting conflicting base selectors.

    The result uses one canonical source identity and does NOT silently apply
    a patch to the output of the other; both patches must share the same base.
    """
    if not isinstance(left,MidiEventPatch) or not isinstance(right,MidiEventPatch):
        raise MidiWorkstationError('Expected two typed event patches')
    if left.source_sha256!=right.source_sha256:
        raise MidiIntegrityError('Cannot merge event patches based on different revisions')
    for name in ('allow_conductor_edits','allow_stateful_controller_edits','allow_sysex_edits'):
        if getattr(left,name)!=getattr(right,name):
            raise MidiWorkstationError('Concurrent patches have incompatible safety policies')
    if left.expected_output_sha256 is not None or right.expected_output_sha256 is not None:
        raise MidiWorkstationError('Merge requires independent patches without fixed output digest')
    touched={(x.track,x.index):x for x in left.operations if x.action!='insert'}
    other={(x.track,x.index):x for x in right.operations if x.action!='insert'}
    if touched.keys()&other.keys():
        raise MidiWorkstationError('Concurrent patches modify the same original MIDI event')
    insertion={(x.track,x.index,x.insert_order) for x in left.operations if x.action=='insert'}
    repeated={(x.track,x.index,x.insert_order) for x in right.operations if x.action=='insert'}
    if insertion&repeated:
        raise MidiWorkstationError('Concurrent patches insert at the same original anchor and order')
    combined=tuple(sorted(left.operations+right.operations,key=lambda x:x.identity))
    return MidiEventPatch(left.source_sha256,combined,
           left.allow_conductor_edits,left.allow_stateful_controller_edits,
           left.allow_sysex_edits)
