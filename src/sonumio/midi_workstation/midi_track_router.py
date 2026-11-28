"""Semantic-safe Standard MIDI File track split and merge.

Converts a single-track SMF-0 into separated SMF-1 conductor/channel tracks,
or combines independent SMF-1 tracks into canonical SMF-0 event order.
Nothing is played or interpreted as a virtual instrument; raw controller,
pitch-bend, channel pressure, meta and SysEx payloads are preserved bytewise
where allowed by explicitly chosen routing policies.

Because same-channel messages in different SMF-1 tracks can depend on file
interleaving order, shared channels are rejected by default. SysEx can carry
stateful device commands and is rejected by default; opt-in merely copies it
into the conductor, never executes it or calls an external device.
"""
from __future__ import annotations

from collections import Counter,defaultdict
from dataclasses import asdict,dataclass
from hashlib import sha256 as _sha256

from .contracts import (
    MAX_EVENTS,MAX_EVENTS_PER_TRACK,MAX_TRACKS,MidiFormatError,
    MidiIntegrityError,MidiLimitError,MidiWorkstationError,assert_keys,
    canonical_json,integer,parse_json,sha256,
)
from .model import MidiEvent,MidiFile,MidiSnapshot,MidiTrack
from .performance import PerformanceSettings,reconstruct_performance
from .smf import encode_smf,parse_smf
from .tempo import TempoMap,MeterMap

PROTOCOL='sonumio-midi-track-routing-plan-v1'
MAX_ROUTING_PLAN_BYTES=8192
MAX_ROUTING_MESSAGES=100000


@dataclass(frozen=True,slots=True)
class TrackRoutePlan:
    source_sha256:str
    action:str
    allow_sysex:bool=False
    allow_shared_channels:bool=False
    require_single_conductor:bool=True
    expected_output_sha256:str|None=None

    def __post_init__(self):
        sha256(self.source_sha256,'track routing source digest')
        if self.action not in ('split_format0','merge_format1'):
            raise MidiWorkstationError('Track route requires an explicit MIDI format operation')
        for option in ('allow_sysex','allow_shared_channels','require_single_conductor'):
            if type(getattr(self,option)) is not bool:
                raise MidiWorkstationError('Track routing policies must be boolean')
        if self.expected_output_sha256 is not None:
            sha256(self.expected_output_sha256,'routing expected output digest')

    def as_dict(self):return {'protocol':PROTOCOL,
        'source_sha256':self.source_sha256,'action':self.action,
        'allow_sysex':self.allow_sysex,
        'allow_shared_channels':self.allow_shared_channels,
        'require_single_conductor':self.require_single_conductor,
        'expected_output_sha256':self.expected_output_sha256}

    @property
    def sha256(self):return _sha256(encode_track_route_plan(self)).hexdigest()


def encode_track_route_plan(plan:TrackRoutePlan)->bytes:
    if not isinstance(plan,TrackRoutePlan):
        raise MidiWorkstationError('Expected TrackRoutePlan')
    return canonical_json(plan.as_dict(),limit=MAX_ROUTING_PLAN_BYTES)


def decode_track_route_plan(raw:bytes)->TrackRoutePlan:
    obj=parse_json(raw,limit=MAX_ROUTING_PLAN_BYTES)
    values=assert_keys(obj,{'protocol','source_sha256','action','allow_sysex',
                  'allow_shared_channels','require_single_conductor',
                  'expected_output_sha256'},context='MIDI track route plan')
    if values['protocol']!=PROTOCOL:
        raise MidiFormatError('Unsupported MIDI track route protocol')
    result=TrackRoutePlan(values['source_sha256'],values['action'],
          values['allow_sysex'],values['allow_shared_channels'],
          values['require_single_conductor'],values['expected_output_sha256'])
    if encode_track_route_plan(result)!=raw:
        raise MidiFormatError('Track routing plan requires canonical JSON')
    return result


@dataclass(frozen=True,slots=True)
class RouteReport:
    source_sha256:str
    plan_sha256:str
    output_sha256:str
    output_bytes:int
    operation:str
    original_format:int
    resulting_format:int
    original_tracks:int
    resulting_tracks:int
    channel_routes:tuple[tuple[int,int],...]
    metadata_events:int
    sysex_events:int
    channel_messages:int
    matched_notes:int
    shared_channel_track_count:int
    cross_track_order_may_change:bool
    source_track_boundaries_preserved:bool
    protocol:str='sonumio-midi-format-route-receipt-v1'

    def as_dict(self):
        return {**asdict(self),'source_modified':False,
          'all_event_payloads_preserved':True,
          'sysex_executed':False,'hardware_accessed':False,
          'model_inference':False,
          'cross_track_order_explicitly_reviewed':not self.cross_track_order_may_change}


@dataclass(frozen=True,slots=True)
class RouteResult:
    midi:MidiFile
    encoded:bytes
    receipt:RouteReport

    def __post_init__(self):
        if not isinstance(self.midi,MidiFile) or type(self.encoded) is not bytes:
            raise MidiWorkstationError('Invalid routed MIDI artifact')
        if _sha256(self.encoded).hexdigest()!=self.receipt.output_sha256:
            raise MidiIntegrityError('Routed MIDI bytes do not match reported SHA256')


def _payload_counter(midi:MidiFile):
    return Counter((e.tick,e.status,e.meta_type,e.data)
                   for track in midi.tracks for e in track.events if not e.is_eot)


def _note_fingerprint(midi:MidiFile):
    performance=reconstruct_performance(midi,PerformanceSettings(
        same_pitch='reject',dangling_note_on='reject',
        unmatched_note_off='reject',isolate_tracks=midi.format!=0))
    return sorted((n.channel,n.pitch,n.velocity,n.release_velocity,
                    n.start,n.key_release,n.sound_stop)
                  for n in performance.notes)


def _channels_per_track(midi:MidiFile):
    ownership=defaultdict(set)
    routes=set()
    for track_index,track in enumerate(midi.tracks):
        for event in track.events:
            if not event.is_channel:continue
            ownership[event.channel_number].add(track_index)
            routes.add((track_index,event.channel_number))
    shared={ch:owners for ch,owners in ownership.items() if len(owners)>1}
    return tuple(sorted(routes)),shared


def _validate_shared_metadata(midi:MidiFile,*,single_conductor:bool):
    # A duplicate tempo/meter value at exactly one tick is allowed, but
    # contradicting events at one tick must always fail closed.
    TempoMap.from_midi(midi)
    if not midi.division.smpte:
        MeterMap.from_midi(midi)
    if single_conductor and midi.format==1:
        conductor_tracks={i for i,track in enumerate(midi.tracks)
             if any(e.is_tempo or e.is_meter or e.is_key for e in track.events)}
        if len(conductor_tracks)>1:
            raise MidiWorkstationError('Conductor metadata must belong to one track')


def route_midi_tracks(source:MidiSnapshot,plan:TrackRoutePlan)->RouteResult:
    if not isinstance(source,MidiSnapshot) or not isinstance(plan,TrackRoutePlan):
        raise MidiWorkstationError('Expected verified MIDI and typed routing plan')
    if source.sha256!=plan.source_sha256:
        raise MidiIntegrityError('MIDI routing source digest mismatch')
    original=source.midi
    if original.format==2:
        raise MidiWorkstationError('Format-2 tracks are independent sequences; routing is unsupported')
    if (plan.action=='split_format0' and original.format!=0 or
            plan.action=='merge_format1' and original.format!=1):
        raise MidiWorkstationError('Routing action does not match source MIDI format')
    count=sum(len(t.events) for t in original.tracks)
    if count>MAX_ROUTING_MESSAGES:
        raise MidiLimitError('MIDI routing exceeds explicit event budget')
    _validate_shared_metadata(original,single_conductor=plan.require_single_conductor)
    routes,shared=_channels_per_track(original)
    if shared and not plan.allow_shared_channels:
        raise MidiWorkstationError('Shared MIDI channels on multiple tracks require explicit permission')
    sysex=sum(e.is_sysex for e in original.events)
    if sysex and not plan.allow_sysex:
        raise MidiWorkstationError('SysEx routing requires explicit allow_sysex')
    before_notes=_note_fingerprint(original)
    if plan.action=='split_format0':
        track=original.tracks[0]
        nonchannel=[e for e in track.events[:-1] if not e.is_channel]
        converted=[MidiTrack.from_events(tuple(nonchannel),end=track.end)]
        channels=sorted({e.channel_number for e in track.events if e.is_channel})
        if len(channels)+1>MAX_TRACKS:
            raise MidiLimitError('MIDI track split exceeds format-1 track bound')
        for channel in channels:
            messages=tuple(e for e in track.events if e.channel_number==channel)
            converted.append(MidiTrack.from_events(messages,end=track.end))
        new=MidiFile(1,original.division,tuple(converted))
    else:
        ordered=[]
        for track_index,track in enumerate(original.tracks):
            for sequence,event in enumerate(track.events[:-1]):
                ordered.append((event.tick,track_index,sequence,event))
        ordered.sort(key=lambda item:item[:3])
        if len(ordered)+1>MAX_EVENTS_PER_TRACK:
            raise MidiLimitError('Track merge exceeds bounded format-0 message count')
        merged=MidiTrack.from_events(tuple(x[3] for x in ordered),end=original.end)
        new=MidiFile(0,original.division,(merged,))
    if _payload_counter(original)!=_payload_counter(new):
        raise MidiIntegrityError('Routing dropped or rewrote an original MIDI event payload')
    after_notes=_note_fingerprint(new)
    if before_notes!=after_notes:
        raise MidiIntegrityError('Routing changed note duration, ordering or controller semantics')
    encoded=encode_smf(new)
    parsed=parse_smf(encoded)
    if parsed.midi!=new:
        raise MidiIntegrityError('Routing changed binary MIDI events during roundtrip')
    digest=_sha256(encoded).hexdigest()
    if plan.expected_output_sha256 is not None and plan.expected_output_sha256!=digest:
        raise MidiIntegrityError('Routed MIDI SHA256 differs from pinned output')
    target_routes,_=_channels_per_track(new)
    receipt=RouteReport(source.sha256,plan.sha256,digest,len(encoded),
        plan.action,original.format,new.format,len(original.tracks),len(new.tracks),
        target_routes,sum(e.status==0xff and not e.is_eot for e in new.events),
        sysex,sum(e.is_channel for e in new.events),len(after_notes),len(shared),
        bool(shared and plan.allow_shared_channels),
        plan.action!='merge_format1')
    return RouteResult(new,encoded,receipt)
