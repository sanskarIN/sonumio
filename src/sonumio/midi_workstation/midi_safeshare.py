"""Privacy-preserving MIDI sharing without hidden performance modifications.

MIDI files can carry lyrics, copyright notices, track labels, cue names,
instrument names, opaque proprietary meta events, device ports, and SysEx.
This tool removes *declared* disclosure classes but refuses to silently
rewrite performance-affecting events. It never interprets SysEx or turns
redaction into a claim of copyright clearance or anonymity.

The transformation is pure and validates a complete canonical SMF roundtrip
before any caller may publish a new artifact. Audit receipts carry hashes and
counts, not original private text or opaque payloads.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from hashlib import sha256 as _sha256

from .contracts import MidiIntegrityError,MidiLimitError,MidiWorkstationError,integer
from .model import MidiEvent,MidiFile,MidiSnapshot,MidiTrack
from .smf import encode_smf,parse_smf

PROTOCOL='sonumio-midi-safe-share-v1'
TEXT_META=frozenset(range(1,10))
PERFORMANCE_META=frozenset((0x2f,0x51,0x58,0x59))
ROUTING_META=frozenset((0x20,0x21,0x54))
MAX_SAFESHARE_EVENTS=48000


@dataclass(frozen=True,slots=True)
class SafeSharePolicy:
    keep_track_names:bool=False
    keep_markers:bool=False
    keep_lyrics:bool=False
    keep_copyright:bool=False
    allow_remove_sysex:bool=False
    allow_remove_device_routing:bool=False
    allow_remove_other_meta:bool=False
    maximum_removed_events:int=8192

    def __post_init__(self):
        for name in ('keep_track_names','keep_markers','keep_lyrics',
                     'keep_copyright','allow_remove_sysex',
                     'allow_remove_device_routing','allow_remove_other_meta'):
            if type(getattr(self,name)) is not bool:
                raise MidiWorkstationError('MIDI privacy options must be exact booleans')
        integer(self.maximum_removed_events,'safe-share removal budget',1,MAX_SAFESHARE_EVENTS)


@dataclass(frozen=True,slots=True)
class SafeShareReceipt:
    source_sha256:str
    output_sha256:str
    removed_text:int
    removed_lyrics:int
    removed_markers:int
    removed_copyright:int
    removed_sysex:int
    removed_device_routing:int
    removed_other_meta:int
    output_events:int
    output_bytes:int
    tracks:int
    channel_events_preserved:int
    conductor_events_preserved:int
    track_end_ticks_preserved:bool
    protocol:str=PROTOCOL

    @property
    def removed(self):
        return (self.removed_text+self.removed_lyrics+self.removed_markers+
                self.removed_copyright+self.removed_sysex+
                self.removed_device_routing+self.removed_other_meta)

    def as_dict(self):
        return {**asdict(self),
            'total_removed':self.removed,
            'original_midi_modified':False,
            'privacy_guaranteed':False,
            'copyright_permission_guaranteed':False,
            'performance_fidelity_guaranteed_for_removed_sysex':False,
            'channel_event_stream_preserved':True,
            'musical_clock_preserved':True,
            'external_hardware_used':False,'model_inference':False}


@dataclass(frozen=True,slots=True)
class SafeShareResult:
    midi:MidiFile
    encoded:bytes
    receipt:SafeShareReceipt

    def __post_init__(self):
        if (not isinstance(self.midi,MidiFile) or type(self.encoded) is not bytes
                or not isinstance(self.receipt,SafeShareReceipt)):
            raise MidiWorkstationError('Invalid immutable safe-share result')
        if _sha256(self.encoded).hexdigest()!=self.receipt.output_sha256:
            raise MidiIntegrityError('Safe-share output differs from pinned digest')


def _classification(event:MidiEvent,policy:SafeSharePolicy):
    if event.is_channel:return None
    if event.is_sysex:
        if not policy.allow_remove_sysex:
            raise MidiWorkstationError('Opaque SysEx needs explicit opt-in removal')
        return 'removed_sysex'
    kind=event.meta_type
    if kind in PERFORMANCE_META:return None
    if kind in TEXT_META:
        if kind==3 and policy.keep_track_names:return None
        if kind==2:
            return None if policy.keep_copyright else 'removed_copyright'
        if kind==5:
            return None if policy.keep_lyrics else 'removed_lyrics'
        if kind in (6,7):
            return None if policy.keep_markers else 'removed_markers'
        return 'removed_text'
    if kind in ROUTING_META:
        if not policy.allow_remove_device_routing:
            raise MidiWorkstationError('Routing-sensitive meta requires explicit opt-in removal')
        return 'removed_device_routing'
    if not policy.allow_remove_other_meta:
        raise MidiWorkstationError('Unknown MIDI meta requires explicit opt-in removal')
    return 'removed_other_meta'


def _events(midi:MidiFile,filter_):
    return tuple(e for track in midi.tracks for e in track.events if filter_(e))


def safe_share_midi(source:MidiSnapshot,
                    policy:SafeSharePolicy=SafeSharePolicy())->SafeShareResult:
    if not isinstance(source,MidiSnapshot) or not isinstance(policy,SafeSharePolicy):
        raise MidiWorkstationError('Expected a bounded verified MIDI source and safe-share policy')
    midi=source.midi
    total=sum(len(track.events) for track in midi.tracks)
    if total>MAX_SAFESHARE_EVENTS:
        raise MidiLimitError('MIDI source exceeds safe-share event budget')
    removed={name:0 for name in (
        'removed_text','removed_lyrics','removed_markers','removed_copyright',
        'removed_sysex','removed_device_routing','removed_other_meta')}
    generated=[]
    for track in midi.tracks:
        kept=[]
        for event in track.events[:-1]:
            kind=_classification(event,policy)
            if kind is None:
                kept.append(event)
            else:
                removed[kind]+=1
                if sum(removed.values())>policy.maximum_removed_events:
                    raise MidiLimitError('MIDI safe-share exceeds declared removal budget')
        generated.append(MidiTrack.from_events(tuple(kept),end=track.end))
    result=MidiFile(midi.format,midi.division,tuple(generated))
    if _events(midi,lambda x:x.is_channel)!=_events(result,lambda x:x.is_channel):
        raise MidiIntegrityError('MIDI privacy redaction changed channel messages')
    if _events(midi,lambda x:x.is_tempo or x.is_meter or x.is_key)!=_events(
            result,lambda x:x.is_tempo or x.is_meter or x.is_key):
        raise MidiIntegrityError('MIDI privacy redaction changed musical clock')
    if tuple(t.end for t in midi.tracks)!=tuple(t.end for t in result.tracks):
        raise MidiIntegrityError('MIDI privacy redaction changed score duration')
    raw=encode_smf(result)
    if parse_smf(raw).midi!=result:
        raise MidiIntegrityError('MIDI privacy redaction failed binary roundtrip')
    return SafeShareResult(result,raw,SafeShareReceipt(
        source.sha256,_sha256(raw).hexdigest(),
        *(removed[name] for name in (
          'removed_text','removed_lyrics','removed_markers',
          'removed_copyright','removed_sysex','removed_device_routing',
          'removed_other_meta')),
        sum(len(t.events) for t in result.tracks),len(raw),len(result.tracks),
        len(_events(result,lambda x:x.is_channel)),
        len(_events(result,lambda x:x.is_tempo or x.is_meter or x.is_key)),
        True,
    ))
