"""Source-bound, paginated MIDI event and note timeline search.

The index is in-memory and read-only. It never sends SysEx to hardware,
executes embedded text, or follows filesystem links. Search results expose
channel data, but meta/SysEx payloads only as a digest and length by default.
A cursor is a transparent SHA-bound offset, not an authorization token;
source bytes and the complete query filter are included in its checksum.

Format-2 files are collections of independent songs: every multi-sequence
search must select one track rather than merge unrelated clocks silently.
"""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import asdict, dataclass
from hashlib import sha256 as _sha256
import base64

from .contracts import (
    MAX_EVENTS, MAX_TICK, MidiFormatError, MidiIntegrityError,
    MidiLimitError, MidiWorkstationError, assert_keys, canonical_json,
    integer, parse_json, sha256,
)
from .model import MidiEvent, MidiSnapshot
from .performance import PerformanceSettings, reconstruct_performance
from .tempo import TempoMap

PROTOCOL='sonumio-midi-source-bound-timeline-v1'
MAX_PAGE_SIZE=256
MAX_CURSOR_BYTES=512
MAX_NOTE_INDEX=60_000
KIND_NAMES=frozenset(('note_on','note_off','controller','program',
                      'pitch_bend','channel_pressure','poly_pressure',
                      'meta','sysex'))


def _kind(event:MidiEvent)->str:
    if event.is_note_on:return 'note_on'
    if event.is_note_off:return 'note_off'
    if event.is_sysex:return 'sysex'
    if event.status==0xff:return 'meta'
    return {0xB:'controller',0xC:'program',0xE:'pitch_bend',
            0xD:'channel_pressure',0xA:'poly_pressure'}[event.kind]


@dataclass(frozen=True,slots=True)
class TimelineEvent:
    tick:int
    track:int
    ordinal:int
    kind:str
    status:int
    channel:int|None
    pitch:int|None
    payload_hex:str|None
    payload_sha256:str|None
    payload_bytes:int
    meta_type:int|None

    def __post_init__(self):
        integer(self.tick,'event position',0,MAX_TICK)
        integer(self.track,'event source track',0,63)
        integer(self.ordinal,'event source index',0,MAX_EVENTS)
        if self.kind not in KIND_NAMES:raise MidiFormatError('Unknown timeline event category')
        integer(self.payload_bytes,'event payload length',0,256*1024)
        if self.payload_hex is not None and len(self.payload_hex)//2 !=self.payload_bytes:
            raise MidiFormatError('Visible timeline payload differs from length')
        if self.payload_sha256 is not None:sha256(self.payload_sha256)

    def as_dict(self):
        return asdict(self)


@dataclass(frozen=True,slots=True)
class MidiTimelineQuery:
    start_tick:int=0
    stop_tick:int=MAX_TICK
    track:int|None=None
    channel:int|None=None
    kinds:tuple[str,...]=()
    minimum_pitch:int=0
    maximum_pitch:int=127
    controller_number:int|None=None
    include_end_marker:bool=False
    include_opaque_payload:bool=False
    page_size:int=100

    def __post_init__(self):
        integer(self.start_tick,'timeline start tick',0,MAX_TICK)
        integer(self.stop_tick,'timeline stop tick',1,MAX_TICK)
        if self.stop_tick<=self.start_tick:
            raise MidiWorkstationError('Timeline query requires a positive half-open range')
        if self.track is not None:integer(self.track,'timeline track',0,63)
        if self.channel is not None:integer(self.channel,'timeline channel',0,15)
        if (type(self.kinds) is not tuple or len(self.kinds)>len(KIND_NAMES)
                or self.kinds!=tuple(sorted(set(self.kinds)))
                or any(x not in KIND_NAMES for x in self.kinds)):
            raise MidiWorkstationError('MIDI event category filter must be unique sorted types')
        integer(self.minimum_pitch,'timeline minimum pitch',0,127)
        integer(self.maximum_pitch,'timeline maximum pitch',self.minimum_pitch,127)
        if self.controller_number is not None:
            integer(self.controller_number,'MIDI controller filter',0,127)
        for key in ('include_end_marker','include_opaque_payload'):
            if type(getattr(self,key)) is not bool:
                raise MidiWorkstationError(key+' must be bool')
        integer(self.page_size,'timeline page size',1,MAX_PAGE_SIZE)

    def as_dict(self):return asdict(self)

    @property
    def fingerprint(self):
        return _sha256(canonical_json(self.as_dict())).hexdigest()


@dataclass(frozen=True,slots=True)
class MidiTimelinePage:
    source_sha256:str
    query_sha256:str
    total:int
    offset:int
    limit:int
    next_cursor:str|None
    entries:tuple[TimelineEvent,...]
    protocol:str=PROTOCOL

    def as_dict(self):
        return {**asdict(self), 'entries':[e.as_dict() for e in self.entries],
                'source_modified':False,'remote_publication':False,
                'opaque_binary_executed':False,'trained_model_inference':False}


@dataclass(frozen=True,slots=True)
class NoteTimelineQuery:
    start_tick:int=0
    stop_tick:int=MAX_TICK
    track:int|None=None
    channel:int|None=None
    minimum_pitch:int=0
    maximum_pitch:int=127
    note_overlap:bool=True
    include_sustain:bool=True
    page_size:int=100

    def __post_init__(self):
        integer(self.start_tick,'note timeline start',0,MAX_TICK)
        integer(self.stop_tick,'note timeline stop',1,MAX_TICK)
        if self.stop_tick<=self.start_tick:raise MidiWorkstationError('Note window is empty')
        if self.track is not None:integer(self.track,'note source track',0,63)
        if self.channel is not None:integer(self.channel,'note source channel',0,15)
        integer(self.minimum_pitch,'minimum note pitch',0,127)
        integer(self.maximum_pitch,'maximum note pitch',self.minimum_pitch,127)
        for key in ('note_overlap','include_sustain'):
            if type(getattr(self,key)) is not bool:
                raise MidiWorkstationError(key+' must be bool')
        integer(self.page_size,'note page size',1,MAX_PAGE_SIZE)

    def as_dict(self):return asdict(self)

    @property
    def fingerprint(self):return _sha256(canonical_json(self.as_dict())).hexdigest()


@dataclass(frozen=True,slots=True)
class IndexedNote:
    track:int
    channel:int
    pitch:int
    velocity:int
    start_tick:int
    release_tick:int
    sound_stop_tick:int
    release_velocity:int
    program:int
    sustained:bool
    onset_microseconds_numerator:int
    onset_microseconds_denominator:int
    release_microseconds_numerator:int
    release_microseconds_denominator:int

    def as_dict(self):return asdict(self)


@dataclass(frozen=True,slots=True)
class MidiNotePage:
    source_sha256:str
    query_sha256:str
    total:int
    offset:int
    limit:int
    next_cursor:str|None
    entries:tuple[IndexedNote,...]
    protocol:str='sonumio-midi-source-bound-note-timeline-v1'

    def as_dict(self):
        return {**asdict(self),'entries':[x.as_dict() for x in self.entries],
                'source_modified':False,'note_reconstruction_exact':False,
                'audio_rendered':False,'model_inference':False}


def _encode_cursor(source_sha:str,query_sha:str,offset:int,kind:str):
    row={'protocol':PROTOCOL,'kind':kind,'source_sha256':source_sha,
         'query_sha256':query_sha,'offset':offset}
    raw=canonical_json(row,limit=MAX_CURSOR_BYTES)
    return base64.urlsafe_b64encode(raw).decode('ascii').rstrip('=')


def _decode_cursor(value:str,source_sha:str,query_sha:str,kind:str):
    if type(value) is not str or not 1<=len(value)<=4*MAX_CURSOR_BYTES:
        raise MidiFormatError('Invalid MIDI timeline cursor')
    if any(c not in 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_' for c in value):
        raise MidiFormatError('Timeline cursor must use URL-safe Base64')
    try:
        raw=base64.urlsafe_b64decode(value+'='*((-len(value))%4))
        row=parse_json(raw,limit=MAX_CURSOR_BYTES)
        data=assert_keys(row,{'protocol','kind','source_sha256','query_sha256','offset'},context='timeline cursor')
    except (ValueError,UnicodeError,OverflowError) as exc:
        raise MidiFormatError('Malformed MIDI timeline cursor') from exc
    if (data['protocol']!=PROTOCOL or data['kind']!=kind
            or data['source_sha256']!=source_sha or data['query_sha256']!=query_sha):
        raise MidiIntegrityError('Timeline cursor belongs to another source or filter')
    offset=integer(data['offset'],'timeline cursor offset',0,MAX_EVENTS)
    if _encode_cursor(source_sha,query_sha,offset,kind)!=value:
        raise MidiFormatError('Timeline cursor must be canonical')
    return offset


def _safe_event(event:MidiEvent,track:int,ordinal:int,opaque:bool):
    kind=_kind(event)
    is_opaque=event.is_sysex or event.status==0xff
    payload=event.data
    reveal=(not is_opaque or opaque)
    pitch=(event.data[0] if event.kind in (0x8,0x9,0xA) else None)
    return TimelineEvent(event.tick,track,ordinal,kind,event.status,
                         event.channel_number,pitch,payload.hex() if reveal else None,
                         _sha256(payload).hexdigest() if is_opaque else None,
                         len(payload),event.meta_type)


class MidiTimelineIndex:
    """Read-only bounded sorted event lookup with optional note reconstruction."""

    def __init__(self,snapshot:MidiSnapshot):
        if not isinstance(snapshot,MidiSnapshot):
            raise MidiWorkstationError('Timeline index requires a verified MIDI snapshot')
        self.source=snapshot
        staged=[]
        for track,stream in enumerate(snapshot.midi.tracks):
            staged.extend((e.tick,track,index,e) for index,e in enumerate(stream.events))
        if len(staged)>MAX_EVENTS:raise MidiLimitError('MIDI event index exceeds capacity')
        staged.sort(key=lambda x:(x[0],x[1],x[2]))
        self._events=tuple(staged)
        self._ticks=tuple(x[0] for x in staged)

    @property
    def source_sha256(self):return self.source.sha256

    @property
    def events(self):return len(self._events)

    def _selected(self,track):
        if track is not None and track>=len(self.source.midi.tracks):
            raise MidiWorkstationError('Selected MIDI timeline track does not exist')
        if self.source.midi.format==2 and track is None:
            raise MidiWorkstationError('Format-2 event query requires an explicit track')

    def query_events(self,options:MidiTimelineQuery=MidiTimelineQuery(),*,
                     cursor:str|None=None)->MidiTimelinePage:
        if not isinstance(options,MidiTimelineQuery):
            raise MidiWorkstationError('Event query needs typed filter')
        self._selected(options.track)
        begin=bisect_left(self._ticks,options.start_tick)
        end=bisect_left(self._ticks,options.stop_tick)
        matched=[]
        for tick,track,index,event in self._events[begin:end]:
            if options.track is not None and track!=options.track:continue
            if not options.include_end_marker and event.is_eot:continue
            if options.channel is not None and event.channel_number!=options.channel:continue
            kind=_kind(event)
            if options.kinds and kind not in options.kinds:continue
            pitch=event.data[0] if event.kind in (0x8,0x9,0xA) else None
            if pitch is not None and not options.minimum_pitch<=pitch<=options.maximum_pitch:continue
            if options.controller_number is not None:
                if event.kind!=0xB or event.data[0]!=options.controller_number:continue
            matched.append((track,index,event))
        if len(matched)>MAX_EVENTS:raise MidiLimitError('Event page candidate budget exhausted')
        offset=0 if cursor is None else _decode_cursor(cursor,self.source.sha256,
                                                options.fingerprint,'events')
        if offset>len(matched):raise MidiIntegrityError('Timeline offset exceeds result count')
        batch=matched[offset:offset+options.page_size]
        next_offset=offset+len(batch)
        next_cursor=(_encode_cursor(self.source.sha256,options.fingerprint,next_offset,'events')
                     if next_offset<len(matched) else None)
        return MidiTimelinePage(self.source.sha256,options.fingerprint,len(matched),
                                offset,options.page_size,next_cursor,
                                tuple(_safe_event(e,t,i,options.include_opaque_payload)
                                      for t,i,e in batch))

    def query_notes(self,options:NoteTimelineQuery=NoteTimelineQuery(),*,
                    cursor:str|None=None)->MidiNotePage:
        if not isinstance(options,NoteTimelineQuery):
            raise MidiWorkstationError('Note query needs typed filter')
        self._selected(options.track)
        performance=reconstruct_performance(self.source.midi,PerformanceSettings(
            isolate_tracks=True,unmatched_note_off='reject',dangling_note_on='reject'))
        notes=[]
        clocks={}
        for note in performance.notes:
            if options.track is not None and note.track!=options.track:continue
            if options.channel is not None and note.channel!=options.channel:continue
            if not options.minimum_pitch<=note.pitch<=options.maximum_pitch:continue
            stop=note.sound_stop if options.include_sustain else note.key_release
            if options.note_overlap:
                if not (note.start<options.stop_tick and stop>options.start_tick):continue
            else:
                if not options.start_tick<=note.start<options.stop_tick:continue
            if note.track not in clocks:
                clocks[note.track]=TempoMap.from_midi(self.source.midi,
                    track=note.track if self.source.midi.format==2 else None)
            tempo=clocks[note.track]
            onset=tempo.tick_to_microseconds(note.start)
            released=tempo.tick_to_microseconds(stop)
            notes.append(IndexedNote(note.track,note.channel,note.pitch,note.velocity,
                  note.start,note.key_release,note.sound_stop,note.release_velocity,
                  note.program,note.sustained,onset.numerator,onset.denominator,
                  released.numerator,released.denominator))
            if len(notes)>MAX_NOTE_INDEX:
                raise MidiLimitError('MIDI note query exceeds absolute budget')
        notes.sort(key=lambda n:(n.start_tick,n.track,n.channel,n.pitch,
                                 n.release_tick,n.velocity))
        offset=0 if cursor is None else _decode_cursor(cursor,self.source.sha256,
                                                options.fingerprint,'notes')
        if offset>len(notes):raise MidiIntegrityError('Note timeline offset exceeds result count')
        batch=notes[offset:offset+options.page_size]
        next_offset=offset+len(batch)
        return MidiNotePage(self.source.sha256,options.fingerprint,len(notes),
            offset,options.page_size,
            _encode_cursor(self.source.sha256,options.fingerprint,next_offset,'notes')
            if next_offset<len(notes) else None,tuple(batch))

    def summary(self,*,track:int|None=None):
        self._selected(track)
        counters={name:0 for name in sorted(KIND_NAMES)}
        channels=set()
        ticks=[]
        pitches=[]
        selected=0
        for tick,t,_,event in self._events:
            if track is not None and t!=track:continue
            counters[_kind(event)]+=1
            selected+=1
            ticks.append(tick)
            if event.channel_number is not None:channels.add(event.channel_number)
            if event.is_note_on:pitches.append(event.data[0])
        return {'protocol':'sonumio-midi-timeline-index-summary-v1',
                'source_sha256':self.source.sha256,
                'midi_format':self.source.midi.format,
                'selected_track':track,
                'events':selected,'counts':counters,
                'channels':sorted(channels),
                'first_tick':min(ticks) if ticks else None,
                'last_tick':max(ticks) if ticks else None,
                'pitch_min':min(pitches) if pitches else None,
                'pitch_max':max(pitches) if pitches else None,
                'source_unchanged':True,'audio_rendered':False,
                'opaque_binary_executed':False,'model_inference':False}
