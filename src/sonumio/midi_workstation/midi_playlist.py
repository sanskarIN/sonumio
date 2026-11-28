"""Atomic multi-clip MIDI arrangement compilation from original source clips.

Each clip owns an exact SHA256 digest, an independent source MIDI identity,
and a fully explicit destination track/channel/position. The playlist itself
is pinned to one unmodified target MIDI. Its steps run in one in-memory
transaction; no output becomes visible until every clip has passed overlap,
controller ownership, event-budget and encode/decode integrity checks.

Playlist steps use non-destructive *overdub* semantics by design. Replacing
existing notes is available in the lower-level clip editor only and should
be an independently reviewed action. Steps are sorted by source-independent
destination routing and time, so a canonical playlist has stable receipts.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256 as _sha256

from .contracts import (
    MAX_MIDI_BYTES,MAX_TICK,MidiFormatError,MidiIntegrityError,MidiLimitError,
    MidiWorkstationError,assert_keys,canonical_json,integer,parse_json,sha256,
)
from .model import MidiFile,MidiSnapshot
from .midi_regions import (
    MAX_CLIP_BYTES,MidiRegion,MidiRegionPasteOptions,
    encode_region,decode_region,paste_midi_region,
)
from .smf import encode_smf,parse_smf

PROTOCOL='sonumio-original-source-pinned-midi-playlist-v1'
MAX_PLAYLIST_BYTES=2*1024*1024
MAX_PLACEMENTS=128
MAX_PLAYLIST_NOTES=24_000
MAX_PLAYLIST_CONTROLS=32_000


@dataclass(frozen=True,slots=True)
class MidiPlaylistPlacement:
    clip_sha256:str
    clip_bytes:bytes
    track:int
    channel:int
    tick:int
    repeats:int=1
    transpose:int=0
    velocity_percent:int=100
    clip_velocity:bool=False

    def __post_init__(self):
        sha256(self.clip_sha256,'playlist source clip digest')
        if type(self.clip_bytes) is not bytes or not 1<=len(self.clip_bytes)<=MAX_CLIP_BYTES:
            raise MidiLimitError('Playlist embedded source clip exceeds byte budget')
        if _sha256(self.clip_bytes).hexdigest()!=self.clip_sha256:
            raise MidiIntegrityError('Playlist clip bytes differ from pinned source digest')
        clip=decode_region(self.clip_bytes)
        MidiRegionPasteOptions(clip.source_sha256,self.track,self.channel,
             self.tick,self.repeats,self.transpose,self.velocity_percent,
             'overdub',self.clip_velocity)
        if self.tick+clip.duration*self.repeats>MAX_TICK:
            raise MidiLimitError('Playlist clip extends beyond MIDI absolute tick limit')

    @property
    def clip(self)->MidiRegion:
        return decode_region(self.clip_bytes)

    @property
    def end_tick(self):return self.tick+self.clip.duration*self.repeats

    @property
    def note_count(self):return len(self.clip.notes)*self.repeats

    @property
    def control_count(self):return len(self.clip.controls)*self.repeats

    @property
    def order_key(self):
        return (self.tick,self.track,self.channel,self.clip_sha256)

    def as_dict(self):
        return {'clip_sha256':self.clip_sha256,
                'clip_hex':self.clip_bytes.hex(),
                'track':self.track,'channel':self.channel,
                'tick':self.tick,'repeats':self.repeats,
                'transpose':self.transpose,
                'velocity_percent':self.velocity_percent,
                'clip_velocity':self.clip_velocity}


@dataclass(frozen=True,slots=True)
class MidiPlaylist:
    target_midi_sha256:str
    placements:tuple[MidiPlaylistPlacement,...]
    expected_output_sha256:str|None=None

    def __post_init__(self):
        sha256(self.target_midi_sha256,'playlist target MIDI revision')
        if (type(self.placements) is not tuple
                or not 1<=len(self.placements)<=MAX_PLACEMENTS
                or any(not isinstance(p,MidiPlaylistPlacement) for p in self.placements)):
            raise MidiWorkstationError('Playlist requires 1..128 typed clip placements')
        keys=[p.order_key for p in self.placements]
        if keys!=sorted(set(keys)):
            raise MidiFormatError('MIDI playlist placements must be sorted and unique')
        if sum(p.note_count for p in self.placements)>MAX_PLAYLIST_NOTES:
            raise MidiLimitError('MIDI playlist exceeds total note budget')
        if sum(p.control_count for p in self.placements)>MAX_PLAYLIST_CONTROLS:
            raise MidiLimitError('MIDI playlist exceeds total controller budget')
        if self.expected_output_sha256 is not None:
            sha256(self.expected_output_sha256,'expected playlist output SHA256')

    def as_dict(self):
        return {'protocol':PROTOCOL,
                'target_midi_sha256':self.target_midi_sha256,
                'placements':[p.as_dict() for p in self.placements],
                'expected_output_sha256':self.expected_output_sha256}

    @property
    def sha256(self):return _sha256(encode_playlist(self)).hexdigest()


def encode_playlist(plan:MidiPlaylist)->bytes:
    if not isinstance(plan,MidiPlaylist):
        raise MidiWorkstationError('Expected typed MIDI playlist')
    return canonical_json(plan.as_dict(),limit=MAX_PLAYLIST_BYTES)


def decode_playlist(raw:bytes,*,require_canonical=True)->MidiPlaylist:
    body=parse_json(raw,limit=MAX_PLAYLIST_BYTES)
    attrs=assert_keys(body,{'protocol','target_midi_sha256','placements',
                            'expected_output_sha256'},context='MIDI playlist')
    if attrs['protocol']!=PROTOCOL:raise MidiFormatError('Unknown MIDI playlist schema')
    rows=attrs['placements']
    if type(rows) is not list or not 1<=len(rows)<=MAX_PLACEMENTS:
        raise MidiFormatError('Playlist clip placement array exceeds size budget')
    parsed=[]
    for row in rows:
        item=assert_keys(row,{'clip_sha256','clip_hex','track','channel','tick',
                              'repeats','transpose','velocity_percent','clip_velocity'},
                         context='MIDI playlist clip placement')
        hx=item['clip_hex']
        if (type(hx) is not str or not 2<=len(hx)<=MAX_CLIP_BYTES*2
                or len(hx)%2 or any(c not in '0123456789abcdef' for c in hx)):
            raise MidiFormatError('MIDI playlist clip uses noncanonical hex encoding')
        parsed.append(MidiPlaylistPlacement(item['clip_sha256'],bytes.fromhex(hx),
             item['track'],item['channel'],item['tick'],item['repeats'],
             item['transpose'],item['velocity_percent'],item['clip_velocity']))
    plan=MidiPlaylist(attrs['target_midi_sha256'],tuple(parsed),
                      attrs['expected_output_sha256'])
    if type(require_canonical) is not bool:
        raise MidiWorkstationError('Playlist canonical option must be boolean')
    if require_canonical and encode_playlist(plan)!=raw:
        raise MidiFormatError('MIDI playlist must use canonical JSON')
    return plan


@dataclass(frozen=True,slots=True)
class MidiPlaylistPreflight:
    target_sha256:str
    playlist_sha256:str
    total_placements:int
    declared_notes:int
    declared_controllers:int
    declared_note_events:int
    unique_clips:int
    destination_tracks:tuple[int,...]
    destination_channels:tuple[int,...]
    last_placement_stop_tick:int
    protocol:str='sonumio-midi-playlist-preflight-v1'

    def as_dict(self):
        return {**asdict(self),'source_modified':False,
                'MIDI_written':False,'external_hardware_accessed':False,
                'model_inference':False}


def preflight_playlist(source:MidiSnapshot,plan:MidiPlaylist)->MidiPlaylistPreflight:
    if not isinstance(source,MidiSnapshot) or not isinstance(plan,MidiPlaylist):
        raise MidiWorkstationError('Expected typed source MIDI and playlist')
    if plan.target_midi_sha256!=source.sha256:
        raise MidiIntegrityError('MIDI playlist is stale relative to target source')
    note_count=sum(p.note_count for p in plan.placements)
    controls=sum(p.control_count for p in plan.placements)
    if 2*note_count+controls+sum(len(t.events) for t in source.midi.tracks)>120000:
        raise MidiLimitError('Playlist target file exceeds conservative MIDI event cap')
    for p in plan.placements:
        if p.track>=len(source.midi.tracks):
            raise MidiWorkstationError('MIDI playlist selected nonexistent destination track')
        if p.end_tick>source.midi.tracks[p.track].end:
            raise MidiLimitError('MIDI playlist placement exceeds destination track end')
    return MidiPlaylistPreflight(source.sha256,plan.sha256,len(plan.placements),
           note_count,controls,2*note_count+controls,
           len({p.clip_sha256 for p in plan.placements}),
           tuple(sorted({p.track for p in plan.placements})),
           tuple(sorted({p.channel for p in plan.placements})),
           max(p.end_tick for p in plan.placements))


@dataclass(frozen=True,slots=True)
class MidiPlaylistReceipt:
    target_sha256:str
    playlist_sha256:str
    resulting_sha256:str
    output_bytes:int
    placements:int
    notes_added:int
    controllers_added:int
    intermediate_digests:tuple[str,...]
    per_placement_receipts:tuple[dict,...]
    protocol:str='sonumio-midi-playlist-compilation-v1'

    def as_dict(self):
        return {'protocol':self.protocol,
                'target_sha256':self.target_sha256,
                'playlist_sha256':self.playlist_sha256,
                'resulting_sha256':self.resulting_sha256,
                'output_bytes':self.output_bytes,
                'placements':self.placements,
                'notes_added':self.notes_added,
                'controllers_added':self.controllers_added,
                'intermediate_digests':list(self.intermediate_digests),
                'per_placement_receipts':list(self.per_placement_receipts),
                'intermediate_artifacts_published':False,
                'original_source_modified':False,
                'hardware_output_performed':False,
                'model_inference':False}


@dataclass(frozen=True,slots=True)
class MidiPlaylistResult:
    midi:MidiFile
    binary:bytes
    receipt:MidiPlaylistReceipt

    def __post_init__(self):
        if type(self.binary) is not bytes or not isinstance(self.midi,MidiFile):
            raise MidiWorkstationError('Invalid compiled MIDI playlist output')
        if _sha256(self.binary).hexdigest()!=self.receipt.resulting_sha256:
            raise MidiIntegrityError('MIDI playlist output differs from final digest')


def compile_playlist(source:MidiSnapshot,plan:MidiPlaylist)->MidiPlaylistResult:
    preflight=preflight_playlist(source,plan)
    current=source
    receipts=[]
    revisions=[]
    for placement in plan.placements:
        options=MidiRegionPasteOptions(current.sha256,placement.track,
             placement.channel,placement.tick,
             repeats=placement.repeats,transpose=placement.transpose,
             velocity_percent=placement.velocity_percent,
             policy='overdub',clip_velocity=placement.clip_velocity)
        result=paste_midi_region(current,placement.clip,options)
        current=parse_smf(result.encoded)
        if current.midi!=result.midi:
            raise MidiIntegrityError('MIDI playlist stage changed during binary roundtrip')
        revisions.append(current.sha256)
        receipts.append(result.receipt.as_dict())
    binary=encode_smf(current.midi)
    if _sha256(binary).hexdigest()!=current.sha256:
        raise MidiIntegrityError('MIDI playlist result is not byte-exact after compilation')
    if plan.expected_output_sha256 is not None and plan.expected_output_sha256!=current.sha256:
        raise MidiIntegrityError('MIDI playlist final bytes differ from pinned output')
    notes=sum(p.note_count for p in plan.placements)
    controls=sum(p.control_count for p in plan.placements)
    return MidiPlaylistResult(current.midi,binary,MidiPlaylistReceipt(
           source.sha256,plan.sha256,current.sha256,len(binary),
           preflight.total_placements,notes,controls,tuple(revisions),tuple(receipts)))
