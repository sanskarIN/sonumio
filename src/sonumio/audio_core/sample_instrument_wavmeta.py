"""Strict local RIFF/WAVE sampler and cue metadata inspection and editing.

The numerical audio contract remains the existing integer-PCM WAV parser.
This module understands the optional ``smpl``, ``cue `` and ``LIST/adtl``
chunks without interpreting arbitrary embedded data or opening any files.
RIFF loop endpoints are inclusive on the wire and half-open in Python.
Rewriting metadata preserves the PCM payload and all unrelated RIFF chunks.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import struct

from .errors import AudioFormatError, AudioIntegrityError, AudioLimitError
from .sample_sequence import SequenceError, _integer
from .sample_sequence_project import _sha
from .waveio import MAX_WAV_BYTES, WavInfo, inspect_wav_bytes

MAX_LOOPS = 128
MAX_CUES = 1024
MAX_ANNOTATIONS = 2048
MAX_TEXT_BYTES = 4096
MAX_SAMPLER_DATA = 65536
MAX_METADATA_BYTES = 2 * 1024 * 1024
UINT32 = 2**32 - 1
_SMPL = struct.Struct('<9I')
_LOOP = struct.Struct('<6I')
_CUE = struct.Struct('<II4sIII')
_LTXT = struct.Struct('<II4sHHHH')


def _u32(value, name):
    return _integer(value, name, 0, UINT32)


def _fourcc(value: bytes) -> str:
    if type(value) is not bytes or len(value) != 4 or any(c < 32 or c > 126 for c in value):
        raise AudioFormatError('invalid metadata RIFF identifier')
    return value.decode('ascii')


@dataclass(frozen=True, slots=True)
class ChunkSpan:
    name: bytes
    header: int
    start: int
    stop: int
    padded_stop: int

    @property
    def size(self):
        return self.stop - self.start


def _chunks(data: bytes, start: int, stop: int, *, maximum: int = 4096):
    """Scan a validated RIFF payload or a bounded nested LIST payload."""
    spans = []
    while start < stop:
        if stop-start < 8:
            raise AudioFormatError('truncated metadata RIFF chunk header')
        name,size=struct.unpack_from('<4sI',data,start)
        _fourcc(name)
        begin=start+8;end=begin+size;padded=end+(size&1)
        if padded>stop:
            raise AudioFormatError('metadata RIFF chunk exceeds container')
        spans.append(ChunkSpan(name,start,begin,end,padded))
        if len(spans)>maximum:
            raise AudioLimitError('too many RIFF metadata chunks')
        start=padded
    return tuple(spans)


def _chunk(name: bytes, payload: bytes) -> bytes:
    _fourcc(name)
    if type(payload) is not bytes or len(payload)>UINT32:
        raise AudioLimitError('invalid RIFF metadata payload size')
    return name+struct.pack('<I',len(payload))+payload+(b'\0' if len(payload)&1 else b'')


@dataclass(frozen=True, slots=True)
class WavSamplerLoop:
    cue_id: int
    mode: str
    start: int
    stop: int
    fraction: int = 0
    play_count: int = 0

    def __post_init__(self):
        _u32(self.cue_id,'sampler loop cue id')
        if self.mode not in ('forward','pingpong','backward'):
            raise SequenceError('unknown WAV sampler loop mode')
        _u32(self.start,'sampler loop start');_integer(self.stop,'sampler loop stop',self.start+1,UINT32+1)
        _u32(self.fraction,'sampler loop fractional offset');_u32(self.play_count,'sampler loop play count')

    def validate_frames(self, frames: int):
        if self.stop>frames:
            raise AudioFormatError('WAV sampler loop exceeds PCM frame count')


@dataclass(frozen=True, slots=True)
class WavSamplerMetadata:
    unity_note: int = 60
    pitch_fraction: int = 0
    sample_period_ns: int = 0
    manufacturer: int = 0
    product: int = 0
    smpte_format: int = 0
    smpte_offset: int = 0
    loops: tuple[WavSamplerLoop,...] = ()
    sampler_data: bytes = b''

    def __post_init__(self):
        _integer(self.unity_note,'WAV MIDI unity note',0,127)
        for name in ('pitch_fraction','sample_period_ns','manufacturer','product','smpte_format','smpte_offset'):
            _u32(getattr(self,name),name)
        if type(self.loops) is not tuple or len(self.loops)>MAX_LOOPS or any(type(r) is not WavSamplerLoop for r in self.loops):
            raise SequenceError('expected bounded WAV loop tuple')
        if len({r.cue_id for r in self.loops})!=len(self.loops):
            raise SequenceError('duplicate WAV sampler loop cue identifier')
        if type(self.sampler_data) is not bytes or len(self.sampler_data)>MAX_SAMPLER_DATA:
            raise AudioLimitError('WAV sampler-specific data exceeds budget')

    @property
    def pitch_cents(self) -> float:
        return 100*self.pitch_fraction/(2**32)

    def validate_frames(self, frames: int):
        for row in self.loops:
            row.validate_frames(frames)

    def summary(self, sample_rate: int) -> dict:
        expected=(1_000_000_000+sample_rate//2)//sample_rate
        return {'unity_note':self.unity_note,'pitch_fraction':self.pitch_fraction,'pitch_cents_above_unity':self.pitch_cents,
            'sample_period_ns':self.sample_period_ns,'expected_sample_period_ns':expected,
            'sample_period_matches_clock':abs(self.sample_period_ns-expected)<=1 if self.sample_period_ns else None,
            'manufacturer':self.manufacturer,'product':self.product,'smpte_format':self.smpte_format,
            'smpte_offset':self.smpte_offset,'loops':[asdict(r) for r in self.loops],
            'sampler_data_bytes':len(self.sampler_data),'sampler_data_sha256':sha256(self.sampler_data).hexdigest()}


def _parse_smpl(data: bytes, span: ChunkSpan, frames: int) -> WavSamplerMetadata:
    if span.size<_SMPL.size or span.size>_SMPL.size+MAX_LOOPS*_LOOP.size+MAX_SAMPLER_DATA:
        raise AudioFormatError('invalid bounded WAV smpl chunk size')
    manufacturer,product,period,unity,fraction,smpte,offset,count,extra=_SMPL.unpack_from(data,span.start)
    if count>MAX_LOOPS or extra>MAX_SAMPLER_DATA:
        raise AudioLimitError('WAV sampler metadata exceeds loop or extension budget')
    if _SMPL.size+count*_LOOP.size+extra!=span.size:
        raise AudioFormatError('WAV sampler loop table size mismatch')
    rows=[];cursor=span.start+_SMPL.size
    for i in range(count):
        cue,mode,start,end,frac,plays=_LOOP.unpack_from(data,cursor+i*_LOOP.size)
        if mode>2:
            raise AudioFormatError('unsupported WAV sampler loop type')
        rows.append(WavSamplerLoop(cue,('forward','pingpong','backward')[mode],start,end+1,frac,plays))
    metadata=WavSamplerMetadata(unity,fraction,period,manufacturer,product,smpte,offset,tuple(rows),
        data[span.stop-extra:span.stop] if extra else b'')
    metadata.validate_frames(frames)
    return metadata


def encode_smpl(metadata: WavSamplerMetadata, frames: int) -> bytes:
    if type(metadata) is not WavSamplerMetadata:
        raise SequenceError('expected WAV sampler metadata')
    metadata.validate_frames(frames)
    payload=_SMPL.pack(metadata.manufacturer,metadata.product,metadata.sample_period_ns,
        metadata.unity_note,metadata.pitch_fraction,metadata.smpte_format,metadata.smpte_offset,
        len(metadata.loops),len(metadata.sampler_data))
    modes={'forward':0,'pingpong':1,'backward':2}
    return payload+b''.join(_LOOP.pack(r.cue_id,modes[r.mode],r.start,r.stop-1,r.fraction,r.play_count)
        for r in metadata.loops)+metadata.sampler_data


@dataclass(frozen=True, slots=True)
class CuePoint:
    id: int
    frame: int
    position: int = 0

    def __post_init__(self):
        _u32(self.id,'WAV cue id');_u32(self.frame,'WAV cue frame');_u32(self.position,'WAV cue position')


@dataclass(frozen=True, slots=True)
class CueText:
    id: int
    kind: str
    text: str

    def __post_init__(self):
        _u32(self.id,'WAV cue text id')
        if self.kind not in ('label','note') or type(self.text) is not str:
            raise SequenceError('invalid WAV cue text kind or value')
        try:
            encoded=self.text.encode('utf-8')
        except UnicodeError as exc:
            raise SequenceError('WAV cue text is not valid Unicode') from exc
        if len(encoded)>MAX_TEXT_BYTES or any(ord(c)<32 or ord(c)==127 for c in self.text):
            raise SequenceError('WAV cue text must be bounded printable text')


@dataclass(frozen=True, slots=True)
class CueRegion:
    id: int
    frames: int
    purpose: str = 'rgn '
    country: int = 0
    language: int = 0
    dialect: int = 0
    codepage: int = 0
    text: str = ''

    def __post_init__(self):
        _u32(self.id,'WAV cue region id');_u32(self.frames,'WAV cue region length')
        if type(self.purpose) is not str or len(self.purpose)!=4 or any(not 32<=ord(c)<=126 for c in self.purpose):
            raise SequenceError('invalid WAV cue region purpose')
        for name in ('country','language','dialect','codepage'):
            _integer(getattr(self,name),name,0,65535)
        CueText(self.id,'label',self.text)


@dataclass(frozen=True, slots=True)
class WavCueMetadata:
    points: tuple[CuePoint,...] = ()
    texts: tuple[CueText,...] = ()
    regions: tuple[CueRegion,...] = ()
    unknown_adtl_chunks: tuple[str,...] = ()

    def __post_init__(self):
        for rows,cls,limit,label in ((self.points,CuePoint,MAX_CUES,'points'),(self.texts,CueText,MAX_ANNOTATIONS,'texts'),
                (self.regions,CueRegion,MAX_CUES,'regions')):
            if type(rows) is not tuple or len(rows)>limit or any(type(row) is not cls for row in rows):
                raise SequenceError(f'invalid bounded WAV cue {label}')
        ids={p.id for p in self.points}
        if len(ids)!=len(self.points):
            raise SequenceError('duplicate WAV cue identifier')
        if len({(t.id,t.kind) for t in self.texts})!=len(self.texts) or len({r.id for r in self.regions})!=len(self.regions):
            raise SequenceError('duplicate WAV cue annotation')
        if any(t.id not in ids for t in (*self.texts,*self.regions)):
            raise SequenceError('WAV cue annotation refers to an unknown cue')
        if type(self.unknown_adtl_chunks) is not tuple or len(self.unknown_adtl_chunks)>MAX_ANNOTATIONS:
            raise SequenceError('invalid unknown WAV annotation ledger')
        for name in self.unknown_adtl_chunks:
            if type(name) is not str or len(name)!=4 or any(not 32<=ord(c)<=126 for c in name):
                raise SequenceError('invalid unknown WAV annotation identifier')

    def validate_frames(self, frames: int):
        points={p.id:p.frame for p in self.points}
        if any(p.frame>frames for p in self.points):
            raise AudioFormatError('WAV cue exceeds PCM frame count')
        if any(points[r.id]+r.frames>frames for r in self.regions):
            raise AudioFormatError('WAV labeled cue region exceeds PCM frame count')

    def frame(self, id: int) -> int:
        _u32(id,'selected WAV cue')
        for p in self.points:
            if p.id==id:
                return p.frame
        raise SequenceError('unknown selected WAV cue')


def _parse_cues(data,span,frames):
    if span.size<4:
        raise AudioFormatError('truncated WAV cue table')
    count=struct.unpack_from('<I',data,span.start)[0]
    if count>MAX_CUES:
        raise AudioLimitError('WAV cue count exceeds budget')
    if span.size!=4+count*_CUE.size:
        raise AudioFormatError('WAV cue table size mismatch')
    points=[]
    for i in range(count):
        id,position,chunk,chunk_start,block_start,frame=_CUE.unpack_from(data,span.start+4+i*_CUE.size)
        if chunk!=b'data' or chunk_start or block_start:
            raise AudioFormatError('only simple PCM data-relative WAV cues are supported')
        points.append(CuePoint(id,frame,position))
    return tuple(points)


def _read_text(data: bytes, *, optional=False) -> str:
    if not data and optional:
        return ''
    if not data or len(data)>MAX_TEXT_BYTES+1 or data[-1:]!=b'\0' or b'\0' in data[:-1]:
        raise AudioFormatError('invalid bounded NUL-terminated WAV cue text')
    # UTF-8 is canonical for newly written metadata. Older Latin-1 files
    # can still be inspected; metadata rewriting is explicitly requested.
    try:
        return data[:-1].decode('utf-8')
    except UnicodeDecodeError:
        return data[:-1].decode('latin-1')


def _parse_adtl(data: bytes, span: ChunkSpan):
    texts=[];regions=[];unknown=[]
    for child in _chunks(data,span.start+4,span.stop,maximum=MAX_ANNOTATIONS):
        if child.name in (b'labl',b'note'):
            if child.size<5 or child.size>4+MAX_TEXT_BYTES+1:
                raise AudioFormatError('invalid WAV cue text record length')
            id=struct.unpack_from('<I',data,child.start)[0]
            texts.append(CueText(id,'label' if child.name==b'labl' else 'note',_read_text(data[child.start+4:child.stop])))
        elif child.name==b'ltxt':
            if child.size<_LTXT.size or child.size>_LTXT.size+MAX_TEXT_BYTES+1:
                raise AudioFormatError('invalid WAV cue region record length')
            id,length,purpose,country,language,dialect,codepage=_LTXT.unpack_from(data,child.start)
            regions.append(CueRegion(id,length,_fourcc(purpose),country,language,dialect,codepage,
                _read_text(data[child.start+_LTXT.size:child.stop],optional=True)))
        else:
            unknown.append(_fourcc(child.name))
    return tuple(texts),tuple(regions),tuple(unknown)


def encode_cues(metadata: WavCueMetadata, frames: int) -> tuple[bytes,bytes|None]:
    if type(metadata) is not WavCueMetadata:
        raise SequenceError('expected WAV cue metadata')
    metadata.validate_frames(frames)
    if metadata.unknown_adtl_chunks:
        raise SequenceError('cannot synthesize unknown WAV annotation payloads')
    payload=struct.pack('<I',len(metadata.points))+b''.join(_CUE.pack(p.id,p.position,b'data',0,0,p.frame)
        for p in metadata.points)
    children=[]
    for row in metadata.texts:
        children.append(_chunk(b'labl' if row.kind=='label' else b'note',struct.pack('<I',row.id)+row.text.encode('utf-8')+b'\0'))
    for row in metadata.regions:
        if row.text and row.codepage not in (0,65001):
            raise SequenceError('new WAV region text requires default or UTF-8 codepage')
        body=_LTXT.pack(row.id,row.frames,row.purpose.encode('ascii'),row.country,row.language,row.dialect,row.codepage)
        children.append(_chunk(b'ltxt',body+(row.text.encode('utf-8')+b'\0' if row.text else b'')))
    adtl=b'adtl'+b''.join(children) if children else None
    if len(payload)+(len(adtl) if adtl else 0)>MAX_METADATA_BYTES:
        raise AudioLimitError('encoded WAV annotations exceed metadata budget')
    return payload,adtl


@dataclass(frozen=True, slots=True)
class InspectedWavMetadata:
    info: WavInfo
    source_sha256: str
    pcm_payload_sha256: str
    sampler: WavSamplerMetadata | None
    cues: WavCueMetadata
    metadata_bytes: int

    def summary(self) -> dict:
        return {'protocol':'sonumio-wav-sampler-metadata-v1','source_sha256':self.source_sha256,
            'pcm_payload_sha256':self.pcm_payload_sha256,'sample_rate':self.info.sample_rate,
            'channels':self.info.channels,'frames':self.info.frames,'bits_per_sample':self.info.bits_per_sample,
            'sampler':self.sampler.summary(self.info.sample_rate) if self.sampler else None,
            'cues':asdict(self.cues),'metadata_bytes':self.metadata_bytes,'rights_verified':False}


def _is_adtl(data,span):
    return span.name==b'LIST' and span.size>=4 and data[span.start:span.start+4]==b'adtl'


def inspect_wav_metadata(data: bytes, *, expected_sha256: str | None = None) -> InspectedWavMetadata:
    if type(data) is not bytes or not 1<=len(data)<=MAX_WAV_BYTES:
        raise AudioLimitError('invalid bounded WAV metadata source')
    digest=sha256(data).hexdigest()
    if expected_sha256 is not None:
        _sha(expected_sha256)
        if digest!=expected_sha256:
            raise AudioIntegrityError('WAV metadata source checksum mismatch')
    info,pcm=inspect_wav_bytes(data)
    sampler=None;points=();texts=();regions=();unknown=();seen=set();total=0
    for span in _chunks(data,12,len(data)):
        kind=span.name if span.name in (b'smpl',b'cue ') else b'adtl' if _is_adtl(data,span) else None
        if kind is None:
            continue
        if kind in seen:
            raise AudioFormatError('duplicate WAV sampler or cue metadata chunk')
        seen.add(kind);total+=span.size
        if total>MAX_METADATA_BYTES:
            raise AudioLimitError('WAV sampler and cue metadata exceeds aggregate budget')
        if kind==b'smpl':
            sampler=_parse_smpl(data,span,info.frames)
        elif kind==b'cue ':
            points=_parse_cues(data,span,info.frames)
        else:
            texts,regions,unknown=_parse_adtl(data,span)
    cues=WavCueMetadata(points,texts,regions,unknown);cues.validate_frames(info.frames)
    return InspectedWavMetadata(info,digest,sha256(pcm).hexdigest(),sampler,cues,total)


@dataclass(frozen=True, slots=True)
class WavMetadataRewrite:
    data: bytes
    before: InspectedWavMetadata
    after: InspectedWavMetadata

    def summary(self) -> dict:
        return {'protocol':'sonumio-wav-metadata-rewrite-v1','source_sha256':self.before.source_sha256,
            'output_sha256':self.after.source_sha256,'pcm_payload_sha256':self.after.pcm_payload_sha256,
            'pcm_unchanged':self.before.pcm_payload_sha256==self.after.pcm_payload_sha256,
            'metadata':self.after.summary()}


_UNCHANGED=object()


def rewrite_wav_metadata(data: bytes, *, expected_sha256: str,
        sampler: WavSamplerMetadata | None | object = _UNCHANGED,
        cues: WavCueMetadata | None | object = _UNCHANGED,
        discard_unknown_annotations: bool = False) -> WavMetadataRewrite:
    """Explicitly replace or remove selected chunks; preserve every other byte.

    Unknown adtl records cannot be reconstructed from an inspection summary.
    Dropping them therefore requires a separate acknowledgement. ``None``
    removes a metadata family; an omitted argument preserves it verbatim.
    """
    if type(discard_unknown_annotations) is not bool:
        raise SequenceError('discard_unknown_annotations must be Boolean')
    _sha(expected_sha256)
    before=inspect_wav_metadata(data,expected_sha256=expected_sha256)
    if sampler is _UNCHANGED and cues is _UNCHANGED:
        raise SequenceError('metadata rewrite requires an explicit sampler or cue operation')
    if discard_unknown_annotations and (cues is _UNCHANGED or not before.cues.unknown_adtl_chunks):
        raise SequenceError('unused unknown-annotation discard acknowledgement')
    if cues is not _UNCHANGED and before.cues.unknown_adtl_chunks and not discard_unknown_annotations:
        raise SequenceError('rewriting cues would discard unknown annotations; explicit acknowledgement required')
    inserted=[]
    if sampler is not _UNCHANGED and sampler is not None:
        inserted.append(_chunk(b'smpl',encode_smpl(sampler,before.info.frames)))
    if cues is not _UNCHANGED and cues is not None:
        cue,adtl=encode_cues(cues,before.info.frames)
        inserted.append(_chunk(b'cue ',cue))
        if adtl is not None:
            inserted.append(_chunk(b'LIST',adtl))
    chunks=[]
    for span in _chunks(data,12,len(data)):
        if sampler is not _UNCHANGED and span.name==b'smpl':
            continue
        if cues is not _UNCHANGED and (span.name==b'cue ' or _is_adtl(data,span)):
            continue
        if span.name==b'data':
            chunks.extend(inserted)
        chunks.append(memoryview(data)[span.header:span.padded_stop])
    size=4+sum(len(chunk) for chunk in chunks)
    if size+8>MAX_WAV_BYTES:
        raise AudioLimitError('rewritten WAV exceeds byte budget')
    rewritten=b'RIFF'+struct.pack('<I',size)+b'WAVE'+b''.join(chunks)
    after=inspect_wav_metadata(rewritten)
    geometry=lambda row:(row.info.sample_rate,row.info.channels,row.info.frames,row.info.bits_per_sample,row.pcm_payload_sha256)
    if geometry(before)!=geometry(after):
        raise AudioIntegrityError('WAV metadata rewrite unexpectedly altered PCM')
    if sampler is not _UNCHANGED and after.sampler!=sampler:
        raise AudioIntegrityError('rewritten sampler metadata did not round-trip')
    if cues is not _UNCHANGED and after.cues!=(cues if cues is not None else WavCueMetadata()):
        raise AudioIntegrityError('rewritten cue metadata did not round-trip')
    return WavMetadataRewrite(rewritten,before,after)
