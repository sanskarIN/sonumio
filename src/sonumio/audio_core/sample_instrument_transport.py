"""Bounded offline instrument audition, reusing the verified transport cursor.

Instrument regions are random access, so a seek never needs to replay
prior audio. The immutable block cache preserves the exact sample clock,
voice ordering and retained stem geometry. No device playback is implied.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass
from hashlib import sha256

import numpy as np

from .contracts import AudioBuffer, make_buffer
from .errors import AudioContractError, AudioIntegrityError, AudioLimitError
from .sample_instrument_bundle import VerifiedInstrumentBundle
from .sample_instrument_render import MAX_INSTRUMENT_BLOCK, PreparedInstrument, InstrumentBlock
from .sample_preview_transport import MAX_PACKET_PCM_BYTES, PreviewTransport, TransportSnapshot
from .sample_sequence import SequenceError, _integer, _label
from .sample_sequence_io import _array, _object
from .sample_sequence_preview import FrameRegion, PreviewStem, signal_stats
from .sample_sequence_project import _decode, _json, _sha
from .sample_transport_script import (FORMAT as BASE_FORMAT, MAX_SCRIPT_BYTES, MAX_SCRIPT_PCM_SAMPLES,
    OperationReceipt, TransportOperation, TransportScript, dispatch_transport_operation, parse_transport_script)

FORMAT='sonumio-instrument-audition-v1'
MAX_CACHE_BYTES=32*1024*1024
MAX_CACHE_BLOCKS=1024
MAX_SESSION_WORK=900_000_000


@dataclass(frozen=True,slots=True)
class InstrumentAuditionOptions:
    region: FrameRegion
    retain_parts: tuple[str,...]=()
    block_frames: int=4096
    cache_bytes: int=8*1024*1024
    cache_blocks: int=128
    pull_work: int=180_000_000
    session_work: int=MAX_SESSION_WORK

    def __post_init__(self):
        if type(self.region) is not FrameRegion: raise SequenceError('expected audition region')
        if type(self.retain_parts) is not tuple or len(self.retain_parts)>32:
            raise SequenceError('invalid audition part table')
        for name in self.retain_parts: _label(name,'audition part')
        if self.retain_parts!=tuple(sorted(set(self.retain_parts))): raise SequenceError('audition parts must be unique and sorted')
        _integer(self.block_frames,'audition block frames',1,MAX_INSTRUMENT_BLOCK)
        _integer(self.cache_bytes,'audition cache bytes',0,MAX_CACHE_BYTES)
        _integer(self.cache_blocks,'audition cache blocks',1,MAX_CACHE_BLOCKS)
        _integer(self.pull_work,'audition pull work',1,MAX_SESSION_WORK)
        _integer(self.session_work,'audition session work',self.pull_work,MAX_SESSION_WORK)


@dataclass(frozen=True,slots=True)
class InstrumentCacheReport:
    hits: int
    misses: int
    evictions: int
    cached_blocks: int
    cached_bytes: int
    rendered_frames: int
    work_units: int


@dataclass(frozen=True,slots=True)
class _Window:
    audio: AudioBuffer
    stems: tuple[PreviewStem,...]


class _Audition:
    def __init__(self, prepared:PreparedInstrument, options:InstrumentAuditionOptions):
        if type(prepared) is not PreparedInstrument or type(options) is not InstrumentAuditionOptions:
            raise SequenceError('expected prepared instrument and audition options')
        if options.region.stop>prepared.compiled.frames or set(options.retain_parts)-set(prepared.part_names):
            raise SequenceError('audition region or parts outside instrument project')
        self.prepared=prepared;self.options=options;self.region=options.region
        self.sample_rate=prepared.compiled.sample_rate;self.channels=prepared.compiled.channels
        self.track_names=options.retain_parts;self.retains_stems=bool(self.track_names)
        self.cache:OrderedDict[int,InstrumentBlock]=OrderedDict()
        self.bytes=self.hits=self.misses=self.evictions=self.rendered=self.work=self.pull=0

    @property
    def report(self):
        return InstrumentCacheReport(self.hits,self.misses,self.evictions,len(self.cache),self.bytes,self.rendered,self.work)

    def _size(self,block): return block.master.frames*self.channels*4*(1+len(self.track_names))

    def get(self, frame:int)->InstrumentBlock:
        width=self.options.block_frames
        start=self.region.start+(frame-self.region.start)//width*width
        if start in self.cache:
            self.hits+=1;self.cache.move_to_end(start);return self.cache[start]
        self.misses+=1
        stop=min(start+width,self.region.stop);region=FrameRegion(start,stop)
        work=self.prepared.estimate_work(region,block_frames=width,retain_parts=self.track_names)
        if self.pull+work>self.options.pull_work or self.work+work>self.options.session_work:
            raise AudioLimitError('instrument audition exceeds render work budget')
        # Charge attempted work before allocating or invoking DSP; failures
        # cannot bypass a cumulative budget. Cursor commits in parent only.
        self.pull+=work;self.work+=work;self.rendered+=region.frames
        block=next(self.prepared.iter_blocks(region,block_frames=width,retain_parts=self.track_names))
        if block.master.start_frame!=start or block.master.frames!=region.frames:
            raise SequenceError('invalid audition renderer block geometry')
        size=self._size(block)
        if size<=self.options.cache_bytes:
            while self.cache and (self.bytes+size>self.options.cache_bytes or len(self.cache)>=self.options.cache_blocks):
                _,old=self.cache.popitem(last=False);self.bytes-=self._size(old);self.evictions+=1
            self.cache[start]=block;self.bytes+=size
        return block

    def render(self,region:FrameRegion)->_Window:
        if type(region) is not FrameRegion or not self.region.start<=region.start<region.stop<=self.region.stop:
            raise SequenceError('audition region outside prepared window')
        if region.frames*self.channels*4*(1+len(self.track_names))>MAX_PACKET_PCM_BYTES:
            raise AudioLimitError('instrument audition window exceeds PCM byte budget')
        audio=np.empty((self.channels,region.frames),dtype=np.float32)
        stems={name:np.empty_like(audio) for name in self.track_names}
        start=region.start
        while start<region.stop:
            block=self.get(start);stop=min(region.stop,block.master.stop_frame)
            src=slice(start-block.master.start_frame,stop-block.master.start_frame);dst=slice(start-region.start,stop-region.start)
            audio[:,dst]=block.master.samples[:,src]
            for name,packet in block.parts.items(): stems[name][:,dst]=packet.samples[:,src]
            start=stop
        return _Window(make_buffer(audio,self.sample_rate),tuple(PreviewStem(n,make_buffer(x,self.sample_rate)) for n,x in stems.items()))


class InstrumentTransport(PreviewTransport):
    def __init__(self,prepared:PreparedInstrument,options:InstrumentAuditionOptions):
        self._audition=_Audition(prepared,options);self._initialize(self._audition)

    @property
    def cache_report(self): return self._audition.report

    def pull(self,frames:int):
        self._audition.pull=0
        return super().pull(frames)

    def clear_cache(self):
        self._audition.cache.clear();self._audition.bytes=0


@dataclass(frozen=True,slots=True)
class InstrumentAuditionScript:
    bundle_sha256: str
    options: InstrumentAuditionOptions
    operations: tuple[TransportOperation,...]

    def __post_init__(self):
        TransportScript(self.bundle_sha256,self.operations)
        if type(self.options) is not InstrumentAuditionOptions: raise SequenceError('expected audition options')

    def encode(self)->bytes:
        data=_json({'format':FORMAT,'bundle_sha256':self.bundle_sha256,'options':asdict(self.options),
            'operations':[op.as_dict() for op in self.operations]})
        if len(data)>MAX_SCRIPT_BYTES: raise AudioLimitError('audition script exceeds byte budget')
        return data

    @property
    def digest(self): return sha256(self.encode()).hexdigest()


def parse_instrument_audition(data:bytes)->InstrumentAuditionScript:
    if type(data) is not bytes or not 1<=len(data)<=MAX_SCRIPT_BYTES: raise AudioLimitError('invalid audition JSON')
    row=_object(_decode(data),{'format','bundle_sha256','options','operations'},set(),'instrument audition')
    if row['format']!=FORMAT: raise SequenceError('unsupported instrument audition format')
    base=parse_transport_script(_json({'format':BASE_FORMAT,'bundle_sha256':row['bundle_sha256'],'operations':row['operations']}))
    opts=_object(row['options'],{'region'},set(InstrumentAuditionOptions.__dataclass_fields__)-{'region'},'audition options')
    region=FrameRegion(**_object(opts['region'],{'start','stop'},set(),'audition region'))
    parts=tuple(_array(opts.get('retain_parts',[]),32,'retained audition parts'))
    options=InstrumentAuditionOptions(**{**opts,'region':region,'retain_parts':parts})
    return InstrumentAuditionScript(base.bundle_sha256,options,base.operations)


@dataclass(frozen=True,slots=True)
class InstrumentAuditionResult:
    script_sha256: str
    audio: AudioBuffer|None
    stems: tuple[PreviewStem,...]
    receipts: tuple[OperationReceipt,...]
    final_state: TransportSnapshot
    cache: InstrumentCacheReport

    def summary(self):
        def record(audio):
            return {'pcm_sha256':sha256(audio.samples.astype('<f4',copy=False).tobytes()).hexdigest(),'signal':asdict(signal_stats(audio))}
        return {'protocol':'sonumio-instrument-audition-result-v1','script_sha256':self.script_sha256,
            'master':record(self.audio) if self.audio is not None else None,'stems':{s.name:record(s.audio) for s in self.stems},
            'operations':[asdict(r) for r in self.receipts],'final_state':asdict(self.final_state),'cache':asdict(self.cache),
            'hardware_playback':False,'loop_crossfade_applied':False}


def run_instrument_audition(bundle:VerifiedInstrumentBundle,script:InstrumentAuditionScript)->InstrumentAuditionResult:
    if type(bundle) is not VerifiedInstrumentBundle or type(script) is not InstrumentAuditionScript:
        raise SequenceError('expected verified instrument and audition script')
    if bundle.archive_sha256!=script.bundle_sha256: raise AudioIntegrityError('audition bundle digest mismatch')
    requested=sum(op.frames or 0 for op in script.operations);options=script.options
    rate=bundle.project.options.sample_rate;channels=bundle.project.options.channels
    if requested*channels*(1+len(options.retain_parts))>MAX_SCRIPT_PCM_SAMPLES or requested>rate*120:
        raise AudioLimitError('instrument audition aggregate PCM exceeds budget')
    transport=InstrumentTransport(bundle.prepare(),options)
    receipts=[];master=[];stems={name:[] for name in options.retain_parts}
    for index,op in enumerate(script.operations):
        packet=None
        try:
            rendered=dispatch_transport_operation(transport,op)
            if rendered is not None:
                packet=rendered.as_dict();master.append(rendered.audio.samples)
                for stem in rendered.stems: stems[stem.name].append(stem.audio.samples)
        except (SequenceError,AudioContractError) as exc:
            raise type(exc)(f'instrument audition operation {index}: {exc}') from exc
        receipts.append(OperationReceipt(index,op,transport.snapshot,packet))
    def join(parts): return make_buffer(np.concatenate(parts,axis=1),rate,source_note='offline instrument audition')
    return InstrumentAuditionResult(script.digest,join(master) if master else None,
        tuple(PreviewStem(n,join(p)) for n,p in stems.items() if p),tuple(receipts),transport.snapshot,transport.cache_report)
