"""Author multisample banks from verified WAV metadata and explicit selections.

File digests bind the original RIFF bytes, including their marker metadata.
The import retains complete decoded PCM once per source; zones select regions
without copying or cropping that PCM. Unsupported loop types, fractional
loop offsets and finite repeat counts fail closed rather than being guessed.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from typing import Mapping

from .contracts import check_rate
from .errors import AudioIntegrityError, AudioLimitError
from .sample_instrument_library import BankSelection
from .sample_instrument_model import (InstrumentBank,InstrumentProgram,InstrumentZone,SampleLoop,VoiceEnvelope,
    MAX_INSTRUMENT_ASSETS,MAX_INSTRUMENT_ASSET_BYTES,MAX_INSTRUMENTS,MAX_INSTRUMENT_ZONES,MAX_TOTAL_ZONES)
from .sample_instrument_wavmeta import InspectedWavMetadata, UINT32, inspect_wav_metadata
from .sample_sequence import SequenceError,MAX_FRAMES,_integer,_label,_number,_tuple
from .sample_sequence_io import _array,_object
from .sample_sequence_project import MAX_ASSET_BYTES,SourceIdentity,_decode,_json,_sha
from .waveio import decode_wav_bytes

FORMAT='sonumio-wav-metadata-capture-v1'
MAX_PLAN_BYTES=1024*1024
MAX_CAPTURE_WAV_BYTES=96*1024*1024


@dataclass(frozen=True,slots=True)
class CaptureSource:
    name:str
    wav_sha256:str

    def __post_init__(self):
        _label(self.name,'capture source name');_sha(self.wav_sha256)


@dataclass(frozen=True,slots=True)
class MetadataZone:
    name:str
    source:str
    root_mode:str='metadata'
    root_note:int|None=None
    tuning_cents:float=0.
    key_low:int=0
    key_high:int=127
    velocity_low:int=1
    velocity_high:int=127
    start_frame:int|None=None
    stop_frame:int|None=None
    start_cue:int|None=None
    stop_cue:int|None=None
    region_cue:int|None=None
    loop_id:int|None=None
    loop_crossfade:int=0
    loop_release_mode:str='continuous'
    gain:float=1.
    pan:float=0.
    envelope:VoiceEnvelope=VoiceEnvelope()
    alternate_group:str|None=None
    reverse:bool=False
    interpolation:str='sinc16'
    trigger:str='attack'
    choke_group:str|None=None
    choke_fade:int=0

    def __post_init__(self):
        _label(self.name,'metadata zone name');_label(self.source,'metadata zone source')
        if self.root_mode not in ('metadata','explicit'):
            raise SequenceError('metadata zone root mode must be metadata or explicit')
        if self.root_mode=='explicit':
            _integer(self.root_note,'explicit MIDI root',0,127)
        elif self.root_note is not None:
            raise SequenceError('metadata root mode cannot also declare a root note')
        _number(self.tuning_cents,'additional tuning cents',-1200,1200)
        _integer(self.key_low,'key low',0,127);_integer(self.key_high,'key high',self.key_low,127)
        _integer(self.velocity_low,'velocity low',1,127);_integer(self.velocity_high,'velocity high',self.velocity_low,127)
        for name in ('start_frame','stop_frame'):
            value=getattr(self,name)
            if value is not None:_integer(value,name,0,MAX_FRAMES)
        for name in ('start_cue','stop_cue','region_cue','loop_id'):
            value=getattr(self,name)
            if value is not None:_integer(value,name,0,UINT32)
        if (self.start_frame is not None and self.start_cue is not None) or (self.stop_frame is not None and self.stop_cue is not None):
            raise SequenceError('a capture boundary cannot specify both a frame and a cue')
        if self.region_cue is not None and any(v is not None for v in (self.start_frame,self.stop_frame,self.start_cue,self.stop_cue)):
            raise SequenceError('a cue region cannot be combined with separate capture boundaries')
        _integer(self.loop_crossfade,'metadata loop crossfade',0,MAX_FRAMES)
        if self.loop_release_mode not in ('continuous','exit'):
            raise SequenceError('unknown capture loop release mode')
        if self.loop_id is None and (self.loop_crossfade or self.loop_release_mode!='continuous'):
            raise SequenceError('loop options require explicit sampler loop selection')
        # Reuse the core zone validation for all attributes which do not
        # depend on the selected source geometry or metadata pitch.
        InstrumentZone(self.name,self.source,0,1,self.root_note or 0,self.key_low,self.key_high,
            self.velocity_low,self.velocity_high,self.tuning_cents,self.gain,self.pan,self.envelope,
            alternate_group=self.alternate_group,reverse=self.reverse,interpolation=self.interpolation,
            trigger=self.trigger,choke_group=self.choke_group,choke_fade=self.choke_fade)


@dataclass(frozen=True,slots=True)
class MetadataProgram:
    name:str
    zones:tuple[MetadataZone,...]
    gain:float=1.
    velocity_exponent:float=1.
    bend_range_cents:float=200.

    def __post_init__(self):
        _label(self.name,'metadata program name');_tuple(self.zones,MetadataZone,'metadata zones',1,MAX_INSTRUMENT_ZONES)
        if len({z.name for z in self.zones})!=len(self.zones):raise SequenceError('duplicate metadata zone name')
        _number(self.gain,'program gain',0,2);_number(self.velocity_exponent,'velocity exponent',0,4)
        _number(self.bend_range_cents,'bend range cents',0,2400)


@dataclass(frozen=True,slots=True)
class MetadataBankPlan:
    sources:tuple[CaptureSource,...]
    programs:tuple[MetadataProgram,...]
    output_rate:int=24000

    def __post_init__(self):
        check_rate(self.output_rate)
        _tuple(self.sources,CaptureSource,'metadata sources',1,MAX_INSTRUMENT_ASSETS)
        _tuple(self.programs,MetadataProgram,'metadata programs',1,MAX_INSTRUMENTS)
        names={s.name for s in self.sources}
        if len(names)!=len(self.sources) or len({p.name for p in self.programs})!=len(self.programs):
            raise SequenceError('duplicate capture source or program name')
        if sum(len(p.zones) for p in self.programs)>MAX_TOTAL_ZONES:
            raise AudioLimitError('metadata bank exceeds combined zone budget')
        if {z.source for p in self.programs for z in p.zones}!=names:
            raise SequenceError('metadata source declarations must exactly match capture zones')

    def encode(self):
        raw=_json({'format':FORMAT,**asdict(self)})
        if len(raw)>MAX_PLAN_BYTES:raise AudioLimitError('metadata capture plan exceeds byte budget')
        return raw

    @property
    def sha256(self):return sha256(self.encode()).hexdigest()


def parse_metadata_bank_plan(data:bytes)->MetadataBankPlan:
    if type(data) is not bytes or not 1<=len(data)<=MAX_PLAN_BYTES:
        raise AudioLimitError('invalid metadata capture plan byte count')
    obj=_object(_decode(data),{'format','sources','programs'},{'output_rate'},'metadata capture plan')
    if obj['format']!=FORMAT:raise SequenceError('unsupported metadata capture plan')
    sources=tuple(CaptureSource(**_object(row,{'name','wav_sha256'},set(),'capture source'))
        for row in _array(obj['sources'],MAX_INSTRUMENT_ASSETS,'capture sources'))
    programs=[]
    for value in _array(obj['programs'],MAX_INSTRUMENTS,'metadata programs'):
        p=_object(value,{'name','zones'},{'gain','velocity_exponent','bend_range_cents'},'metadata program')
        zones=[]
        for raw in _array(p['zones'],MAX_INSTRUMENT_ZONES,'metadata zones'):
            row=dict(_object(raw,{'name','source'},set(MetadataZone.__dataclass_fields__)-{'name','source'},'metadata zone'))
            if 'envelope' in row:
                row['envelope']=VoiceEnvelope(**_object(row['envelope'],set(),set(VoiceEnvelope.__dataclass_fields__),'metadata envelope'))
            zones.append(MetadataZone(**row))
        programs.append(MetadataProgram(**{**p,'zones':tuple(zones)}))
    return MetadataBankPlan(sources,tuple(programs),obj.get('output_rate',24000))


@dataclass(frozen=True,slots=True)
class CaptureGeometry:
    program:str
    zone:InstrumentZone
    wav_sha256:str
    pcm_payload_sha256:str
    root_from_metadata:bool
    selected_loop_id:int|None
    cue_range:tuple[int|None,int|None]
    region_cue:int|None
    source_sample_rate:int
    output_sample_rate:int


def _resolve_zone(program:str,zone:MetadataZone,source:InspectedWavMetadata,output_rate:int)->CaptureGeometry:
    if zone.root_mode=='metadata':
        if source.sampler is None:raise SequenceError('metadata root selection requires a WAV smpl chunk')
        root=source.sampler.unity_note
        # WAV pitch fraction describes recording pitch ABOVE its unity note.
        # A playback correction to equal temperament therefore has the
        # opposite sign; this is not a measured pitch-calibration claim.
        tune=zone.tuning_cents-source.sampler.pitch_cents
    else:
        root=zone.root_note;tune=zone.tuning_cents
    if zone.region_cue is not None:
        start=source.cues.frame(zone.region_cue)
        selected=next((r for r in source.cues.regions if r.id==zone.region_cue),None)
        if selected is None or not selected.frames:raise SequenceError('selected cue has no nonempty labeled region')
        stop=start+selected.frames
    else:
        start=source.cues.frame(zone.start_cue) if zone.start_cue is not None else zone.start_frame if zone.start_frame is not None else 0
        stop=source.cues.frame(zone.stop_cue) if zone.stop_cue is not None else zone.stop_frame if zone.stop_frame is not None else source.info.frames
    _integer(start,'resolved zone start',0,source.info.frames-1)
    _integer(stop,'resolved zone stop',start+1,source.info.frames)
    loop=None
    if zone.loop_id is not None:
        if source.sampler is None:raise SequenceError('selected sampler loop requires a WAV smpl chunk')
        selected=next((r for r in source.sampler.loops if r.cue_id==zone.loop_id),None)
        if selected is None:raise SequenceError('unknown selected WAV sampler loop')
        if selected.mode=='backward' or selected.fraction or selected.play_count:
            raise SequenceError('selected WAV loop uses unsupported backward, fractional or finite-repeat semantics')
        loop=SampleLoop(selected.start,selected.stop,selected.mode,zone.loop_crossfade,zone.loop_release_mode)
    converted=InstrumentZone(zone.name,zone.source,start,stop,root,zone.key_low,zone.key_high,zone.velocity_low,
        zone.velocity_high,tune,zone.gain,zone.pan,zone.envelope,loop,zone.alternate_group,zone.reverse,
        zone.interpolation,zone.trigger,zone.choke_group,zone.choke_fade)
    return CaptureGeometry(program,converted,source.source_sha256,source.pcm_payload_sha256,zone.root_mode=='metadata',
        zone.loop_id,(zone.start_cue,zone.stop_cue),zone.region_cue,source.info.sample_rate,output_rate)


@dataclass(frozen=True,slots=True)
class MetadataCapturePreflight:
    plan_sha256:str
    sources:tuple[tuple[str,InspectedWavMetadata],...]
    zones:tuple[CaptureGeometry,...]
    decoded_pcm_bytes:int

    def summary(self,*,include_metadata=False):
        result={'protocol':'sonumio-wav-metadata-capture-preflight-v1','plan_sha256':self.plan_sha256,
            'decoded_pcm_bytes':self.decoded_pcm_bytes,'zones':[asdict(z) for z in self.zones],
            'source_rights_verified':False,'pcm_allocated':False}
        if include_metadata:result['sources']={name:info.summary() for name,info in self.sources}
        return result


def preflight_metadata_capture(plan:MetadataBankPlan,payloads:Mapping[str,bytes])->MetadataCapturePreflight:
    if type(plan) is not MetadataBankPlan or not isinstance(payloads,Mapping) or set(payloads)!={s.name for s in plan.sources}:
        raise SequenceError('capture payloads must exactly match the declared WAV sources')
    payloads=dict(payloads)
    if any(type(v) is not bytes for v in payloads.values()) or sum(len(v) for v in payloads.values())>MAX_CAPTURE_WAV_BYTES:
        raise AudioLimitError('capture WAV bytes exceed aggregate budget')
    inspected={};total=0
    for source in plan.sources:
        report=inspect_wav_metadata(payloads[source.name],expected_sha256=source.wav_sha256)
        size=report.info.frames*report.info.channels*4
        if report.info.channels not in (1,2) or size>MAX_ASSET_BYTES:
            raise AudioLimitError('capture source exceeds portable mono/stereo PCM geometry')
        total+=size
        if total>MAX_INSTRUMENT_ASSET_BYTES:raise AudioLimitError('capture decoded PCM exceeds aggregate budget')
        inspected[source.name]=report
    zones=tuple(_resolve_zone(p.name,z,inspected[z.source],plan.output_rate) for p in plan.programs for z in p.zones)
    return MetadataCapturePreflight(plan.sha256,tuple(inspected.items()),zones,total)


@dataclass(frozen=True,slots=True)
class MetadataCaptureResult:
    selection:BankSelection
    preflight:MetadataCapturePreflight

    def summary(self):
        result=self.preflight.summary()
        result.update(protocol='sonumio-wav-metadata-capture-v1',pcm_allocated=True,bank_sha256=self.selection.digest,
            source_count=len(self.selection.bank.assets),source_identities=[asdict(s) for s in self.selection.bank.assets])
        return result


def import_metadata_bank(plan:MetadataBankPlan,payloads:Mapping[str,bytes])->MetadataCaptureResult:
    if not isinstance(payloads,Mapping):raise SequenceError('expected WAV payload mapping')
    # Freeze the mapping before preflight so replacing a caller's binding
    # cannot change which immutable bytes get decoded in the second stage.
    snapshot=dict(payloads)
    preflight=preflight_metadata_capture(plan,snapshot)
    sources={s.name:decode_wav_bytes(snapshot[s.name]) for s in plan.sources}
    assets=tuple(SourceIdentity.from_audio(name,audio) for name,audio in sources.items())
    programs=tuple(InstrumentProgram(p.name,tuple(z.zone for z in preflight.zones if z.program==p.name),
        p.gain,p.velocity_exponent,p.bend_range_cents) for p in plan.programs)
    selection=BankSelection(InstrumentBank(assets,programs),sources)
    return MetadataCaptureResult(selection,preflight)
