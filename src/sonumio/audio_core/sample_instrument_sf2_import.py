"""Explicit subset conversion of local SoundFont presets into source-bound banks.

Supported: mono PCM16, preset/instrument global and local zones, intersected
key/velocity ranges, signed sample offsets, root and tuning, pan, attenuation,
continuous loops, approximate volume envelopes and exclusive groups. Other
operations require named loss acknowledgements or fail closed. This is not
an SF2-compatible synthesis engine or permission to distribute source audio.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
from typing import Mapping
from hashlib import sha256
import math
import numpy as np

from .contracts import AudioBuffer,check_rate,make_buffer
from .errors import AudioIntegrityError,AudioLimitError,AudioFormatError
from .sample_instrument_library import BankSelection
from .sample_instrument_model import (InstrumentBank,InstrumentProgram,InstrumentZone,SampleLoop,VoiceEnvelope,
    MAX_INSTRUMENTS,MAX_INSTRUMENT_ASSETS,MAX_INSTRUMENT_ASSET_BYTES,MAX_TOTAL_ZONES,MAX_INSTRUMENT_ZONES)
from .sample_instrument_sf2 import SoundFont,Sample,Bag,Generator,GEN_INSTRUMENT,GEN_SAMPLE,GEN_KEY_RANGE,GEN_VEL_RANGE,parse_soundfont
from .sample_sequence import SequenceError,_integer,_label,_number,_tuple
from .sample_sequence_project import SourceIdentity,_sha,_decode,_json,MAX_ASSET_BYTES
from .sample_sequence_io import _object,_array

FORMAT='sonumio-sf2-import-v1'
MAX_PLAN_BYTES=65536
MAX_EXPANSION=16384
RANGE_OPS={GEN_KEY_RANGE,GEN_VEL_RANGE}
ABSOLUTE_OPS={53,54,57,58}
OFFSET_OPS={0,1,2,3,4,12,45,50}
ADDITIVE_OPS={17,33,34,35,36,37,38,48,51,52}
SUPPORTED_INSTRUMENT=RANGE_OPS|ABSOLUTE_OPS|OFFSET_OPS|ADDITIVE_OPS|{56}
SUPPORTED_PRESET=RANGE_OPS|ADDITIVE_OPS|{41}
ALWAYS_APPROXIMATIONS=('default-modulators-omitted','volume-envelope-linearized','velocity-law-approximated','default-filter-omitted')


@dataclass(frozen=True,slots=True)
class PresetBinding:
    bank:int
    program:int
    name:str

    def __post_init__(self):
        _integer(self.bank,'SoundFont bank',0,128);_integer(self.program,'SoundFont program',0,127);_label(self.name,'destination program')


@dataclass(frozen=True,slots=True)
class SoundFontImportPlan:
    source_sha256:str
    bindings:tuple[PresetBinding,...]
    output_rate:int=24000
    interpolation:str='sinc16'
    accepted_losses:tuple[str,...]=()

    def __post_init__(self):
        _sha(self.source_sha256);_tuple(self.bindings,PresetBinding,'SoundFont preset mappings',1,MAX_INSTRUMENTS)
        if len({b.name for b in self.bindings})!=len(self.bindings) or len({(b.bank,b.program) for b in self.bindings})!=len(self.bindings):
            raise SequenceError('duplicate SoundFont import binding')
        check_rate(self.output_rate)
        if self.interpolation not in ('nearest','linear','sinc16','sinc32'):raise SequenceError('invalid SoundFont playback interpolation')
        if type(self.accepted_losses) is not tuple or len(self.accepted_losses)>128 or len(set(self.accepted_losses))!=len(self.accepted_losses):
            raise SequenceError('expected unique explicit SoundFont loss names')
        for loss in self.accepted_losses:_label(loss,'SoundFont loss name')

    def encode(self):return _json({'format':FORMAT,**asdict(self)})


def parse_soundfont_import(data:bytes)->SoundFontImportPlan:
    if type(data) is not bytes or not 1<=len(data)<=MAX_PLAN_BYTES:raise AudioLimitError('invalid SoundFont import plan byte count')
    row=_object(_decode(data),{'format','source_sha256','bindings'},{'output_rate','interpolation','accepted_losses'},'SoundFont import plan')
    if row['format']!=FORMAT:raise SequenceError('unsupported SoundFont import plan')
    bindings=tuple(PresetBinding(**_object(x,{'bank','program','name'},set(),'SoundFont preset binding')) for x in _array(row['bindings'],MAX_INSTRUMENTS,'preset bindings'))
    return SoundFontImportPlan(row['source_sha256'],bindings,row.get('output_rate',24000),row.get('interpolation','sinc16'),tuple(_array(row.get('accepted_losses',[]),128,'accepted losses')))


@dataclass(frozen=True,slots=True)
class ImportedZone:
    program:str
    preset_bank:int
    preset_program:int
    instrument_index:int
    sample_index:int
    source_start:int
    source_stop:int
    zone:InstrumentZone


@dataclass(frozen=True,slots=True)
class SoundFontImportResult:
    selection:BankSelection
    source_sha256:str
    rows:tuple[ImportedZone,...]
    losses:tuple[str,...]

    def summary(self,*,include_zones=False):
        result={'protocol':'sonumio-sf2-import-report-v1','source_sha256':self.source_sha256,'bank_sha256':self.selection.digest,
            'programs':[p.name for p in self.selection.bank.programs],'assets':len(self.selection.bank.assets),'zones':len(self.rows),
            'accepted_losses':list(self.losses),'source_rights_verified':False,'soundfont_playback_equivalent':False}
        if include_zones:result['zone_rows']=[asdict(r) for r in self.rows]
        return result


def _split(bags,reference):
    return (bags[0],bags[1:]) if reference not in bags[0].values else (None,bags)


def _overlay(global_bag,local_bag):
    # A local operator overrides its corresponding global operator at the
    # same level. Preset/instrument ranges are intersected separately.
    return {**({} if global_bag is None else global_bag.values),**local_bag.values}


def _losses(bags,level,supported,losses):
    for bag in bags:
        if bag is None:continue
        if bag.modulators:losses.add(f'{level}-custom-modulators-omitted')
        for g in bag.generators:
            if g.operator not in supported:losses.add(f'{level}-generator-{g.operator}-omitted')


def _range(preset,instrument,operator):
    p=preset[operator].range if operator in preset else (0,127)
    i=instrument[operator].range if operator in instrument else (0,127)
    return max(p[0],i[0]),min(p[1],i[1])


def _signed(table,key,default=0):return table[key].signed if key in table else default


def _combined(preset,instrument,key,default=0):return _signed(instrument,key,default)+_signed(preset,key)


def _offset(instrument,small,large):return _signed(instrument,small)+32768*_signed(instrument,large)


def _timecents(value,rate):
    if value<=-32768:return 0
    if not -12000<=value<=8000:raise SequenceError('SoundFont envelope timecents outside supported range')
    return int(math.floor(rate*2**(value/1200)+.5))


def _zone_geometry(sample:Sample,table,frame_count):
    start=sample.start+_offset(table,0,4);stop=sample.stop+_offset(table,1,12)
    ls=sample.loop_start+_offset(table,2,45);le=sample.loop_stop+_offset(table,3,50)
    # Do not allow a zone offset to read another declared sample's PCM.
    if not sample.start<=start<stop<=sample.stop<=frame_count:
        raise AudioFormatError('SoundFont sample offsets exceed declared sample range')
    return start,stop,ls,le


def _convert_zone(preset,inst,sample,sample_index,zone_name,source_name,frame_count,plan,losses):
    key_low,key_high=_range(preset,inst,GEN_KEY_RANGE);vel_low,vel_high=_range(preset,inst,GEN_VEL_RANGE)
    vel_low=max(1,vel_low)
    if key_low>key_high or vel_low>vel_high:return None
    if sample.kind!=1:raise SequenceError('selected SoundFont sample is not ordinary mono PCM; linked/stereo/ROM import unsupported')
    check_rate(sample.sample_rate)
    root=inst[58].amount if 58 in inst else sample.root_key
    _integer(root,'SoundFont root key',0,127)
    if 56 in inst and inst[56].signed!=100:
        losses.add('nonstandard-scale-tuning-omitted')
    start,stop,ls,le=_zone_geometry(sample,inst,frame_count)
    tuning=sample.pitch_correction+100*_combined(preset,inst,51)+_combined(preset,inst,52)
    _number(tuning,'SoundFont combined tuning',-1200,1200)
    attenuation=_combined(preset,inst,48)
    _integer(attenuation,'SoundFont combined attenuation',0,1440)
    pan=_combined(preset,inst,17)
    if not -500<=pan<=500:raise SequenceError('SoundFont combined pan outside supported range')
    # No delay stage in the target voice envelope. Default near-zero delay
    # is covered by the explicit envelope approximation acknowledgement.
    delay=_combined(preset,inst,33,-12000)
    if delay>-12000:losses.add('volume-envelope-delay-omitted')
    sustain=_combined(preset,inst,37,0)
    _integer(sustain,'SoundFont sustain attenuation',0,1440)
    env=VoiceEnvelope(*(_timecents(_combined(preset,inst,k,-12000),plan.output_rate) for k in (34,35,36)),
                      10**(-sustain/200),_timecents(_combined(preset,inst,38,-12000),plan.output_rate))
    loop=None;mode=inst[54].amount if 54 in inst else 0
    if mode not in (0,1,3):raise SequenceError('unsupported SoundFont loop mode')
    if mode==3: losses.add("release-loop-exits-at-boundary")
    if mode in (1,3):
        if not start<=ls<le<=stop:raise AudioFormatError('SoundFont adjusted loop outside selected sample region')
        loop=SampleLoop(ls-start,le-start,release_mode="exit" if mode==3 else "continuous")
    exclusive=inst[57].amount if 57 in inst else 0
    _integer(exclusive,'SoundFont exclusive class',0,127)
    zone=InstrumentZone(zone_name,source_name,0,stop-start,root,key_low,key_high,vel_low,vel_high,tuning,
        10**(-attenuation/200),pan/500,env,loop,interpolation=plan.interpolation,
        choke_group=f'exclusive-{exclusive}' if exclusive else None)
    return start,stop,zone


def import_soundfont(data:bytes,plan:SoundFontImportPlan)->SoundFontImportResult:
    if type(plan) is not SoundFontImportPlan:raise SequenceError('expected SoundFont import plan')
    sf=parse_soundfont(data)
    if sf.source_sha256!=plan.source_sha256:raise AudioIntegrityError('SoundFont source digest mismatch')
    table={(p.bank,p.program):p for p in sf.presets}
    if any((b.bank,b.program) not in table for b in plan.bindings):raise SequenceError('selected SoundFont preset not found')
    losses=set(ALWAYS_APPROXIMATIONS)
    if sf.has_24bit_extension:losses.add('24bit-low-byte-omitted')
    programs=[];rows=[];sources_meta={};expansion=0
    for binding in plan.bindings:
        preset=table[binding.bank,binding.program];pg,locals_=_split(preset.bags,GEN_INSTRUMENT);zones=[]
        _losses((pg,*locals_),'preset',SUPPORTED_PRESET,losses)
        for pb in locals_:
            p=_overlay(pg,pb);inst_index=p[GEN_INSTRUMENT].amount;instrument=sf.instruments[inst_index]
            ig,il=_split(instrument.bags,GEN_SAMPLE)
            expansion+=len(il)
            if expansion>MAX_EXPANSION:raise AudioLimitError('SoundFont zone expansion exceeds budget')
            _losses((ig,*il),'instrument',SUPPORTED_INSTRUMENT,losses)
            for ib in il:
                i=_overlay(ig,ib);sample_index=i[GEN_SAMPLE].amount;sample=sf.samples[sample_index]
                # Geometry determines deduplication identity, not a sample
                # name or unverified cross-sample pointer.
                start,stop,_,_=_zone_geometry(sample,i,sf.sample_frames)
                key=(sample_index,start,stop)
                name=sources_meta.get(key)
                if name is None:name=f'sf2-pcm-{len(sources_meta):03d}'
                result=_convert_zone(p,i,sample,sample_index,f'z-{len(zones):03d}',name,sf.sample_frames,plan,losses)
                if result is None:continue
                start,stop,zone=result
                sources_meta[key]=name;zones.append(zone)
                rows.append(ImportedZone(binding.name,binding.bank,binding.program,inst_index,sample_index,start,stop,zone))
                if len(zones)>MAX_INSTRUMENT_ZONES or len(rows)>MAX_TOTAL_ZONES or len(sources_meta)>MAX_INSTRUMENT_ASSETS:
                    raise AudioLimitError('SoundFont import exceeds instrument bank geometry')
        if not zones:raise SequenceError('selected SoundFont preset has no supported playable zone')
        programs.append(InstrumentProgram(binding.name,tuple(zones),velocity_exponent=1.))
    missing=losses-set(plan.accepted_losses)
    if missing:raise SequenceError('SoundFont import requires explicit acceptance: '+', '.join(sorted(missing)))
    # Verify aggregate decoded geometry before allocating float32 PCM.
    byte_counts=[(stop-start)*4 for _,start,stop in sources_meta]
    if any(n>MAX_ASSET_BYTES for n in byte_counts) or sum(byte_counts)>MAX_INSTRUMENT_ASSET_BYTES:
        raise AudioLimitError('SoundFont decoded PCM exceeds asset budgets')
    raw=np.frombuffer(sf.sample_data,dtype='<i2');sources={};assets=[]
    for (sample_index,start,stop),name in sources_meta.items():
        audio=make_buffer((raw[start:stop].astype(np.float32)/32768.).astype(np.float32),sf.samples[sample_index].sample_rate)
        sources[name]=audio;assets.append(SourceIdentity.from_audio(name,audio))
    selection=BankSelection(InstrumentBank(tuple(assets),tuple(programs)),sources)
    return SoundFontImportResult(selection,sf.source_sha256,tuple(rows),tuple(sorted(losses)))
