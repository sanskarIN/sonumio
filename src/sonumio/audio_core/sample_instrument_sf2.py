"""Bounded, offline inspection of SoundFont 2 RIFF banks.

This parser reads the standard 16-bit sample and hydra tables without
loading external plugins or interpreting executable content. Import into
Sonumio is a separate opt-in subset conversion. File names and bank text
are display metadata, never filesystem paths. Rights are not inferred.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from hashlib import sha256
import struct

from .errors import AudioFormatError, AudioLimitError
from .sample_sequence import SequenceError, _integer

MAX_SF2_BYTES=64*1024*1024
MAX_CHUNKS=256
MAX_PRESETS=512
MAX_INSTRUMENTS=1024
MAX_SAMPLES=4096
MAX_BAGS=16384
MAX_GENERATORS=65536
MAX_MODULATORS=16384
MAX_INFO_BYTES=65536
HYDRA=(b'phdr',b'pbag',b'pmod',b'pgen',b'inst',b'ibag',b'imod',b'igen',b'shdr')
GEN_INSTRUMENT=41
GEN_SAMPLE=53
GEN_KEY_RANGE=43
GEN_VEL_RANGE=44


@dataclass(frozen=True,slots=True)
class Chunk:
    name:bytes
    start:int
    stop:int


def chunks(data:bytes,start:int,stop:int)->tuple[Chunk,...]:
    rows=[];pos=start
    while pos<stop:
        if stop-pos<8:raise AudioFormatError('truncated SoundFont chunk header')
        name,size=struct.unpack_from('<4sI',data,pos)
        if any(c<32 or c>126 for c in name):raise AudioFormatError('invalid SoundFont FourCC')
        begin=pos+8;end=begin+size
        if end+(size&1)>stop:raise AudioFormatError('SoundFont chunk exceeds container')
        if size&1 and data[end]!=0:raise AudioFormatError('nonzero SoundFont RIFF padding')
        rows.append(Chunk(name,begin,end))
        if len(rows)>MAX_CHUNKS:raise AudioLimitError('too many SoundFont chunks')
        pos=end+(size&1)
    if pos!=stop:raise AudioFormatError('SoundFont chunk boundary mismatch')
    return tuple(rows)


def _unique(rows):
    result={}
    for row in rows:
        if row.name in result:raise AudioFormatError('duplicate SoundFont table')
        result[row.name]=row
    return result


def _name(raw):
    # SoundFont names are fixed-size byte fields, not paths or identifiers.
    return raw.split(b'\0',1)[0].decode('latin-1')


def _records(data,row,fmt,maximum,minimum=1):
    size=struct.calcsize(fmt);length=row.stop-row.start
    if length%size:raise AudioFormatError('misaligned SoundFont hydra record table')
    count=length//size
    if not minimum<=count<=maximum:raise AudioLimitError('SoundFont record count outside budget')
    return tuple(struct.iter_unpack(fmt,memoryview(data)[row.start:row.stop]))


@dataclass(frozen=True,slots=True)
class Generator:
    operator:int
    amount:int

    @property
    def signed(self):return self.amount if self.amount<32768 else self.amount-65536

    @property
    def range(self):return self.amount&255,self.amount>>8


@dataclass(frozen=True,slots=True)
class Modulator:
    source:int
    destination:int
    amount:int
    amount_source:int
    transform:int


@dataclass(frozen=True,slots=True)
class Bag:
    generators:tuple[Generator,...]
    modulators:tuple[Modulator,...]

    @property
    def values(self):return {g.operator:g for g in self.generators}


@dataclass(frozen=True,slots=True)
class Preset:
    name:str
    program:int
    bank:int
    bags:tuple[Bag,...]


@dataclass(frozen=True,slots=True)
class Instrument:
    name:str
    bags:tuple[Bag,...]


@dataclass(frozen=True,slots=True)
class Sample:
    name:str
    start:int
    stop:int
    loop_start:int
    loop_stop:int
    sample_rate:int
    root_key:int
    pitch_correction:int
    link:int
    kind:int

    @property
    def frames(self):return self.stop-self.start


@dataclass(frozen=True,slots=True)
class SoundFont:
    source_sha256:str
    source_bytes:int
    version:tuple[int,int]
    info:tuple[tuple[str,str],...]
    samples:tuple[Sample,...]
    presets:tuple[Preset,...]
    instruments:tuple[Instrument,...]
    sample_data:bytes
    has_24bit_extension:bool

    @property
    def sample_frames(self):return len(self.sample_data)//2

    def summary(self,*,include_samples=False):
        result={'protocol':'sonumio-soundfont-inspection-v1','source_sha256':self.source_sha256,
            'source_bytes':self.source_bytes,'version':list(self.version),'info':dict(self.info),
            'sample_frames':self.sample_frames,'sample_count':len(self.samples),'instrument_count':len(self.instruments),
            'preset_count':len(self.presets),'has_24bit_extension':self.has_24bit_extension,
            'presets':[{'name':p.name,'bank':p.bank,'program':p.program,'bags':len(p.bags)} for p in self.presets],
            'rights_verified':False,'rendered':False}
        if include_samples:result['samples']=[asdict(s) for s in self.samples]
        return result


def _bags(raw_bags,raw_gens,raw_mods,*,reference,reference_count):
    # Terminal table records are excluded from actual bags. All generator
    # and modulator rows must be assigned exactly once; no hidden prefix.
    if raw_bags[0]!=(0,0) or raw_bags[-1]!=(len(raw_gens)-1,len(raw_mods)-1):
        raise AudioFormatError('SoundFont bag table does not cover complete generator/modulator tables')
    if raw_gens[-1]!=(0,0) or raw_mods[-1]!=(0,0,0,0,0):
        raise AudioFormatError('invalid SoundFont terminal generator or modulator')
    result=[]
    for (g,m),(ge,me) in zip(raw_bags,raw_bags[1:]):
        if not 0<=g<=ge<len(raw_gens) or not 0<=m<=me<len(raw_mods):
            raise AudioFormatError('nonmonotonic SoundFont bag indices')
        generators=tuple(Generator(*r) for r in raw_gens[g:ge])
        mods=tuple(Modulator(*r) for r in raw_mods[m:me])
        operators=[r.operator for r in generators]
        if len(set(operators))!=len(operators) or any(op>59 for op in operators):
            raise AudioFormatError('invalid or duplicate SoundFont generator operator')
        if reference in operators:
            if operators[-1]!=reference or generators[-1].amount>=reference_count:
                raise AudioFormatError('invalid or nonterminal SoundFont zone reference')
        for kind in (GEN_KEY_RANGE,GEN_VEL_RANGE):
            if kind in operators:
                lo,hi=generators[operators.index(kind)].range
                if not 0<=lo<=hi<=127:raise AudioFormatError('invalid SoundFont generator range')
        result.append(Bag(generators,mods))
    return tuple(result)


def _zone_groups(headers,bags,*,index_column,reference):
    indices=[row[index_column] for row in headers]
    if indices[0]!=0 or indices[-1]!=len(bags) or any(a>=b for a,b in zip(indices,indices[1:])):
        raise AudioFormatError('invalid SoundFont header bag ranges')
    groups=[]
    for begin,end in zip(indices,indices[1:]):
        rows=bags[begin:end]
        globals_=[i for i,b in enumerate(rows) if reference not in b.values]
        if globals_ not in ([],[0]) or len(rows)==len(globals_):
            raise AudioFormatError('SoundFont zones require local references and optional first global zone')
        groups.append(rows)
    return tuple(groups)


def parse_soundfont(data:bytes)->SoundFont:
    if type(data) is not bytes or not 12<=len(data)<=MAX_SF2_BYTES:
        raise AudioLimitError('invalid bounded SoundFont byte count')
    if data[:4]!=b'RIFF' or data[8:12]!=b'sfbk' or struct.unpack_from('<I',data,4)[0]!=len(data)-8:
        raise AudioFormatError('expected complete little-endian RIFF SoundFont bank')
    groups={}
    for row in chunks(data,12,len(data)):
        if row.name!=b'LIST' or row.stop-row.start<4:raise AudioFormatError('SoundFont requires LIST containers')
        name=data[row.start:row.start+4]
        if name in groups or name not in (b'INFO',b'sdta',b'pdta'):raise AudioFormatError('unexpected SoundFont LIST type')
        groups[name]=_unique(chunks(data,row.start+4,row.stop))
    if set(groups)!={b'INFO',b'sdta',b'pdta'}:raise AudioFormatError('missing SoundFont LIST')
    info=groups[b'INFO'];sample_chunks=groups[b'sdta'];hydra=groups[b'pdta']
    if b'ifil' not in info or info[b'ifil'].stop-info[b'ifil'].start!=4:raise AudioFormatError('missing SoundFont version')
    version=struct.unpack_from('<HH',data,info[b'ifil'].start)
    if version[0]!=2 or version[1]>4:raise AudioFormatError('unsupported SoundFont version')
    if sum(r.stop-r.start for r in info.values())>MAX_INFO_BYTES:raise AudioLimitError('SoundFont INFO exceeds budget')
    metadata=tuple((key.decode('ascii'),_name(data[r.start:r.stop])) for key,r in info.items() if key not in (b'ifil',b'iver'))
    if b'smpl' not in sample_chunks or set(sample_chunks)-{b'smpl',b'sm24'}:raise AudioFormatError('unsupported SoundFont sample container')
    sample_row=sample_chunks[b'smpl'];sample_size=sample_row.stop-sample_row.start
    if sample_size<2 or sample_size%2:raise AudioFormatError('invalid SoundFont 16-bit sample payload')
    total_frames=sample_size//2
    if b'sm24' in sample_chunks and sample_chunks[b'sm24'].stop-sample_chunks[b'sm24'].start!=total_frames:
        raise AudioFormatError('SoundFont 24-bit extension size mismatch')
    if tuple(hydra)!=HYDRA:raise AudioFormatError('missing or misordered SoundFont hydra tables')
    ph=_records(data,hydra[b'phdr'],'<20sHHHIII',MAX_PRESETS+1,2)
    pb=_records(data,hydra[b'pbag'],'<HH',MAX_BAGS+1,2)
    pm=_records(data,hydra[b'pmod'],'<HHhHH',MAX_MODULATORS+1)
    pg=_records(data,hydra[b'pgen'],'<HH',MAX_GENERATORS)
    ih=_records(data,hydra[b'inst'],'<20sH',MAX_INSTRUMENTS+1,2)
    ib=_records(data,hydra[b'ibag'],'<HH',MAX_BAGS+1,2)
    im=_records(data,hydra[b'imod'],'<HHhHH',MAX_MODULATORS+1)
    ig=_records(data,hydra[b'igen'],'<HH',MAX_GENERATORS)
    sh=_records(data,hydra[b'shdr'],'<20sIIIIIBbHH',MAX_SAMPLES+1,2)
    if (_name(ph[-1][0]),_name(ih[-1][0]),_name(sh[-1][0]))!=('EOP','EOI','EOS'):
        raise AudioFormatError('missing SoundFont hydra terminal header')
    samples=[]
    for raw in sh[:-1]:
        name,start,stop,ls,le,rate,key,correction,link,kind=raw
        if not 0<=start<stop<=total_frames or not start<=ls<=le<=stop:
            raise AudioFormatError('SoundFont sample or loop geometry exceeds PCM')
        if not 400<=rate<=192000 or key not in (*range(128),255) or not -99<=correction<=99:
            raise AudioFormatError('invalid SoundFont sample clock or pitch metadata')
        if kind&0x7fff not in (1,2,4,8):raise AudioFormatError('unsupported SoundFont sample type flag')
        if (kind&0x7fff)!=1 and link>=len(sh)-1:raise AudioFormatError('SoundFont sample link outside table')
        samples.append(Sample(_name(name),start,stop,ls,le,rate,key,correction,link,kind))
    preset_bags=_bags(pb,pg,pm,reference=GEN_INSTRUMENT,reference_count=len(ih)-1)
    inst_bags=_bags(ib,ig,im,reference=GEN_SAMPLE,reference_count=len(samples))
    preset_groups=_zone_groups(ph,preset_bags,index_column=3,reference=GEN_INSTRUMENT)
    inst_groups=_zone_groups(ih,inst_bags,index_column=1,reference=GEN_SAMPLE)
    presets=[];seen=set()
    for raw,bags in zip(ph[:-1],preset_groups):
        name,program,bank,*_=raw
        if not 0<=program<=127 or not 0<=bank<=128 or (bank,program) in seen:
            raise AudioFormatError('invalid or duplicate SoundFont preset address')
        seen.add((bank,program));presets.append(Preset(_name(name),program,bank,bags))
    instruments=tuple(Instrument(_name(raw[0]),bags) for raw,bags in zip(ih[:-1],inst_groups))
    return SoundFont(sha256(data).hexdigest(),len(data),version,metadata,tuple(samples),tuple(presets),instruments,
                     data[sample_row.start:sample_row.stop],b'sm24' in sample_chunks)
