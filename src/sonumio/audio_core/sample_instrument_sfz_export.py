"""Portable SFZ delivery for a strictly representable subset of instrument banks.

Each selected program becomes an ordinary SFZ text referencing canonical
relative WAV member names. Native source geometry is retained, but integer
quantization and external sampler behavior are not lossless. Unsupported
native controls fail closed; the caller acknowledges the remaining semantic
losses. The verifier never extracts archive members or follows SFZ paths.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from io import BytesIO
import math
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
import zipfile

import numpy as np

from .contracts import check_rate
from .dither import QuantizationSettings
from .errors import AudioFormatError, AudioIntegrityError, AudioLimitError
from .sample_instrument_library import BankSelection, select_bank_programs
from .sample_instrument_model import (InstrumentBank, InstrumentProgram, InstrumentZone, MAX_INSTRUMENTS,
    MAX_INSTRUMENT_ASSETS, MAX_INSTRUMENT_ASSET_BYTES, MAX_INSTRUMENT_ZONES)
from .sample_instrument_sfz import MAX_SFZ_BYTES, parse_sfz
from .sample_instrument_sfz_import import (BASE_LOSSES, SFZBinding, SFZImportPlan, import_sfz,
    parse_sfz_import)
from .sample_sequence import SequenceError, _integer, _label, _number
from .sample_sequence_bundle import (_atomic_publish, _checked_zip_members, _member, _read_local_bytes,
    _read_member, _validate_container)
from .sample_sequence_io import _array, _object
from .sample_sequence_project import SourceIdentity, _decode, _json, _sha
from .waveio import decode_wav_bytes, encode_wav_bytes, inspect_wav_bytes

PLAN_FORMAT = 'sonumio-sfz-export-plan-v1'
FORMAT = 'sonumio-sfz-export-archive-v1'
MANIFEST = 'export.json'
MAX_PLAN_BYTES = 128 * 1024
MAX_INDEX_BYTES = 2 * 1024 * 1024
MAX_EXPORT_BYTES = MAX_INSTRUMENT_ASSET_BYTES + MAX_INSTRUMENTS * MAX_SFZ_BYTES + MAX_INDEX_BYTES + 1024 * 1024
MAX_GAIN = 10**(6/20)
BASE_EXPORT_LOSSES = ('integer-pcm-quantization', 'external-envelope-and-velocity-law',
    'external-pitch-interpolation-and-pan', 'native-zone-identities-not-in-sfz', 'external-bend-range-defaults')


def _unique_names(values, label, maximum):
    if type(values) is not tuple or not 1 <= len(values) <= maximum:
        raise SequenceError(f'expected bounded {label} tuple')
    for name in values:
        _label(name, label)
    if len(set(values)) != len(values):
        raise SequenceError(f'duplicate {label}')


@dataclass(frozen=True, slots=True)
class SFZExportPlan:
    bank_sha256: str
    programs: tuple[str, ...]
    output_rate: int = 24000
    bits: int = 24
    dither_seed: int | None = None
    allow_clipping: bool = False
    accepted_losses: tuple[str, ...] = ()

    def __post_init__(self):
        _sha(self.bank_sha256)
        _unique_names(self.programs, 'selected program', MAX_INSTRUMENTS)
        check_rate(self.output_rate)
        QuantizationSettings(self.bits, self.dither_seed is not None, self.dither_seed)
        if type(self.allow_clipping) is not bool:
            raise SequenceError('allow_clipping must be Boolean')
        if type(self.accepted_losses) is not tuple or len(self.accepted_losses)>32:
            raise SequenceError('invalid export loss acknowledgements')
        if self.accepted_losses:
            _unique_names(self.accepted_losses, 'export loss', 32)
        if tuple(sorted(self.accepted_losses)) != self.accepted_losses:
            raise SequenceError('export loss acknowledgements must be sorted')

    def encode(self):
        return _json({'format':PLAN_FORMAT, **asdict(self)})

    @property
    def sha256(self):
        return sha256(self.encode()).hexdigest()

    def quantization(self, index):
        _integer(index, 'asset index', 0, MAX_INSTRUMENT_ASSETS-1)
        seed = self.dither_seed
        if seed is not None:
            seed = int.from_bytes(sha256(f'sonumio-sfz-dither-v1:{seed}:{index}'.encode()).digest()[:4], 'big')
        return QuantizationSettings(self.bits, seed is not None, seed)


def parse_sfz_export(data: bytes) -> SFZExportPlan:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_PLAN_BYTES:
        raise AudioLimitError('invalid SFZ export plan byte count')
    row = dict(_object(_decode(data), {'format','bank_sha256','programs'},
        {'output_rate','bits','dither_seed','allow_clipping','accepted_losses'}, 'SFZ export plan'))
    if row.pop('format') != PLAN_FORMAT:
        raise SequenceError('unsupported SFZ export plan')
    row['programs'] = tuple(_array(row['programs'], MAX_INSTRUMENTS, 'selected programs'))
    row['accepted_losses'] = tuple(_array(row.get('accepted_losses',[]), 32, 'export losses'))
    return SFZExportPlan(**row)


def _wav_path(index):
    return f'samples/{index:03d}.wav'


def _sfz_path(index):
    return f'program-{index:03d}.sfz'


def _decimal(value):
    # Use non-exponent ASCII because the subset accepts ordinary decimals.
    # Nine fractional digits preserve frame durations at all supported clocks.
    text = f'{float(value):.9f}'.rstrip('0').rstrip('.')
    return '0' if text in ('','-0') else text


def _duration(frames, rate):
    if frames > 30*rate:
        raise SequenceError('SFZ envelope stage exceeds 30-second interchange bound')
    return _decimal(frames/rate)


def _group_zones(program):
    groups = {}
    for zone in program.zones:
        if zone.alternate_group is not None:
            groups.setdefault(zone.alternate_group, []).append(zone)
    result = []
    emitted = set()
    for zone in program.zones:
        group = zone.alternate_group
        if group is None:
            result.append((zone,))
        elif group not in emitted:
            emitted.add(group)
            alternatives = tuple(sorted(groups[group], key=lambda z:z.name))
            coverage = {(z.key_low,z.key_high,z.velocity_low,z.velocity_high,z.trigger) for z in alternatives}
            if len(coverage)!=1:
                raise SequenceError('SFZ export requires identical key/velocity/trigger coverage in an alternate group')
            result.append(alternatives)
    return tuple(result)


def _region_line(program, zone, token, rate, choke_ids, position, length):
    gain = program.gain*zone.gain
    if not 1e-6 <= gain <= MAX_GAIN:
        raise SequenceError('combined zone gain cannot be represented by SFZ -120..6 dB volume')
    if zone.loop and (zone.loop.mode != 'forward' or zone.loop.crossfade):
        raise SequenceError('SFZ export subset cannot preserve ping-pong or crossfaded loops')
    if zone.choke_fade:
        raise SequenceError('SFZ export subset cannot preserve explicit choke-fade frames')
    envelope = zone.envelope
    row = [('sample',token),('lokey',zone.key_low),('hikey',zone.key_high),('pitch_keycenter',zone.root_note),
        ('lovel',zone.velocity_low),('hivel',zone.velocity_high),('offset',zone.start),('end',zone.stop-1),
        ('tune',_decimal(zone.tuning_cents)),('volume',_decimal(20*math.log10(gain))),
        ('pan',_decimal(zone.pan*100)),('amp_veltrack',0 if program.velocity_exponent==0 else 100),
        ('ampeg_attack',_duration(envelope.attack,rate)),('ampeg_hold',_duration(envelope.hold,rate)),
        ('ampeg_decay',_duration(envelope.decay,rate)),('ampeg_sustain',_decimal(envelope.sustain*100)),
        ('ampeg_release',_duration(envelope.release,rate)),('trigger',zone.trigger),
        ('direction','reverse' if zone.reverse else 'forward')]
    if zone.loop is None:
        row.append(('loop_mode','no_loop'))
    else:
        row.extend((('loop_mode','loop_sustain' if zone.loop.release_mode=='exit' else 'loop_continuous'),
            ('loop_start',zone.loop.start),('loop_end',zone.loop.stop-1)))
    if zone.choke_group is not None:
        number = choke_ids[zone.choke_group]
        row.extend((('group',number),('off_by',number),('off_mode','fast')))
    if length > 1:
        row.extend((('seq_length',length),('seq_position',position)))
    return '<region> ' + ' '.join(f'{key}={value}' for key,value in row)


@dataclass(frozen=True, slots=True)
class ProgramText:
    name: str
    path: str
    data: bytes
    zone_names: tuple[str, ...]
    import_losses: tuple[str, ...]
    interpolation: str

    @property
    def sha256(self):
        return sha256(self.data).hexdigest()


def _program_text(program, path, tokens, rate):
    if program.velocity_exponent not in (0.,1.):
        raise SequenceError('SFZ export subset cannot preserve custom velocity exponent')
    if any(x != 0. for x in program.key_tuning_cents):
        raise SequenceError('SFZ export subset cannot preserve microtonal tuning')
    if program.bend_range_cents != 200.:
        raise SequenceError('SFZ export subset cannot preserve nondefault bend range')
    modes = {z.interpolation for z in program.zones}
    if len(modes)!=1:
        raise SequenceError('SFZ reimport requires one interpolation mode per program')
    choke_ids = {name:i+1 for i,name in enumerate(sorted({z.choke_group for z in program.zones if z.choke_group}))}
    lines = ['// Sonumio portable SFZ subset; consult export.json for conversion limits.']
    names = []
    losses = set(BASE_LOSSES)
    if choke_ids:
        losses.add('exclusive-cutoff-approximated')
    for group in _group_zones(program):
        lines.append('<group>')
        if len(group)>1:
            losses.add('round-robin-counter-approximated')
        for position,zone in enumerate(group,1):
            if zone.loop is not None and zone.loop.release_mode=='exit':
                losses.add('sustain-loop-exits-at-boundary')
            lines.append(_region_line(program,zone,tokens[zone.source],rate,choke_ids,position,len(group)))
            names.append(zone.name)
    data = ('\n'.join(lines)+'\n').encode('ascii')
    doc = parse_sfz(data)
    if len(doc.regions)!=len(names):
        raise AudioIntegrityError('generated SFZ text failed region accounting')
    return ProgramText(program.name,path,data,tuple(names),tuple(sorted(losses)),next(iter(modes)))


@dataclass(frozen=True, slots=True)
class SFZExportPreflight:
    plan_sha256: str
    selection: BankSelection
    texts: tuple[ProgramText, ...]
    required_losses: tuple[str, ...]
    clipping_assets: tuple[str, ...]
    estimated_wav_bytes: int

    def summary(self):
        return {'protocol':'sonumio-sfz-export-preflight-v1','plan_sha256':self.plan_sha256,
            'programs':[{'name':p.name,'path':p.path,'regions':len(p.zone_names),'sfz_sha256':p.sha256,
                'reimport_losses':p.import_losses} for p in self.texts],
            'assets':[a.name for a in self.selection.bank.assets], 'required_losses':self.required_losses,
            'clipping_assets':self.clipping_assets, 'estimated_wav_bytes':self.estimated_wav_bytes,
            'wav_encoded':False, 'rights_verified':False}


def preflight_sfz_export(selection: BankSelection, plan: SFZExportPlan) -> SFZExportPreflight:
    if type(selection) is not BankSelection or type(plan) is not SFZExportPlan:
        raise SequenceError('expected verified bank and SFZ export plan')
    if selection.digest!=plan.bank_sha256:
        raise AudioIntegrityError('SFZ export bank checksum mismatch')
    chosen = select_bank_programs(selection,plan.programs)
    tokens = {a.name:_wav_path(i) for i,a in enumerate(chosen.bank.assets)}
    texts = tuple(_program_text(program,_sfz_path(i),tokens,plan.output_rate) for i,program in enumerate(chosen.bank.programs))
    losses = set(BASE_EXPORT_LOSSES)
    for text in texts:
        losses.update(set(text.import_losses)-set(BASE_LOSSES))
    clipped = tuple(a.name for a in chosen.bank.assets if np.max(np.abs(chosen.sources[a.name].samples))>1.)
    if clipped:
        losses.add('source-clipping')
    size = sum(44+a.frames*a.channels*(plan.bits//8)+(a.frames*a.channels*(plan.bits//8)&1) for a in chosen.bank.assets)
    if size+sum(len(t.data) for t in texts)+MAX_INDEX_BYTES>MAX_EXPORT_BYTES:
        raise AudioLimitError('SFZ export exceeds archive byte budget')
    return SFZExportPreflight(plan.sha256,chosen,texts,tuple(sorted(losses)),clipped,size)


@dataclass(frozen=True, slots=True)
class SFZAssetRecord:
    path: str
    original: SourceIdentity
    decoded: SourceIdentity
    bytes_written: int
    wav_sha256: str
    maximum_error: float
    rms_error: float
    overrange_samples: int

    def __post_init__(self):
        if type(self.path) is not str or type(self.original) is not SourceIdentity or type(self.decoded) is not SourceIdentity:
            raise SequenceError('invalid SFZ WAV identity record')
        if (self.original.name,self.original.spec)!=(self.decoded.name,self.decoded.spec):
            raise SequenceError('SFZ WAV quantization must preserve source geometry')
        _integer(self.bytes_written,'SFZ WAV bytes',44,MAX_EXPORT_BYTES)
        _sha(self.wav_sha256)
        _number(self.maximum_error,'maximum WAV error',0.,float(np.finfo(np.float32).max)*2.)
        _number(self.rms_error,'RMS WAV error',0.,self.maximum_error)
        _integer(self.overrange_samples,'overrange source samples',0,self.original.frames*self.original.channels)


@dataclass(frozen=True, slots=True)
class SFZProgramRecord:
    name: str
    path: str
    bytes_written: int
    sfz_sha256: str
    zone_names: tuple[str, ...]
    import_plan: SFZImportPlan
    imported_bank_sha256: str

    def __post_init__(self):
        _label(self.name,'SFZ exported program')
        if type(self.path) is not str or type(self.import_plan) is not SFZImportPlan:
            raise SequenceError('invalid SFZ program record')
        _integer(self.bytes_written,'SFZ text bytes',1,MAX_SFZ_BYTES)
        _sha(self.sfz_sha256);_sha(self.imported_bank_sha256)
        _unique_names(self.zone_names,'export zone name',MAX_INSTRUMENT_ZONES)
        if self.import_plan.source_sha256!=self.sfz_sha256 or self.import_plan.program!=self.name:
            raise SequenceError('SFZ reimport plan does not bind the exported text and program')

    def object(self):
        row = asdict(self)
        row['import_plan'] = _decode(self.import_plan.encode())
        return row


@dataclass(frozen=True, slots=True)
class SFZExportIndex:
    plan: SFZExportPlan
    assets: tuple[SFZAssetRecord, ...]
    programs: tuple[SFZProgramRecord, ...]
    required_losses: tuple[str, ...]

    def __post_init__(self):
        if type(self.plan) is not SFZExportPlan:
            raise SequenceError('invalid SFZ export index plan')
        if (type(self.assets) is not tuple or not 1<=len(self.assets)<=MAX_INSTRUMENT_ASSETS or
            any(type(a) is not SFZAssetRecord for a in self.assets)):
            raise SequenceError('invalid SFZ asset records')
        if (type(self.programs) is not tuple or not 1<=len(self.programs)<=MAX_INSTRUMENTS or
            any(type(p) is not SFZProgramRecord for p in self.programs)):
            raise SequenceError('invalid SFZ program records')
        if tuple(a.path for a in self.assets)!=tuple(_wav_path(i) for i in range(len(self.assets))):
            raise SequenceError('noncanonical SFZ asset paths')
        if tuple(p.path for p in self.programs)!=tuple(_sfz_path(i) for i in range(len(self.programs))):
            raise SequenceError('noncanonical SFZ text paths')
        if set(p.name for p in self.programs)!=set(self.plan.programs) or len(self.programs)!=len(self.plan.programs):
            raise SequenceError('SFZ program records differ from plan')
        if len({a.original.name for a in self.assets})!=len(self.assets):
            raise SequenceError('duplicate SFZ asset names')
        if sum(a.decoded.spec.byte_count for a in self.assets)>MAX_INSTRUMENT_ASSET_BYTES:
            raise AudioLimitError('SFZ decoded asset bytes exceed bank budget')
        if self.required_losses!=self.plan.accepted_losses:
            raise SequenceError('SFZ archive requires exact loss acknowledgements')
        loss_set=set(BASE_EXPORT_LOSSES)
        if any(a.overrange_samples for a in self.assets):
            if not self.plan.allow_clipping:
                raise SequenceError('SFZ archive records unapproved clipping')
            loss_set.add('source-clipping')
        by_path = {a.path:a.decoded for a in self.assets}
        used = set()
        for p in self.programs:
            if p.import_plan.output_rate!=self.plan.output_rate:
                raise SequenceError('SFZ import/output envelope clock mismatch')
            loss_set.update(set(p.import_plan.accepted_losses)-set(BASE_LOSSES))
            for binding in p.import_plan.bindings:
                if by_path.get(binding.token)!=binding.identity:
                    raise AudioIntegrityError('SFZ import binding differs from verified asset record')
                used.add(binding.token)
        if used!=set(by_path) or tuple(sorted(loss_set))!=self.required_losses:
            raise SequenceError('SFZ index dependencies or conversion losses disagree')

    def encode(self):
        raw=_json({'format':FORMAT,'plan':_decode(self.plan.encode()),'assets':[asdict(a) for a in self.assets],
            'programs':[p.object() for p in self.programs],'required_losses':self.required_losses})
        if len(raw)>MAX_INDEX_BYTES:
            raise AudioLimitError('SFZ export index exceeds manifest budget')
        return raw


def _identity(row):
    return SourceIdentity(**_object(row, {'name','sample_rate','frames','channels','sha256'}, set(), 'SFZ source identity'))


def parse_export_index(data: bytes) -> SFZExportIndex:
    if type(data) is not bytes or not 1<=len(data)<=MAX_INDEX_BYTES:
        raise AudioLimitError('invalid SFZ export index bytes')
    row=_object(_decode(data),{'format','plan','assets','programs','required_losses'},set(),'SFZ export index')
    if row['format']!=FORMAT:
        raise SequenceError('unsupported SFZ export index')
    assets=[]
    for raw in _array(row['assets'],MAX_INSTRUMENT_ASSETS,'SFZ WAV records'):
        a=dict(_object(raw,set(SFZAssetRecord.__dataclass_fields__),set(),'SFZ WAV record'))
        a['original']=_identity(a['original']);a['decoded']=_identity(a['decoded'])
        assets.append(SFZAssetRecord(**a))
    programs=[]
    for raw in _array(row['programs'],MAX_INSTRUMENTS,'SFZ program records'):
        p=dict(_object(raw,set(SFZProgramRecord.__dataclass_fields__),set(),'SFZ program record'))
        p['zone_names']=tuple(_array(p['zone_names'],MAX_INSTRUMENT_ZONES,'SFZ zone names'))
        p['import_plan']=parse_sfz_import(_json(p['import_plan']))
        programs.append(SFZProgramRecord(**p))
    return SFZExportIndex(parse_sfz_export(_json(row['plan'])),tuple(assets),tuple(programs),
        tuple(_array(row['required_losses'],32,'SFZ export losses')))


def _encode_asset(audio, identity, index, plan):
    wav=encode_wav_bytes(audio,settings=plan.quantization(index))
    decoded=decode_wav_bytes(wav)
    bound=SourceIdentity.from_audio(identity.name,decoded)
    diff=audio.samples.astype(np.float64)-decoded.samples
    record=SFZAssetRecord(_wav_path(index),identity,bound,len(wav),sha256(wav).hexdigest(),
        float(np.max(np.abs(diff))),float(np.sqrt(np.mean(diff**2))),int(np.count_nonzero(np.abs(audio.samples)>1.)))
    return wav,record,decoded


def _encode_program(text, assets, decoded, plan):
    doc=parse_sfz(text.data)
    by_path={a.path:a.decoded for a in assets}
    bindings=tuple(SFZBinding(path,by_path[path]) for path in doc.samples)
    imported_plan=SFZImportPlan(text.sha256,text.name,bindings,plan.output_rate,text.interpolation,text.import_losses)
    result=import_sfz(text.data,imported_plan,{b.identity.name:decoded[b.identity.name] for b in bindings})
    return SFZProgramRecord(text.name,text.path,len(text.data),text.sha256,text.zone_names,imported_plan,result.selection.digest)


def create_sfz_export(selection: BankSelection, plan: SFZExportPlan) -> bytes:
    prepared=preflight_sfz_export(selection,plan)
    if prepared.clipping_assets and not plan.allow_clipping:
        raise SequenceError('SFZ export source PCM exceeds normalized range')
    if plan.accepted_losses!=prepared.required_losses:
        raise SequenceError('SFZ export requires exact loss acknowledgements: '+', '.join(prepared.required_losses))
    stream=BytesIO()
    assets=[];programs=[];decoded={}
    with zipfile.ZipFile(stream,'w',compression=zipfile.ZIP_STORED,allowZip64=False) as archive:
        for i,identity in enumerate(prepared.selection.bank.assets):
            wav,record,pcm=_encode_asset(prepared.selection.sources[identity.name],identity,i,plan)
            archive.writestr(_member(record.path),wav)
            assets.append(record);decoded[identity.name]=pcm
        for text in prepared.texts:
            record=_encode_program(text,assets,decoded,plan)
            archive.writestr(_member(record.path),text.data)
            programs.append(record)
        index=SFZExportIndex(plan,tuple(assets),tuple(programs),prepared.required_losses)
        archive.writestr(_member(MANIFEST),index.encode())
    data=stream.getvalue()
    if len(data)>MAX_EXPORT_BYTES:
        raise AudioLimitError('SFZ export exceeds archive budget')
    return data


@dataclass(frozen=True, slots=True)
class VerifiedSFZExport:
    index: SFZExportIndex
    selection: BankSelection
    archive_sha256: str
    bytes_read: int
    replayed: bool
    members: Mapping[str,bytes]

    def summary(self):
        return {'protocol':FORMAT,'archive_sha256':self.archive_sha256,'bytes_read':self.bytes_read,
            'source_bank_sha256':self.index.plan.bank_sha256,'reimported_bank_sha256':self.selection.digest,
            'programs':[p.name for p in self.index.programs],'asset_count':len(self.index.assets),
            'required_losses':self.index.required_losses,'source_replayed':self.replayed,
            'external_sampler_equivalence_verified':False,'rights_verified':False}


def verify_sfz_export(data: bytes, *, expected_sha256=None, replay: BankSelection | None=None) -> VerifiedSFZExport:
    if type(data) is not bytes or not 1<=len(data)<=MAX_EXPORT_BYTES:
        raise AudioLimitError('invalid bounded SFZ archive bytes')
    digest=sha256(data).hexdigest()
    if expected_sha256 is not None:
        _sha(expected_sha256)
        if digest!=expected_sha256:
            raise AudioIntegrityError('SFZ export archive checksum mismatch')
    decoded={};members={};programs=[]
    try:
        with zipfile.ZipFile(BytesIO(data),'r',allowZip64=False) as archive:
            entries=_checked_zip_members(archive,kind='SFZ export',index_name=MANIFEST,min_members=3,
                max_members=1+MAX_INSTRUMENTS+MAX_INSTRUMENT_ASSETS,max_index_bytes=MAX_INDEX_BYTES,
                max_payload_bytes=MAX_EXPORT_BYTES)
            _validate_container(data,archive)
            raw=_read_member(archive,entries[MANIFEST],entries[MANIFEST].file_size)
            index=parse_export_index(raw)
            if index.encode()!=raw:
                raise AudioFormatError('noncanonical SFZ export manifest')
            if set(entries)!={MANIFEST,*(a.path for a in index.assets),*(p.path for p in index.programs)}:
                raise AudioFormatError('SFZ archive contains unexpected or missing members')
            for a in index.assets:
                wav=_read_member(archive,entries[a.path],a.bytes_written)
                if sha256(wav).hexdigest()!=a.wav_sha256:
                    raise AudioIntegrityError('SFZ WAV member checksum mismatch')
                info,_=inspect_wav_bytes(wav)
                if (info.sample_rate,info.channels,info.frames,info.bits_per_sample)!=(a.decoded.sample_rate,
                    a.decoded.channels,a.decoded.frames,index.plan.bits):
                    raise AudioIntegrityError('SFZ WAV member geometry mismatch')
                audio=decode_wav_bytes(wav);a.decoded.verify(audio);decoded[a.decoded.name]=audio
                members[a.path]=wav
            for p in index.programs:
                text=_read_member(archive,entries[p.path],p.bytes_written)
                if sha256(text).hexdigest()!=p.sfz_sha256:
                    raise AudioIntegrityError('SFZ text member checksum mismatch')
                result=import_sfz(text,p.import_plan,{i.name:decoded[i.name] for i in p.import_plan.identities})
                if result.selection.digest!=p.imported_bank_sha256 or len(result.regions)!=len(p.zone_names):
                    raise AudioIntegrityError('SFZ reimport differs from recorded conversion')
                programs.extend(result.selection.bank.programs);members[p.path]=text
            members[MANIFEST]=raw
    except (zipfile.BadZipFile,NotImplementedError,RuntimeError,UnicodeError,KeyError) as exc:
        raise AudioFormatError('invalid SFZ delivery archive') from exc
    selection=BankSelection(InstrumentBank(tuple(a.decoded for a in index.assets),tuple(programs)),decoded)
    if replay is not None:
        if create_sfz_export(replay,index.plan)!=data:
            raise AudioIntegrityError('SFZ export replay differs from recorded archive')
    return VerifiedSFZExport(index,selection,digest,len(data),replay is not None,MappingProxyType(members))


def read_sfz_export(path: str|Path, *, expected_sha256=None, replay=None):
    return verify_sfz_export(_read_local_bytes(path,MAX_EXPORT_BYTES),expected_sha256=expected_sha256,replay=replay)


def publish_sfz_export(path: str|Path, selection: BankSelection, plan: SFZExportPlan, *, expected_sha256=None, overwrite=False):
    data=create_sfz_export(selection,plan)
    result=verify_sfz_export(data,expected_sha256=expected_sha256)
    _atomic_publish(path,data,suffix='.zip',overwrite=overwrite)
    return result


def select_sfz_member(archive: VerifiedSFZExport, member: str) -> bytes:
    if type(archive) is not VerifiedSFZExport or type(member) is not str or member not in archive.members:
        raise SequenceError('unknown verified SFZ archive member')
    return archive.members[member]
