"""Semantic, compiled-voice and streaming PCM comparison of instrument revisions.

Authored identities, scheduling, and actual rendered waveforms are separate
levels of evidence. Explicit frame offsets may compare different score
lengths; there is no automatic alignment, resampling, or normalization.
Only a caller-selected interval is observed, never a perceptual judgment.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import zip_longest
from typing import Iterator

import numpy as np

from .errors import AudioIntegrityError, AudioLimitError
from .sample_instrument_bundle import VerifiedInstrumentBundle
from .sample_instrument_compile import CompiledInstrumentScore
from .sample_instrument_io import InstrumentProject
from .sample_instrument_model import MAX_INSTRUMENTS
from .sample_instrument_render import MAX_RENDER_WORK, PreparedInstrument
from .sample_mix_compare import DeltaStream, _DeltaAccumulator
from .sample_project_compare import EntityChange, FieldChange, _field_changes
from .sample_sequence import MAX_FRAMES, SequenceError, _integer, _label, _tuple
from .sample_sequence_io import _array, _object
from .sample_sequence_preview import FrameRegion
from .sample_sequence_project import _decode, _json, _sha

FORMAT = 'sonumio-instrument-comparison-v1'
PLAN_FORMAT = 'sonumio-instrument-comparison-plan-v1'
MAX_PLAN_BYTES = 128 * 1024
MAX_COMPARISON_DETAILS = 2048
MAX_COMPARE_SAMPLES = 24_000_000
MAX_COMPARE_WORK = MAX_RENDER_WORK


def _table(kind, before, after, fields, *, prefix=''):
    def key(row):
        return tuple(row[f] for f in fields)
    a = {key(r): r for r in before}
    b = {key(r): r for r in after}
    if len(a)!=len(before) or len(b)!=len(after):
        raise AudioIntegrityError('duplicate comparison entity key')
    rows = []
    for k in sorted(set(a)|set(b)):
        changes = _field_changes(a.get(k,{}),b.get(k,{}),excluded=frozenset(fields))
        status = 'added' if k not in a else 'removed' if k not in b else 'modified' if changes else None
        if status is not None:
            rows.append(EntityChange(kind,prefix+':'.join(str(x) for x in k),status,changes))
    shared = set(a)&set(b)
    old = tuple(key(r) for r in before if key(r) in shared)
    new = tuple(key(r) for r in after if key(r) in shared)
    order = FieldChange(prefix+kind,old,new) if old!=new else None
    return rows, order


def _counts(entities):
    counts = {}
    for item in entities:
        totals=counts.setdefault(item.kind,{'added':0,'removed':0,'modified':0})
        totals[item.status]+=1
    return counts


def _bounded_details(entities, order_changes, settings, limit):
    # Limit not just number of rows but serialized detail bytes. Large note
    # expression lanes cannot create an unbounded comparison response.
    rows=[];orders=[];fields=[];remaining=2*1024*1024
    for values,dest in ((settings,fields),(order_changes,orders),(entities,rows)):
        for value in values:
            if len(rows)+len(orders)+len(fields)>=limit:
                return {'entities':rows,'order_changes':orders,'settings':fields,'details_truncated':True}
            row=asdict(value);size=len(_json(row))
            if size>remaining:
                return {'entities':rows,'order_changes':orders,'settings':fields,'details_truncated':True}
            dest.append(row);remaining-=size
    return {'entities':rows,'order_changes':orders,'settings':fields,'details_truncated':False}


@dataclass(frozen=True,slots=True)
class InstrumentManifestDiff:
    before_sha256:str
    after_sha256:str
    bank_changed:bool
    score_changed:bool
    entities:tuple[EntityChange,...]
    settings:tuple[FieldChange,...]
    order_changes:tuple[FieldChange,...]

    def summary(self,*,detail_limit=0):
        _integer(detail_limit,'comparison detail limit',0,MAX_COMPARISON_DETAILS)
        result={'before_sha256':self.before_sha256,'after_sha256':self.after_sha256,
            'changed':self.before_sha256!=self.after_sha256,'bank_changed':self.bank_changed,
            'score_changed':self.score_changed,'entity_counts':_counts(self.entities),
            'settings_changed':[f.field for f in self.settings],'order_changed':[f.field for f in self.order_changes]}
        if detail_limit:
            result.update(_bounded_details(self.entities,self.order_changes,self.settings,detail_limit))
        return result


def compare_instrument_manifests(before:InstrumentProject,after:InstrumentProject)->InstrumentManifestDiff:
    if type(before) is not InstrumentProject or type(after) is not InstrumentProject:
        raise SequenceError('expected two instrument projects')
    a,b=before.as_object(),after.as_object()
    entities=[];orders=[]
    def table(kind,left,right,keys=('name',),prefix=''):
        changes,order=_table(kind,left,right,keys,prefix=prefix)
        entities.extend(changes)
        if order is not None:orders.append(order)
    for kind in ('assets','programs'):
        left,right=a['bank'][kind],b['bank'][kind]
        if kind=='programs':
            table('program',[{k:v for k,v in p.items() if k!='zones'} for p in left],
                [{k:v for k,v in p.items() if k!='zones'} for p in right])
            old={p['name']:p['zones'] for p in left};new={p['name']:p['zones'] for p in right}
            for program in sorted(set(old)|set(new)):
                table('zone',old.get(program,()),new.get(program,()),prefix=program+':')
        else:table('asset',left,right)
    for name in ('parts','notes'):
        table(name[:-1],a['score'][name],b['score'][name])
    table('control',a['score']['controls'],b['score']['controls'],('part','control'))
    table('tempo',a['score']['tempo']['points'],b['score']['tempo']['points'],('tick',))
    def settings(obj):
        score=obj['score']
        return {**{'options.'+k:v for k,v in obj['options'].items()},
            'score.ppq':score['tempo']['ppq'],'score.length_ticks':score['length_ticks'],
            'score.seed':score['seed'],'score.tail_frames':score['tail_frames']}
    return InstrumentManifestDiff(before.sha256,after.sha256,before.bank_sha256!=after.bank_sha256,
        before.score_sha256!=after.score_sha256,tuple(entities),_field_changes(settings(a),settings(b)),tuple(orders))


@dataclass(frozen=True,slots=True)
class InstrumentScheduleDiff:
    before_frames:int
    after_frames:int
    before_polyphony:int
    after_polyphony:int
    voices:tuple[EntityChange,...]
    controls:tuple[EntityChange,...]
    before_skipped:tuple[int,int]
    after_skipped:tuple[int,int]
    before_unmapped:tuple[str,...]
    after_unmapped:tuple[str,...]

    def summary(self,*,detail_limit=0):
        _integer(detail_limit,'schedule detail limit',0,MAX_COMPARISON_DETAILS)
        result={'before_frames':self.before_frames,'after_frames':self.after_frames,
            'before_peak_polyphony':self.before_polyphony,'after_peak_polyphony':self.after_polyphony,
            'voice_counts':_counts(self.voices),'control_counts':_counts(self.controls),
            'before_skipped':{'muted':self.before_skipped[0],'probability':self.before_skipped[1]},
            'after_skipped':{'muted':self.after_skipped[0],'probability':self.after_skipped[1]},
            'before_unmapped':self.before_unmapped,'after_unmapped':self.after_unmapped}
        if detail_limit:
            result.update(_bounded_details((*self.voices,*self.controls),(),(),detail_limit))
        return result


def compare_instrument_schedules(before:CompiledInstrumentScore,after:CompiledInstrumentScore)->InstrumentScheduleDiff:
    if type(before) is not CompiledInstrumentScore or type(after) is not CompiledInstrumentScore:
        raise SequenceError('expected compiled instrument scores')
    # Include actual playback geometry, pitch segments, envelopes, and voice
    # trigger. Do not conflate changed source PCM with changed scheduling.
    def voices(score):
        return [dict(v.summary(),zone_contract=asdict(v.zone)) for v in score.voices]
    rows,_=_table('voice',voices(before),voices(after),('note','part','program','zone','trigger'))
    def controls(score):
        return [dict(part=part,**asdict(c)) for part,c in score.controls.items()]
    changes,_=_table('compiled-control',controls(before),controls(after),('part',))
    return InstrumentScheduleDiff(before.frames,after.frames,before.peak_polyphony,after.peak_polyphony,
        tuple(rows),tuple(changes),(before.skipped_muted,before.skipped_probability),
        (after.skipped_muted,after.skipped_probability),before.unmapped_notes,after.unmapped_notes)


@dataclass(frozen=True,slots=True)
class PartPair:
    name:str
    before:str|None
    after:str|None

    def __post_init__(self):
        _label(self.name,'comparison stream name')
        if self.name=='master':raise SequenceError('master is reserved for the master comparison')
        if self.before is None and self.after is None:raise SequenceError('comparison pair cannot contain two silent sides')
        for part in (self.before,self.after):
            if part is not None:_label(part,'comparison part')


@dataclass(frozen=True,slots=True)
class ComparisonPlan:
    before_sha256:str
    after_sha256:str
    before_region:FrameRegion
    after_region:FrameRegion
    pairs:tuple[PartPair,...]=()

    def __post_init__(self):
        _sha(self.before_sha256);_sha(self.after_sha256)
        if type(self.before_region) is not FrameRegion or type(self.after_region) is not FrameRegion:
            raise SequenceError('expected explicit comparison frame regions')
        if self.before_region.frames!=self.after_region.frames:
            raise SequenceError('comparison regions must contain equal frame counts')
        _tuple(self.pairs,PartPair,'comparison part pairs',0,MAX_INSTRUMENTS)
        if len({p.name for p in self.pairs})!=len(self.pairs):raise SequenceError('duplicate comparison pair name')

    def encode(self):return _json({'format':PLAN_FORMAT,**asdict(self)})

    @property
    def sha256(self):return sha256(self.encode()).hexdigest()


def parse_comparison_plan(data:bytes)->ComparisonPlan:
    if type(data) is not bytes or not 1<=len(data)<=MAX_PLAN_BYTES:raise AudioLimitError('invalid comparison plan bytes')
    obj=_object(_decode(data),{'format','before_sha256','after_sha256','before_region','after_region'},
        {'pairs'},'comparison plan')
    if obj['format']!=PLAN_FORMAT:raise SequenceError('unsupported comparison plan format')
    regions=tuple(FrameRegion(**_object(obj[k],{'start','stop'},set(),'comparison frame region'))
        for k in ('before_region','after_region'))
    pairs=tuple(PartPair(**_object(p,{'name','before','after'},set(),'comparison pair'))
        for p in _array(obj.get('pairs',[]),MAX_INSTRUMENTS,'comparison pairs'))
    return ComparisonPlan(obj['before_sha256'],obj['after_sha256'],*regions,pairs)


@dataclass(frozen=True,slots=True)
class ComparisonPreflight:
    plan:ComparisonPlan
    sample_rate:int
    channels:int
    work:int
    before:PreparedInstrument
    after:PreparedInstrument
    before_parts:tuple[str,...]
    after_parts:tuple[str,...]

    def summary(self):
        return {'protocol':'sonumio-instrument-comparison-preflight-v1','plan_sha256':self.plan.sha256,
            'sample_rate':self.sample_rate,'channels':self.channels,'frames':self.plan.before_region.frames,
            'estimated_work':self.work,'pair_count':1+len(self.plan.pairs),'rendered':False}


def _checked_bundles(before,after,plan):
    if type(before) is not VerifiedInstrumentBundle or type(after) is not VerifiedInstrumentBundle or type(plan) is not ComparisonPlan:
        raise SequenceError('expected two verified instrument archives and a comparison plan')
    if before.project.sha256!=plan.before_sha256 or after.project.sha256!=plan.after_sha256:
        raise AudioIntegrityError('instrument comparison project digest mismatch')


def preflight_comparison(before,after,plan,*,block_frames=4096)->ComparisonPreflight:
    _checked_bundles(before,after,plan)
    a,b=before.prepare(),after.prepare()
    rate,channels=a.compiled.sample_rate,a.compiled.channels
    if (rate,channels)!=(b.compiled.sample_rate,b.compiled.channels):
        raise SequenceError('PCM comparison requires identical sample rate and channel layout')
    left=tuple(sorted({p.before for p in plan.pairs if p.before is not None}))
    right=tuple(sorted({p.after for p in plan.pairs if p.after is not None}))
    work=a.estimate_work(plan.before_region,block_frames=block_frames,retain_parts=left)
    work+=b.estimate_work(plan.after_region,block_frames=block_frames,retain_parts=right)
    compare_samples=plan.before_region.frames*channels*(1+len(plan.pairs))
    if compare_samples>MAX_COMPARE_SAMPLES or work+compare_samples*8>MAX_COMPARE_WORK:
        raise AudioLimitError('combined instrument comparison work budget exceeded')
    return ComparisonPreflight(plan,rate,channels,work+compare_samples*8,a,b,left,right)


@dataclass(frozen=True,slots=True)
class ComparisonPacket:
    offset:int
    before:np.ndarray
    after:np.ndarray


class ComparisonStreams:
    """One synchronized pass; zero-valued missing part sides are explicit."""
    def __init__(self,prepared:ComparisonPreflight,*,block_frames=4096):
        self.prepared=prepared;self.block_frames=block_frames

    def blocks(self)->Iterator[dict[str,ComparisonPacket]]:
        prep=self.prepared;plan=prep.plan
        left=prep.before.iter_blocks(plan.before_region,block_frames=self.block_frames,retain_parts=prep.before_parts)
        right=prep.after.iter_blocks(plan.after_region,block_frames=self.block_frames,retain_parts=prep.after_parts)
        offset=0
        for a,b in zip_longest(left,right):
            if a is None or b is None:raise AudioIntegrityError('comparison streams ended at different positions')
            x,y=a.master,b.master
            if (x.frames!=y.frames or x.start_frame-plan.before_region.start!=offset or
                y.start_frame-plan.after_region.start!=offset or x.sample_rate!=prep.sample_rate or
                y.sample_rate!=prep.sample_rate or x.channels!=prep.channels or y.channels!=prep.channels):
                raise AudioIntegrityError('comparison streams have inconsistent sample clocks')
            zeros=np.zeros_like(x.samples);zeros.flags.writeable=False
            rows={'master':ComparisonPacket(offset,x.samples,y.samples)}
            for p in plan.pairs:
                before=zeros if p.before is None else a.parts[p.before].samples
                after=zeros if p.after is None else b.parts[p.after].samples
                rows[p.name]=ComparisonPacket(offset,before,after)
            yield rows
            offset+=x.frames
        if offset!=plan.before_region.frames:raise AudioIntegrityError('comparison stream coverage mismatch')


@dataclass(frozen=True,slots=True)
class InstrumentComparison:
    preflight:ComparisonPreflight
    manifest:InstrumentManifestDiff
    schedule:InstrumentScheduleDiff
    streams:tuple[DeltaStream,...]

    def summary(self,*,detail_limit=0):
        prep=self.preflight
        return {'protocol':FORMAT,'plan_sha256':prep.plan.sha256,'sample_rate':prep.sample_rate,'channels':prep.channels,
            'alignment':{'before':asdict(prep.plan.before_region),'after':asdict(prep.plan.after_region)},
            'manifest':self.manifest.summary(detail_limit=detail_limit),'schedule':self.schedule.summary(detail_limit=detail_limit),
            'streams':[s.as_dict() for s in self.streams], 'part_pairs':[asdict(p) for p in prep.plan.pairs],
            'peak_delta_frame_coordinate':'before-region','sample_equality_is_numerical':True,
            'automatic_alignment':False,'perceptual_equivalence_verified':False}


def compare_instrument_audio(before,after,plan,*,block_frames=4096)->InstrumentComparison:
    prep=preflight_comparison(before,after,plan,block_frames=block_frames)
    names=('master',*(p.name for p in plan.pairs))
    accumulators={n:_DeltaAccumulator(None if n=='master' else n,plan.before_region,prep.channels) for n in names}
    for block in ComparisonStreams(prep,block_frames=block_frames).blocks():
        for name,packet in block.items():
            accumulators[name].push(plan.before_region.start+packet.offset,packet.before,packet.after)
    return InstrumentComparison(prep,compare_instrument_manifests(before.project,after.project),
        compare_instrument_schedules(prep.before.compiled,prep.after.compiled),
        tuple(accumulators[n].finish() for n in names))
