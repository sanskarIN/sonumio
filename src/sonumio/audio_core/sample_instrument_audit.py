"""Pre-performance instrument-bank audits with explicit numerical policies.

Inspect every key/velocity cell in a caller-defined domain and every eligible
source region. Distinguish uncovered notes from notes that can fail the
compiler's playback-ratio bounds, including the declared pitch-bend range.
No score, generated audio, external sample files, or listening judgment is
required. The audit cannot certify recording rights or perceptual quality.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import math

import numpy as np

from .contracts import check_rate
from .errors import AudioIntegrityError, AudioLimitError
from .sample_instrument_compile import MIN_PLAYBACK_RATIO, MAX_PLAYBACK_RATIO
from .sample_instrument_library import BankSelection
from .sample_instrument_model import MAX_INSTRUMENTS, InstrumentProgram, InstrumentZone
from .sample_instrument_sinc import MAX_SINC_RATIO, SINC_MODES, _integer_path
from .sample_instrument_tuning import key_offset
from .sample_sequence import SequenceError, _integer, _label, _number, _tuple
from .sample_sequence_io import _array, _object
from .sample_sequence_project import _decode, _json, _sha

FORMAT='sonumio-bank-audit-policy-v1'
MAX_PLAN_BYTES=256*1024
MAX_AUDIT_RULES=MAX_INSTRUMENTS*2
MAX_AUDIT_SAMPLES=40_000_000
MAX_AUDIT_GRID_WORK=20_000_000
MAX_REPORT_DETAILS=4096


@dataclass(frozen=True,slots=True)
class CoverageDomain:
    key_low:int=0
    key_high:int=127
    velocity_low:int=1
    velocity_high:int=127
    trigger:str='attack'

    def __post_init__(self):
        _integer(self.key_low,'audit low key',0,127)
        _integer(self.key_high,'audit high key',self.key_low,127)
        _integer(self.velocity_low,'audit low velocity',1,127)
        _integer(self.velocity_high,'audit high velocity',self.velocity_low,127)
        if self.trigger not in ('attack','release'):raise SequenceError('invalid audit trigger')

    @property
    def cells(self):
        return (self.key_high-self.key_low+1)*(self.velocity_high-self.velocity_low+1)

    def covers(self,zone:InstrumentZone)->bool:
        return (zone.trigger==self.trigger and zone.key_low<=self.key_high and zone.key_high>=self.key_low
            and zone.velocity_low<=self.velocity_high and zone.velocity_high>=self.velocity_low)


@dataclass(frozen=True,slots=True)
class BankAuditLimits:
    minimum_coverage:float=1.
    maximum_unsafe_nominal:float=0.
    maximum_unsafe_bend:float=0.
    maximum_unfiltered_downsampling:float|None=None
    maximum_zone_peak:float|None=1.
    minimum_zone_rms:float|None=None
    maximum_zone_dc:float|None=None
    maximum_loop_step:float|None=None
    maximum_loop_slope_change:float|None=None
    maximum_alternate_level_spread_db:float|None=None

    def __post_init__(self):
        for name in ('minimum_coverage','maximum_unsafe_nominal','maximum_unsafe_bend','maximum_unfiltered_downsampling'):
            value=getattr(self,name)
            if value is not None:_number(value,name,0,1)
            elif name!='maximum_unfiltered_downsampling':raise SequenceError(f'{name} cannot be null')
        for name in ('maximum_zone_peak','minimum_zone_rms','maximum_zone_dc','maximum_loop_step','maximum_loop_slope_change'):
            value=getattr(self,name)
            if value is not None:_number(value,name,0,16)
        if self.maximum_alternate_level_spread_db is not None:
            _number(self.maximum_alternate_level_spread_db,'alternate level spread dB',0,120)


@dataclass(frozen=True,slots=True)
class BankAuditRule:
    program:str
    domain:CoverageDomain=CoverageDomain()
    limits:BankAuditLimits=BankAuditLimits()

    def __post_init__(self):
        _label(self.program,'audit program')
        if type(self.domain) is not CoverageDomain or type(self.limits) is not BankAuditLimits:
            raise SequenceError('expected audit coverage domain and policy limits')


@dataclass(frozen=True,slots=True)
class BankAuditPolicy:
    bank_sha256:str
    output_rate:int
    rules:tuple[BankAuditRule,...]

    def __post_init__(self):
        _sha(self.bank_sha256);check_rate(self.output_rate)
        _tuple(self.rules,BankAuditRule,'audit rules',1,MAX_AUDIT_RULES)
        keys=[(r.program,r.domain.trigger) for r in self.rules]
        if len(set(keys))!=len(keys):raise SequenceError('duplicate program/trigger audit rule')

    def encode(self):
        raw=_json({'format':FORMAT,**asdict(self)})
        if len(raw)>MAX_PLAN_BYTES:raise AudioLimitError('bank audit policy exceeds byte budget')
        return raw

    @property
    def sha256(self):return sha256(self.encode()).hexdigest()


def parse_bank_audit(data:bytes)->BankAuditPolicy:
    if type(data) is not bytes or not 1<=len(data)<=MAX_PLAN_BYTES:raise AudioLimitError('invalid bank audit policy bytes')
    row=_object(_decode(data),{'format','bank_sha256','output_rate','rules'},set(),'bank audit policy')
    if row['format']!=FORMAT:raise SequenceError('unsupported bank audit policy')
    rules=[]
    for item in _array(row['rules'],MAX_AUDIT_RULES,'audit rules'):
        r=_object(item,{'program'},{'domain','limits'},'bank audit rule')
        domain=CoverageDomain(**_object(r.get('domain',{}),set(),set(CoverageDomain.__dataclass_fields__),'audit domain'))
        limits=BankAuditLimits(**_object(r.get('limits',{}),set(),set(BankAuditLimits.__dataclass_fields__),'audit limits'))
        rules.append(BankAuditRule(r['program'],domain,limits))
    return BankAuditPolicy(row['bank_sha256'],row['output_rate'],tuple(rules))


@dataclass(frozen=True,slots=True)
class AuditPreflight:
    policy_sha256:str
    sample_work:int
    grid_work:int
    unique_regions:int
    eligible_zones:int

    def summary(self):return {'protocol':'sonumio-bank-audit-preflight-v1',**asdict(self),'samples_analyzed':False}


def _selected(selection,policy):
    if type(selection) is not BankSelection or type(policy) is not BankAuditPolicy:
        raise SequenceError('expected verified bank and audit policy')
    if selection.digest!=policy.bank_sha256:raise AudioIntegrityError('bank audit source checksum mismatch')
    programs={p.name:p for p in selection.bank.programs}
    for rule in policy.rules:
        if rule.program not in programs:raise SequenceError('unknown audit program')
        p=programs[rule.program]
        yield rule,p,tuple(z for z in p.zones if rule.domain.covers(z))


def preflight_bank_audit(selection,policy)->AuditPreflight:
    spans=set();grid=0;count=0
    for rule,_,zones in _selected(selection,policy):
        grid+=rule.domain.cells
        for zone in zones:
            spans.add((zone.source,zone.start,zone.stop));count+=1
            domain=rule.domain
            grid+=(min(zone.key_high,domain.key_high)-max(zone.key_low,domain.key_low)+1)*(min(zone.velocity_high,domain.velocity_high)-max(zone.velocity_low,domain.velocity_low)+1)
    work=sum((stop-start)*selection.sources[name].channels for name,start,stop in spans)
    if work>MAX_AUDIT_SAMPLES or grid>MAX_AUDIT_GRID_WORK:
        raise AudioLimitError('bank audit exceeds bounded sample or coverage work')
    return AuditPreflight(policy.sha256,work,grid,len(spans),count)


@dataclass(frozen=True,slots=True)
class CoverageRow:
    key:int
    velocity_low:int
    velocity_high:int
    matches:int
    sounding_layers:int
    unsafe_nominal:bool
    unsafe_bend:bool
    unfiltered_downsampling:bool


@dataclass(frozen=True,slots=True)
class CoverageAudit:
    total_cells:int
    covered_cells:int
    unsafe_nominal_cells:int
    unsafe_bend_cells:int
    unfiltered_downsampling_cells:int
    alternate_cells:int
    peak_layers:int
    spans:tuple[CoverageRow,...]

    def summary(self,*,include_spans=False):
        result={k:v for k,v in asdict(self).items() if k!='spans'}
        if include_spans:result['spans']=[asdict(s) for s in self.spans]
        return result


def _pitch_rates(program,zone,source_rate,output_rate,key):
    cents=100*(key-zone.root_note)+zone.tuning_cents+key_offset(program.key_tuning_cents,key)
    nominal=source_rate/output_rate*2**(cents/1200)
    bend=2**(program.bend_range_cents/1200)
    return nominal,nominal/bend,nominal*bend


def _coverage(rule,program,zones,sources,rate,include_spans):
    domain=rule.domain
    shape=(domain.key_high-domain.key_low+1,domain.velocity_high-domain.velocity_low+1)
    # A risk is set whenever any eligible alternative can fail, not only
    # when every alternative fails. No particular RR counter is assumed.
    matches=np.zeros(shape,np.int32);layers=np.zeros_like(matches)
    unsafe_nominal=np.zeros(shape,bool);unsafe_bend=np.zeros(shape,bool);unfiltered=np.zeros(shape,bool)
    groups={}
    for zone in zones:
        klo,khi=max(domain.key_low,zone.key_low),min(domain.key_high,zone.key_high)
        vlo,vhi=max(domain.velocity_low,zone.velocity_low)-domain.velocity_low,min(domain.velocity_high,zone.velocity_high)-domain.velocity_low+1
        ks=slice(klo-domain.key_low,khi-domain.key_low+1);vs=slice(vlo,vhi)
        matches[ks,vs]+=1
        if zone.alternate_group is None:layers[ks,vs]+=1
        else:
            if zone.alternate_group not in groups:groups[zone.alternate_group]=np.zeros(shape,bool)
            groups[zone.alternate_group][ks,vs]=True
        sinc=zone.interpolation in SINC_MODES;maximum=MAX_SINC_RATIO if sinc else MAX_PLAYBACK_RATIO
        for key in range(klo,khi+1):
            nominal,low,high=_pitch_rates(program,zone,sources[zone.source].sample_rate,rate,key)
            row=key-domain.key_low
            unsafe_nominal[row,vs]|=not MIN_PLAYBACK_RATIO<=nominal<=maximum
            unsafe_bend[row,vs]|=low<MIN_PLAYBACK_RATIO or high>maximum
            unfiltered[row,vs]|=not sinc and high>1.
    for grid in groups.values():layers+=grid
    spans=[]
    if include_spans:
        for k in range(shape[0]):
            values=list(zip(matches[k].tolist(),layers[k].tolist(),unsafe_nominal[k].tolist(),unsafe_bend[k].tolist(),unfiltered[k].tolist()))
            start=0
            for end in range(1,len(values)+1):
                if end==len(values) or values[end]!=values[start]:
                    spans.append(CoverageRow(k+domain.key_low,start+domain.velocity_low,end-1+domain.velocity_low,*values[start]))
                    start=end
    return CoverageAudit(domain.cells,int(np.count_nonzero(matches)),int(np.count_nonzero(unsafe_nominal)),
        int(np.count_nonzero(unsafe_bend)),int(np.count_nonzero(unfiltered)),int(np.count_nonzero(matches>layers)),int(layers.max()),tuple(spans))


@dataclass(frozen=True,slots=True)
class RegionSignal:
    peak:float
    rms:float
    dc:tuple[float,...]
    overrange_samples:int
    exact_zero_frames:int
    centered_stereo_correlation:float|None


def _signal(audio,start,stop):
    values=audio.samples[:,start:stop].astype(np.float64)
    dc=np.mean(values,axis=1);rms=math.sqrt(float(np.mean(values**2)))
    corr=None
    if audio.channels==2:
        centered=values-dc[:,None];energy=np.sum(centered**2,axis=1)
        if min(energy)>0:
            corr=max(-1.,min(1.,float(np.sum(centered[0]*centered[1]))/math.sqrt(float(energy[0]*energy[1]))))
    return RegionSignal(float(np.max(np.abs(values))),rms,tuple(float(x) for x in dc),int(np.count_nonzero(np.abs(values)>1.)),
        int(np.count_nonzero(np.all(values==0,axis=0))),corr)


@dataclass(frozen=True,slots=True)
class LoopBoundaryAudit:
    effective_period_frames:int
    seam_steps:tuple[float,...]
    slope_changes:tuple[float,...]

    @property
    def maximum_step(self):return max(self.seam_steps)

    @property
    def maximum_slope_change(self):return max(self.slope_changes)

    def summary(self):return {**asdict(self),'maximum_step':self.maximum_step,'maximum_slope_change':self.maximum_slope_change}


def _loop(audio,zone):
    loop=zone.loop;low=loop.start-zone.start;high=loop.stop-zone.start
    if loop.mode=='pingpong':
        period=2*(high-low-1)
        # Observe steady-state turning points after the initial lead-in.
        points=(low+period,low+period+high-low-1)
    else:
        period=high-low-loop.crossfade;points=(high+period,)
    steps=[];changes=[]
    for point in points:
        values=_integer_path(audio,zone,np.arange(point-2,point+2,dtype=np.int64))
        delta=np.diff(values,axis=1)
        if loop.mode=='pingpong':
            # The middle frame is a turning point; inspect both adjacent steps.
            steps.append(float(np.max(np.abs(delta[:,1:]))))
        else:steps.append(float(np.max(np.abs(delta[:,1]))))
        changes.append(float(np.max(np.abs(np.diff(delta,axis=1)))))
    return LoopBoundaryAudit(period,tuple(steps),tuple(changes))


@dataclass(frozen=True,slots=True)
class ZoneAudit:
    name:str
    source:str
    start:int
    stop:int
    alternate_group:str|None
    signal:RegionSignal
    loop:LoopBoundaryAudit|None
    effective_region_rms:float

    def summary(self):
        result=asdict(self)
        if self.loop is not None:result['loop']=self.loop.summary()
        return result


@dataclass(frozen=True,slots=True)
class AlternateLevelAudit:
    group:str
    zones:tuple[str,...]
    minimum_rms:float
    maximum_rms:float
    spread_db:float|None
    mixed_silence:bool


def _alternates(zones,domain):
    # Only compare alternatives whose key/velocity domains overlap. Zones
    # belonging to the same named counter but disjoint layers are not
    # expected to have matching amplitudes.
    by_group={}
    for zone,report in zones:
        if zone.alternate_group is not None:by_group.setdefault(zone.alternate_group,[]).append((zone,report))
    results=[]
    for group,rows in sorted(by_group.items()):
        for i,(left,a) in enumerate(rows):
            for right,b in rows[i+1:]:
                if max(left.key_low,right.key_low,domain.key_low)>min(left.key_high,right.key_high,domain.key_high):continue
                if max(left.velocity_low,right.velocity_low,domain.velocity_low)>min(left.velocity_high,right.velocity_high,domain.velocity_high):continue
                lo,hi=sorted((a.effective_region_rms,b.effective_region_rms))
                spread=20*math.log10(hi/lo) if lo>0 else 0. if hi==0 else None
                results.append(AlternateLevelAudit(group,(left.name,right.name),lo,hi,spread,lo==0<hi))
    return tuple(results)


@dataclass(frozen=True,slots=True)
class AuditFinding:
    metric:str
    observed:float|None
    threshold:float
    relation:str
    zone:str|None=None
    other_zone:str|None=None


@dataclass(frozen=True,slots=True)
class ProgramAudit:
    rule:BankAuditRule
    coverage:CoverageAudit
    zones:tuple[ZoneAudit,...]
    alternates:tuple[AlternateLevelAudit,...]
    findings:tuple[AuditFinding,...]

    @property
    def passed(self):return not self.findings

    def summary(self,*,details=0,include_spans=False):
        return {'program':self.rule.program,'domain':asdict(self.rule.domain),'passed':self.passed,
            'coverage':self.coverage.summary(include_spans=include_spans), 'zone_count':len(self.zones),
            'alternate_pair_count':len(self.alternates),'finding_count':len(self.findings),
            'findings':[asdict(f) for f in self.findings[:details]], 'zones':[z.summary() for z in self.zones[:details]],
            'alternate_levels':[asdict(a) for a in self.alternates[:details]],
            'details_truncated':max(len(self.findings),len(self.zones),len(self.alternates))>details}


def _evaluate(rule,coverage,zone_rows,alternates):
    limits=rule.limits;findings=[]
    def check(metric,value,limit,relation,zone=None,other=None):
        if limit is not None and (value is None or (value>limit if relation=='maximum' else value<limit)):
            findings.append(AuditFinding(metric,value,limit,relation,zone,other))
    for field,limit,relation in (('covered_cells',limits.minimum_coverage,'minimum'),
        ('unsafe_nominal_cells',limits.maximum_unsafe_nominal,'maximum'),('unsafe_bend_cells',limits.maximum_unsafe_bend,'maximum'),
        ('unfiltered_downsampling_cells',limits.maximum_unfiltered_downsampling,'maximum')):
        check(field,getattr(coverage,field)/coverage.total_cells,limit,relation)
    for zone in zone_rows:
        check('zone_peak',zone.signal.peak,limits.maximum_zone_peak,'maximum',zone.name)
        check('zone_rms',zone.signal.rms,limits.minimum_zone_rms,'minimum',zone.name)
        check('zone_abs_dc',max(abs(x) for x in zone.signal.dc),limits.maximum_zone_dc,'maximum',zone.name)
        if zone.loop is not None:
            check('loop_step',zone.loop.maximum_step,limits.maximum_loop_step,'maximum',zone.name)
            check('loop_slope_change',zone.loop.maximum_slope_change,limits.maximum_loop_slope_change,'maximum',zone.name)
    for alternate in alternates:
        check('alternate_level_spread_db',alternate.spread_db,limits.maximum_alternate_level_spread_db,'maximum',*alternate.zones)
    return tuple(findings)


@dataclass(frozen=True,slots=True)
class BankAuditReport:
    bank_sha256:str
    preflight:AuditPreflight
    programs:tuple[ProgramAudit,...]

    @property
    def passed(self):return all(p.passed for p in self.programs)

    def summary(self,*,details=0,include_spans=False):
        _integer(details,'audit detail limit',0,MAX_REPORT_DETAILS)
        if type(include_spans) is not bool:raise SequenceError('include_spans must be Boolean')
        if include_spans and sum(len(p.coverage.spans) for p in self.programs)>MAX_REPORT_DETAILS:
            raise AudioLimitError('audit coverage spans exceed report budget')
        per_program=min(details,MAX_REPORT_DETAILS//len(self.programs))
        return {'protocol':'sonumio-bank-audit-report-v1','bank_sha256':self.bank_sha256,'policy_sha256':self.preflight.policy_sha256,
            'passed':self.passed,'programs':[p.summary(details=per_program,include_spans=include_spans) for p in self.programs],
            'findings':sum(len(p.findings) for p in self.programs),'sample_quality_is_numerical':True,
            'note_expression_pitch_not_included':True,'perceptual_quality_verified':False,'rights_verified':False}


def audit_bank(selection,policy,*,include_spans=False)->BankAuditReport:
    if type(include_spans) is not bool:raise SequenceError('include_spans must be Boolean')
    prep=preflight_bank_audit(selection,policy);cache={};reports=[];span_count=0
    for rule,program,zones in _selected(selection,policy):
        coverage=_coverage(rule,program,zones,selection.sources,policy.output_rate,include_spans)
        span_count+=len(coverage.spans)
        if span_count>MAX_REPORT_DETAILS:raise AudioLimitError('audit coverage spans exceed report budget')
        zone_reports=[]
        for zone in zones:
            key=(zone.source,zone.start,zone.stop)
            audio=selection.sources[zone.source]
            if key not in cache:cache[key]=_signal(audio,zone.start,zone.stop)
            signal=cache[key]
            loop=_loop(audio,zone) if zone.loop is not None else None
            zone_reports.append((zone,ZoneAudit(zone.name,zone.source,zone.start,zone.stop,zone.alternate_group,signal,loop,
                signal.rms*zone.gain*program.gain)))
        alternates=_alternates(zone_reports,rule.domain)
        rows=tuple(r for _,r in zone_reports)
        reports.append(ProgramAudit(rule,coverage,rows,alternates,_evaluate(rule,coverage,rows,alternates)))
    return BankAuditReport(selection.digest,prep,tuple(reports))
