"""Pitch-aware forward-loop fitting for a specific immutable multisample zone.

Candidates compare two equal-phase PCM windows on the effective repeat clock
(length minus crossfade). A predicted integer-cycle pitch error, amplitude
mismatch and seam step are separately observable. Nothing is tuned or cut
without an explicitly selected, source-bound reproducible proposal.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import math
from typing import Mapping

import numpy as np

from .contracts import AudioBuffer
from .errors import AudioIntegrityError, AudioLimitError
from .sample_instrument_io import encode_bank
from .sample_instrument_model import InstrumentBank, InstrumentZone, SampleLoop
from .sample_instrument_calibration import PitchCalibrationSettings, estimate_sample_pitch
from .sample_sequence import SequenceError, MAX_FRAMES, _integer, _label, _number

MAX_SEARCH_RADIUS = 4096
MAX_WINDOW = 2048
MAX_CANDIDATES = 50000
MAX_WORK = 32_000_000


@dataclass(frozen=True,slots=True)
class LoopFitRequest:
    program: str
    zone: str
    analysis_start: int
    analysis_stop: int
    preferred_start: int
    preferred_stop: int
    start_radius: int = 32
    stop_radius: int = 32
    stride: int = 1
    crossfade: int = 0
    comparison_frames: int = 64
    max_pitch_error_cents: float = 25.
    minimum_correlation: float = .9
    maximum_relative_mismatch: float = .35
    maximum_relative_step: float = 1.
    minimum_window_rms: float = .0001
    pitch_settings: PitchCalibrationSettings = PitchCalibrationSettings()

    def __post_init__(self):
        _label(self.program,'loop program');_label(self.zone,'loop zone')
        _integer(self.analysis_start,'loop pitch analysis start',0,MAX_FRAMES-1)
        _integer(self.analysis_stop,'loop pitch analysis stop',self.analysis_start+1,MAX_FRAMES)
        _integer(self.preferred_start,'preferred loop start',0,MAX_FRAMES-2)
        _integer(self.preferred_stop,'preferred loop stop',self.preferred_start+2,MAX_FRAMES)
        _integer(self.start_radius,'loop start radius',0,MAX_SEARCH_RADIUS)
        _integer(self.stop_radius,'loop stop radius',0,MAX_SEARCH_RADIUS)
        _integer(self.stride,'loop search stride',1,MAX_SEARCH_RADIUS)
        _integer(self.crossfade,'loop crossfade',0,MAX_WINDOW)
        _integer(self.comparison_frames,'loop comparison frames',4,MAX_WINDOW)
        _number(self.max_pitch_error_cents,'loop pitch tolerance',.01,100)
        _number(self.minimum_correlation,'loop minimum correlation',0,1)
        _number(self.maximum_relative_mismatch,'loop relative mismatch',0,2)
        _number(self.maximum_relative_step,'loop relative seam step',0,4)
        _number(self.minimum_window_rms,'loop minimum RMS',1e-8,1)
        if type(self.pitch_settings) is not PitchCalibrationSettings: raise SequenceError('expected pitch calibration settings')


@dataclass(frozen=True,slots=True)
class LoopCandidate:
    loop: SampleLoop
    effective_period: int
    cycles: int
    pitch_error_cents: float
    correlation: float
    relative_mismatch: float
    relative_seam_step: float
    rms: float
    rank_cost: float


@dataclass(frozen=True,slots=True)
class LoopFitReport:
    bank_sha256: str
    source_sha256: str
    request: LoopFitRequest
    measured_period: float | None
    status: str
    examined: int
    qualified: int
    candidates: tuple[LoopCandidate,...]

    def as_dict(self):
        return {'protocol':'sonumio-instrument-loopfit-v1',**asdict(self),
                'pitch_basis':'reference-constrained measured PCM period','source_modified':False,
                'perceptual_seamlessness_verified':False,'tuning_applied':False}


def _positions(center,radius,stride,low,high):
    return tuple(sorted({v for v in range(center-radius,center+radius+1,stride) if low<=v<=high}
                        | ({center} if low<=center<=high else set())))


def _evaluate(x,start,stop,fade,window,period,request):
    width=stop-start-fade
    if width<2 or fade>(stop-start)//2 or width<window:
        return None
    cycles=max(1,round(width/period))
    error=1200*math.log2(cycles*period/width)
    if abs(error)>request.max_pitch_error_cents:return None
    # Equal-phase comparison uses the preceding windows when both are in
    # bounds. Near source start, compare forward windows instead. Never
    # read across the declared zone or compare a window with itself.
    phase=stop-fade
    if start>=window:
        a=x[:,start-window:start];b=x[:,phase-window:phase]
    elif phase+window<=x.shape[1]:
        a=x[:,start:start+window];b=x[:,phase:phase+window]
    else:return None
    energy=float(np.mean(a*a+b*b)/2);rms=math.sqrt(energy)
    if rms<request.minimum_window_rms:return None
    ac=a-a.mean(axis=1,keepdims=True);bc=b-b.mean(axis=1,keepdims=True)
    denominator=math.sqrt(float(np.sum(ac*ac)*np.sum(bc*bc)))
    if denominator==0:return None
    correlation=float(np.clip(np.sum(ac*bc)/denominator,-1,1))
    mismatch=float(np.sqrt(np.mean((a-b)**2))/rms)
    # Exact integer positions used by the nearest/linear forward renderer.
    last=x[:,stop-1]
    if fade:
        alpha=(fade-1)/fade
        last=last*(1-alpha)+x[:,start+fade-1]*alpha
    first=x[:,start+fade]
    step=float(np.max(np.abs(first-last))/rms)
    if correlation<request.minimum_correlation or mismatch>request.maximum_relative_mismatch or step>request.maximum_relative_step:return None
    cost=mismatch+(1-correlation)+step*.25+abs(error)/request.max_pitch_error_cents*.1
    return width,cycles,error,correlation,mismatch,step,rms,cost


def fit_instrument_loop(bank:InstrumentBank,sources:Mapping[str,AudioBuffer],request:LoopFitRequest,*,retain=8)->LoopFitReport:
    if type(bank) is not InstrumentBank or type(request) is not LoopFitRequest:raise SequenceError('expected bank and loop fit request')
    _integer(retain,'retained loop candidates',1,32)
    zone=next((z for p in bank.programs if p.name==request.program for z in p.zones if z.name==request.zone),None)
    if zone is None:raise SequenceError('unknown instrument loop zone')
    if zone.reverse or zone.trigger!='attack':raise SequenceError('forward looping requires an attack zone without reverse playback')
    if not zone.start<=request.analysis_start<request.analysis_stop<=zone.stop:
        raise SequenceError('loop pitch analysis outside source zone')
    if not zone.start<=request.preferred_start<request.preferred_stop<=zone.stop:
        raise SequenceError('preferred loop outside source zone')
    starts=_positions(request.preferred_start,request.start_radius,request.stride,zone.start,zone.stop-2)
    stops=_positions(request.preferred_stop,request.stop_radius,request.stride,zone.start+2,zone.stop)
    count=len(starts)*len(stops)
    if count>MAX_CANDIDATES or count*request.comparison_frames*2>MAX_WORK:raise AudioLimitError('instrument loop fitting exceeds candidate work budget')
    bound=bank.bind(sources);source=bound[zone.source];identity=next(a for a in bank.assets if a.name==zone.source)
    bank_digest=sha256(encode_bank(bank)).hexdigest()
    pitch=estimate_sample_pitch(source,request.analysis_start,request.analysis_stop,zone.root_note,request.pitch_settings)
    def report(status,examined=0,qualified=0,candidates=()):
        return LoopFitReport(bank_digest,identity.sha256,request,pitch.period_frames,status,examined,qualified,candidates)
    if pitch.status!='accepted' or pitch.period_frames is None:return report('pitch_uncertain')
    # Only materialize the candidate neighborhoods. Keep their relative
    # coordinate origin so offsets remain exact after a bank trim.
    base=max(zone.start,min(starts)-request.comparison_frames)
    end=min(zone.stop,max(stops)+request.comparison_frames)
    if (end-base)*source.channels>MAX_WORK:raise AudioLimitError('loop fit PCM snapshot exceeds budget')
    x=source.samples[:,base:end].astype(np.float64)
    candidates=[];examined=0
    for start in starts:
        for stop in stops:
            if stop-start<2:continue
            examined+=1
            row=_evaluate(x,start-base,stop-base,request.crossfade,request.comparison_frames,pitch.period_frames,request)
            if row is not None:candidates.append(LoopCandidate(SampleLoop(start,stop,crossfade=request.crossfade),*row))
    candidates.sort(key=lambda c:(c.rank_cost,abs(c.loop.start-request.preferred_start)+abs(c.loop.stop-request.preferred_stop),c.loop.start,c.loop.stop))
    return report('accepted' if candidates else 'no_qualified_loop',examined,len(candidates),tuple(candidates[:retain]))


def apply_instrument_loop(bank:InstrumentBank,sources:Mapping[str,AudioBuffer],report:LoopFitReport,*,rank=0)->InstrumentBank:
    if type(report) is not LoopFitReport or type(bank) is not InstrumentBank:raise SequenceError('expected loop fit report')
    if sha256(encode_bank(bank)).hexdigest()!=report.bank_sha256:raise AudioIntegrityError('stale loop fit bank')
    if report.status!='accepted' or not report.candidates:raise SequenceError('no qualified loop to apply')
    _integer(rank,'loop candidate rank',0,len(report.candidates)-1)
    if fit_instrument_loop(bank,sources,report.request,retain=len(report.candidates))!=report:
        raise AudioIntegrityError('instrument loop fit report does not reproduce')
    choice=report.candidates[rank].loop
    return InstrumentBank(bank.assets,tuple(replace(p,zones=tuple(replace(z,loop=choice)
       if (p.name,z.name)==(report.request.program,report.request.zone) else z for z in p.zones)) for p in bank.programs))
