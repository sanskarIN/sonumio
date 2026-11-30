"""Bounded, reference-relative pitch and level calibration of multisample zones.

Calibration is a numerical suggestion, not a pitch transcription engine.
The authored root selects a narrow search interval; an ambiguous, weak or
nonperiodic sample produces no tuning correction. Source samples remain
immutable and a proposal must be applied explicitly against a bank digest.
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
from .sample_instrument_model import InstrumentBank, InstrumentZone
from .sample_sequence import SequenceError, _integer, _label, _number, _tuple
from .sample_sequence_project import _sha

MAX_ANALYSIS_FRAMES = 65536
MAX_CALIBRATION_ZONES = 256
MAX_ANALYSIS_WORK = 16_777_216


@dataclass(frozen=True, slots=True)
class PitchCalibrationSettings:
    reference_a: float = 440.
    search_cents: float = 180.
    minimum_correlation: float = .85
    ambiguity_margin: float = .015
    minimum_rms: float = .0001
    minimum_cycles: int = 6
    maximum_frames: int = MAX_ANALYSIS_FRAMES

    def __post_init__(self):
        _number(self.reference_a, 'reference A4', 400, 480)
        _number(self.search_cents, 'pitch search cents', 10, 600)
        _number(self.minimum_correlation, 'minimum pitch correlation', .5, 1)
        _number(self.ambiguity_margin, 'ambiguity margin', 0, .2)
        _number(self.minimum_rms, 'minimum pitch RMS', 1e-8, 1)
        _integer(self.minimum_cycles, 'minimum pitch cycles', 3, 30)
        _integer(self.maximum_frames, 'pitch analysis frame cap', 256, MAX_ANALYSIS_FRAMES)


@dataclass(frozen=True, slots=True)
class SamplePitchReport:
    source_start: int
    source_stop: int
    sample_rate: int
    root_note: int
    reference_hz: float
    estimated_hz: float | None
    period_frames: float | None
    correlation: float | None
    alternate_correlation: float | None
    signal_rms: float
    status: str
    suggested_tuning_cents: float | None

    def as_dict(self) -> dict:
        return {**asdict(self), 'method': 'reference-constrained normalized autocorrelation',
                'model_inference': False, 'automatic_tuning_applied': False}


def _region(source: AudioBuffer, start: int, stop: int, maximum: int) -> np.ndarray:
    if not isinstance(source, AudioBuffer) or source.channels not in (1,2):
        raise SequenceError('expected mono/stereo calibration source')
    _integer(start, 'analysis source start', 0, source.frames-1)
    _integer(stop, 'analysis source stop', start+1, source.frames)
    if stop-start > maximum:
        raise AudioLimitError('analysis region exceeds explicit frame budget')
    return source.samples[:,start:stop].astype(np.float64)


def _normalized_correlation(values: np.ndarray, max_lag: int) -> np.ndarray:
    """Energy-normalized, channel-summed correlation with actual overlap.

    FFT zero padding excludes circular wrap. Summing channel powers rather
    than downmixing avoids cancelling an antiphase stereo source.
    """
    n = values.shape[1]
    size = 1 << (2*n-1).bit_length()
    spectrum = np.fft.rfft(values, n=size, axis=1)
    correlation = np.fft.irfft(np.sum(spectrum.real**2+spectrum.imag**2,axis=0),n=size)[:max_lag+1]
    energy = np.r_[0.,np.cumsum(np.sum(values*values,axis=0),dtype=np.float64)]
    lags = np.arange(max_lag+1)
    left = energy[n-lags]
    right = energy[n]-energy[lags]
    denominator = np.sqrt(np.maximum(left,0)*np.maximum(right,0))
    return np.clip(np.divide(correlation,denominator,out=np.zeros_like(correlation),where=denominator>0),-1,1)


def estimate_sample_pitch(source: AudioBuffer, start: int, stop: int, root_note: int,
                          settings: PitchCalibrationSettings = PitchCalibrationSettings()) -> SamplePitchReport:
    if type(settings) is not PitchCalibrationSettings:
        raise SequenceError('expected pitch calibration settings')
    _integer(root_note, 'calibration root note', 0,127)
    x = _region(source,start,stop,settings.maximum_frames)
    x -= x.mean(axis=1,keepdims=True)
    rms=float(np.sqrt(np.mean(x*x)))
    reference=settings.reference_a*2.**((root_note-69)/12.)
    rate=source.sample_rate
    expected_period=rate/reference
    factor=2.**(settings.search_cents/1200.)
    lo=max(2,math.floor(expected_period/factor));hi=math.ceil(expected_period*factor)
    def report(status, *, frequency=None, period=None, score=None, alternate=None, correction=None):
        return SamplePitchReport(start,stop,rate,root_note,reference,frequency,period,score,alternate,rms,status,correction)
    if rms < settings.minimum_rms:
        return report('quiet')
    # Require multiple periods in the real captured region, including the
    # lag overlap. Near-Nyquist root notes cannot be calibrated reliably.
    if expected_period/factor < 3 or hi+1 >= x.shape[1] or x.shape[1] < hi*settings.minimum_cycles:
        return report('insufficient_cycles')
    corr=_normalized_correlation(x,hi+1)
    candidates=[]
    for lag in range(lo,hi+1):
        if corr[lag]>=corr[lag-1] and corr[lag]>=corr[lag+1] and (corr[lag]>corr[lag-1] or corr[lag]>corr[lag+1]):
            candidates.append(lag)
    if not candidates:
        return report('no_local_peak',score=float(np.max(corr[lo:hi+1])))
    candidates.sort(key=lambda lag:(-corr[lag],abs(lag-expected_period),lag))
    lag=candidates[0]
    score=float(corr[lag]);alternate=float(corr[candidates[1]]) if len(candidates)>1 else None
    if score < settings.minimum_correlation:
        return report('weak_periodicity',score=score,alternate=alternate)
    if alternate is not None and score-alternate <= settings.ambiguity_margin:
        return report('ambiguous_periodicity',score=score,alternate=alternate)
    left,center,right=map(float,corr[lag-1:lag+2])
    curvature=left-2*center+right
    delta=.5*(left-right)/curvature if curvature<0 else 0.
    period=lag+max(-.5,min(.5,delta));frequency=rate/period
    correction=1200*math.log2(reference/frequency)
    if abs(correction)>settings.search_cents:
        return report('outside_search',frequency=frequency,period=period,score=score,alternate=alternate)
    return report('accepted',frequency=frequency,period=period,score=score,alternate=alternate,correction=correction)


@dataclass(frozen=True, slots=True)
class ZoneLevelReport:
    program: str
    zone: str
    source: str
    start: int
    stop: int
    peak: float
    rms: float
    dc: tuple[float,...]
    first_peak: float
    last_peak: float
    overrange_samples: int
    stereo_correlation: float | None
    loop_jump: float | None
    loop_slope_jump: float | None


def inspect_zone_level(source: AudioBuffer, program: str, zone: InstrumentZone) -> ZoneLevelReport:
    _label(program,'program name')
    if type(zone) is not InstrumentZone or not isinstance(source,AudioBuffer) or zone.stop>source.frames:
        raise SequenceError('invalid zone level source geometry')
    # Fixed blocks bound temporary float64 and support long multisamples.
    total=source.channels*(zone.stop-zone.start)
    peak=energy=0.;overrange=0
    dc=np.zeros(source.channels,dtype=np.float64);cross=0.;channel_energy=np.zeros_like(dc)
    for start in range(zone.start,zone.stop,16384):
        x=source.samples[:,start:min(start+16384,zone.stop)].astype(np.float64)
        peak=max(peak,float(np.max(np.abs(x))))
        e=np.sum(x*x,axis=1,dtype=np.float64);channel_energy+=e;energy+=float(e.sum());dc+=x.sum(axis=1)
        overrange+=int(np.count_nonzero(np.abs(x)>1))
        if source.channels==2: cross+=float(np.sum(x[0]*x[1],dtype=np.float64))
    correlation=None
    if source.channels==2 and np.all(channel_energy>0):
        correlation=float(np.clip(cross/math.sqrt(float(channel_energy[0]*channel_energy[1])),-1,1))
    jump=slope=None
    if zone.loop is not None:
        a,b=zone.loop.start,zone.loop.stop
        first=source.samples[:,a:a+2].astype(np.float64);last=source.samples[:,b-2:b].astype(np.float64)
        if zone.loop.mode=='forward':
            jump=float(np.max(np.abs(first[:,0]-last[:,1])))
            slope=float(np.max(np.abs((first[:,1]-first[:,0])-(last[:,1]-last[:,0]))))
        else:
            # Reflection negates the local derivative at each turning point.
            jump=0.;slope=2*float(max(np.max(np.abs(first[:,1]-first[:,0])),np.max(np.abs(last[:,1]-last[:,0]))))
    return ZoneLevelReport(program,zone.name,zone.source,zone.start,zone.stop,peak,math.sqrt(energy/total),
        tuple(float(v/(zone.stop-zone.start)) for v in dc),float(np.max(np.abs(source.samples[:,zone.start]))),
        float(np.max(np.abs(source.samples[:,zone.stop-1]))),overrange,correlation,jump,slope)


@dataclass(frozen=True, slots=True)
class CalibrationRequest:
    program: str
    zone: str
    start: int
    stop: int

    def __post_init__(self):
        _label(self.program,'calibration program');_label(self.zone,'calibration zone')
        _integer(self.start,'calibration start',0,192000*120-1)
        _integer(self.stop,'calibration stop',self.start+1,192000*120)


@dataclass(frozen=True, slots=True)
class CalibrationRow:
    program: str
    zone: str
    source_sha256: str
    prior_tuning: float
    pitch: SamplePitchReport
    level: ZoneLevelReport


@dataclass(frozen=True, slots=True)
class BankCalibration:
    bank_sha256: str
    rows: tuple[CalibrationRow,...]
    settings: PitchCalibrationSettings

    def as_dict(self) -> dict:
        return {'protocol':'sonumio-bank-calibration-v1','bank_sha256':self.bank_sha256,'settings':asdict(self.settings),
                'rows':[asdict(row) for row in self.rows],'tuning_applied':False,'rights_verified':False}


def calibrate_bank(bank: InstrumentBank, sources: Mapping[str,AudioBuffer], requests: tuple[CalibrationRequest,...],
                   settings: PitchCalibrationSettings=PitchCalibrationSettings()) -> BankCalibration:
    if type(bank) is not InstrumentBank or type(settings) is not PitchCalibrationSettings:
        raise SequenceError('expected bank and pitch calibration settings')
    _tuple(requests,CalibrationRequest,'calibration requests',1,MAX_CALIBRATION_ZONES)
    keys=[(r.program,r.zone) for r in requests]
    if len(set(keys))!=len(keys): raise SequenceError('duplicate zone calibration request')
    table={(p.name,z.name):z for p in bank.programs for z in p.zones}
    if set(keys)-set(table): raise SequenceError('unknown calibration zone')
    work=0
    for request,key in zip(requests,keys):
        z=table[key]
        if not z.start<=request.start<request.stop<=z.stop:
            raise SequenceError('calibration analysis must lie within zone')
        if request.stop-request.start>settings.maximum_frames:
            raise AudioLimitError('calibration region exceeds frame cap')
        work+=2*(z.stop-z.start)+8*(request.stop-request.start)
    if work>MAX_ANALYSIS_WORK: raise AudioLimitError('bank calibration aggregate work exceeds budget')
    bound=bank.bind(sources);identities={a.name:a for a in bank.assets}
    rows=[]
    for request,key in zip(requests,keys):
        z=table[key];source=bound[z.source]
        pitch=estimate_sample_pitch(source,request.start,request.stop,z.root_note,settings)
        rows.append(CalibrationRow(*key,identities[z.source].sha256,z.tuning_cents,pitch,inspect_zone_level(source,key[0],z)))
    return BankCalibration(sha256(encode_bank(bank)).hexdigest(),tuple(rows),settings)


def apply_calibration(bank: InstrumentBank, sources: Mapping[str,AudioBuffer], report: BankCalibration, *,
                      selected: tuple[tuple[str,str],...], maximum_correction: float=100.) -> InstrumentBank:
    """Apply a recomputed, explicitly selected calibration against exact PCM.

    The report is treated as untrusted; recompute the same numerical result
    before accepting it. Replaces the absolute tuning value, not an additive
    correction to the previous tuning (avoids repeated calibration drift).
    """
    if type(bank) is not InstrumentBank or type(report) is not BankCalibration:
        raise SequenceError('expected bank calibration')
    _number(maximum_correction,'maximum tuning correction',0,600)
    _sha(report.bank_sha256)
    if sha256(encode_bank(bank)).hexdigest()!=report.bank_sha256:
        raise AudioIntegrityError('calibration bank digest mismatch')
    if type(selected) is not tuple or not selected or any(type(k) is not tuple or len(k)!=2 or any(type(x) is not str for x in k) for k in selected):
        raise SequenceError('invalid calibration selection')
    if len(set(selected))!=len(selected): raise SequenceError('duplicate calibration selection')
    rows={(row.program,row.zone):row for row in report.rows}
    if set(selected)-set(rows): raise SequenceError('selected calibration not in report')
    requests=tuple(CalibrationRequest(row.program,row.zone,row.pitch.source_start,row.pitch.source_stop) for row in report.rows)
    if calibrate_bank(bank,sources,requests,report.settings)!=report:
        raise AudioIntegrityError('calibration report does not reproduce')
    updates={}
    for key in selected:
        row=rows[key];value=row.pitch.suggested_tuning_cents
        if row.pitch.status!='accepted' or value is None or abs(value-row.prior_tuning)>maximum_correction:
            raise SequenceError('calibration is uncertain or exceeds correction limit')
        updates[key]=value
    return InstrumentBank(bank.assets,tuple(replace(p,zones=tuple(replace(z,tuning_cents=updates[(p.name,z.name)])
        if (p.name,z.name) in updates else z for z in p.zones)) for p in bank.programs))
