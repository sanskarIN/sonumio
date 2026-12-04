"""Source-verified bounded stereo band coherence and mono fold-down analysis.

This Welch-style diagnostic separates stereo fold-down retention across
frequency bands. It is not a physical inter-channel phase measurement,
psychoacoustic rating, surround downmix, trained model, or certified
broadcast true-peak meter. Only 48 kHz stereo PCM is supported.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from .errors import AudioContractError, AudioIntegrityError, AudioLimitError
from .streaming import FramePacket
from .wave_reader import WavPacketReader

REFERENCE_RATE = 48_000
MAX_DURATION_SECONDS = 120
MAX_FRAME_COUNT = REFERENCE_RATE * MAX_DURATION_SECONDS
MAX_PACKET_FRAMES = 65_536
MAX_FFT_FRAMES = 8192
MIN_FFT_FRAMES = 256
MAX_BANDS = 32
MAX_WINDOWS = 80_000
MAX_WORK = 160_000_000
DEFAULT_BAND_EDGES_HZ = (0., 125., 500., 2_000., 6_000., 12_000., 24_000.)
REPORT_FORMAT = 'sonumio-verified-stereo-band-spectrum-v1'


def _number(value, name, minimum, maximum):
    if type(value) not in (int,float) or not math.isfinite(value) or not minimum<=value<=maximum:
        raise AudioContractError(f'{name} must be finite in [{minimum},{maximum}]')
    return float(value)


def _count(value, name, minimum, maximum):
    if type(value) is not int or not minimum<=value<=maximum:
        raise AudioContractError(f'{name} must be an integer in [{minimum},{maximum}]')
    return value


@dataclass(frozen=True, slots=True)
class StereoBandPlan:
    fft_frames: int = 1024
    hop_frames: int = 512
    edges_hz: tuple[float,...] = DEFAULT_BAND_EDGES_HZ
    include_partial_tail: bool = False

    def __post_init__(self):
        _count(self.fft_frames, 'FFT length', MIN_FFT_FRAMES, MAX_FFT_FRAMES)
        if self.fft_frames & (self.fft_frames-1):
            raise AudioContractError('FFT length must be a power of two')
        _count(self.hop_frames, 'hop length', 1, self.fft_frames)
        if type(self.include_partial_tail) is not bool:
            raise AudioContractError('include_partial_tail must be boolean')
        if (type(self.edges_hz) is not tuple or not 2<=len(self.edges_hz)<=MAX_BANDS+1):
            raise AudioContractError('Expected 2..33 strict band edges')
        previous=-1.
        for edge in self.edges_hz:
            value=_number(edge,'spectral band edge',0.,REFERENCE_RATE/2)
            if value<=previous:
                raise AudioContractError('Spectral band edges must increase strictly')
            previous=value
        if self.edges_hz[0]!=0 or self.edges_hz[-1]!=REFERENCE_RATE/2:
            raise AudioContractError('Spectral band edges must cover 0..24 kHz exactly')
        frequency=REFERENCE_RATE/self.fft_frames
        for start,stop in zip(self.edges_hz,self.edges_hz[1:]):
            # A band with no FFT centers cannot produce meaningful power.
            first=math.ceil(start/frequency)
            last=math.ceil(stop/frequency) if stop!=REFERENCE_RATE/2 else self.fft_frames//2+1
            if last<=first:
                raise AudioContractError('Every spectral band must contain an FFT center')

    def window_count(self,frames):
        _count(frames,'expected PCM frames',1,MAX_FRAME_COUNT)
        complete = (1 + (frames - self.fft_frames) // self.hop_frames
                    if frames >= self.fft_frames else 0)
        if not self.include_partial_tail:
            return max(1, complete)
        # A final zero-padded window starts at the next hop, if any
        # real source frames remain after the last complete window.
        return complete + int(frames > complete * self.hop_frames)


@dataclass(frozen=True, slots=True)
class StereoBandLimits:
    minimum_mono_retention: float | None = None
    minimum_coherence_magnitude_squared: float | None = None
    minimum_band_reference_rms: float = 0.0001

    def __post_init__(self):
        for name in ('minimum_mono_retention','minimum_coherence_magnitude_squared'):
            val=getattr(self,name)
            if val is not None:
                _number(val,name,0.,1.)
        _number(self.minimum_band_reference_rms,'minimum reference band RMS',0.,10.)

    @property
    def digest(self):
        return sha256(json.dumps(asdict(self),sort_keys=True,allow_nan=False,
                                 separators=(',',':')).encode('ascii')).hexdigest()


@dataclass(frozen=True,slots=True)
class StereoBand:
    low_hz: float
    high_hz: float
    reference_rms: float
    left_rms: float
    right_rms: float
    mono_rms: float
    side_rms: float
    mono_retention: float | None
    coherence_magnitude_squared: float | None
    cross_power_real: float
    cross_power_imag: float
    usable: bool

    def as_dict(self):
        return asdict(self)


@dataclass(frozen=True,slots=True)
class StereoBandFinding:
    band: int
    code: str
    measured: float | None
    limit: float
    unit: str

    def as_dict(self):
        return asdict(self)


@dataclass(frozen=True,slots=True)
class StereoBandReport:
    sample_rate: int
    frames: int
    plan: StereoBandPlan
    limits: StereoBandLimits
    windows: int
    short_zero_padded_window: bool
    omitted_tail_frames: int
    bands: tuple[StereoBand,...]
    findings: tuple[StereoBandFinding,...]
    source_sha256: str | None = None
    protocol: str = REPORT_FORMAT
    partial_tail_window_added: bool = False

    @property
    def passed(self):
        return not self.findings

    def as_dict(self):
        plan_record = asdict(self.plan)
        if not self.plan.include_partial_tail:
            plan_record.pop('include_partial_tail')
        document = {'protocol':self.protocol, 'sample_rate':self.sample_rate,
            'channels':2,'frames':self.frames,'plan':plan_record,
            'limits':asdict(self.limits),'policy_sha256':self.limits.digest,
            'windows':self.windows,'short_zero_padded_window':self.short_zero_padded_window,
            'omitted_tail_frames':self.omitted_tail_frames,
            'bands':[b.as_dict() for b in self.bands],
            'findings':[f.as_dict() for f in self.findings],
            'passed':self.passed,'source_sha256':self.source_sha256,
            'source_verified':self.source_sha256 is not None,
            'physical_phase_measured':False,'listening_quality_assessed':False,
            'certified_true_peak_measured':False,'model_inference':False}
        if self.plan.include_partial_tail:
            document['partial_tail_window_added'] = self.partial_tail_window_added
        return document


class StereoBandAccumulator:
    """Packet-independent Welch auto/cross power analysis with O(FFT) memory.

    One-sided PSD-bin powers are scaled so their sum equals Hann-windowed
    mean-square PCM. Both bands and cross power are averaged across the same
    complete windows; final incomplete tail is omitted explicitly.
    """

    def __init__(self, sample_rate:int,channels:int,*,plan=StereoBandPlan(),
                 limits=StereoBandLimits(),expected_frames:int|None=None):
        if type(sample_rate) is not int or sample_rate!=REFERENCE_RATE or type(channels) is not int or channels!=2:
            raise AudioContractError('Stereo spectrum requires 48 kHz 2-channel PCM')
        if type(plan) is not StereoBandPlan or type(limits) is not StereoBandLimits:
            raise AudioContractError('Expected exact stereo band plan and limits')
        if expected_frames is not None:
            count=plan.window_count(expected_frames)
            if count>MAX_WINDOWS or count*plan.fft_frames*channels>MAX_WORK:
                raise AudioLimitError('Spectral work exceeds bounded budget')
        self.sample_rate=sample_rate
        self.channels=channels
        self.plan=plan
        self.limits=limits
        self.expected_frames=expected_frames
        self.frames_seen=0
        self._buffer=np.zeros((2,0),dtype=np.float32)
        self._finished=False
        self._windows=0
        n=plan.fft_frames
        self._window=np.hanning(n+1)[:-1].astype(np.float64)
        scale=n*np.sum(self._window*self._window)
        self._factor=np.full(n//2+1,2./scale,dtype=np.float64)
        self._factor[0]=1./scale
        self._factor[-1]=1./scale
        self._power_left=np.zeros(n//2+1,dtype=np.float64)
        self._power_right=np.zeros(n//2+1,dtype=np.float64)
        self._cross=np.zeros(n//2+1,dtype=np.complex128)
        # Direct mid/side FFT powers avoid catastrophic cancellation when
        # two channels have nearly equal and opposite spectra.
        self._mid_power=np.zeros(n//2+1,dtype=np.float64)
        self._side_power=np.zeros(n//2+1,dtype=np.float64)
        self._next_start=0

    @property
    def retained_frames(self):
        return self._buffer.shape[1]

    def _process(self,values):
        n=self.plan.fft_frames
        x=np.fft.rfft(values[0].astype(np.float64)*self._window)
        y=np.fft.rfft(values[1].astype(np.float64)*self._window)
        self._power_left += (x.real*x.real+x.imag*x.imag)*self._factor
        self._power_right += (y.real*y.real+y.imag*y.imag)*self._factor
        self._cross += np.conj(x)*y*self._factor
        mid=(x+y)*.5
        side=(x-y)*.5
        self._mid_power += (mid.real*mid.real+mid.imag*mid.imag)*self._factor
        self._side_power += (side.real*side.real+side.imag*side.imag)*self._factor
        self._windows+=1

    def update(self,packet:FramePacket):
        if self._finished:
            raise AudioContractError('Cannot update completed stereo spectrum')
        if (not isinstance(packet,FramePacket) or packet.sample_rate!=REFERENCE_RATE or
            packet.channels!=2 or packet.start_frame!=self.frames_seen):
            raise AudioContractError('Stereo band packets must be contiguous')
        if not 1<=packet.frames<=MAX_PACKET_FRAMES:
            raise AudioLimitError('Stereo band packet exceeds bounded length')
        new_frames=self.frames_seen+packet.frames
        if new_frames>MAX_FRAME_COUNT or (self.expected_frames is not None and new_frames>self.expected_frames):
            raise AudioLimitError('Stereo band source exceeds declared frame limit')
        count=self.plan.window_count(new_frames)
        if count>MAX_WINDOWS or count*self.plan.fft_frames*2>MAX_WORK:
            raise AudioLimitError('Stereo band FFT work budget exceeded')
        self._buffer=np.concatenate((self._buffer,packet.samples),axis=1)
        self.frames_seen=new_frames
        n=self.plan.fft_frames
        while self._buffer.shape[1]>=n:
            self._process(self._buffer[:,:n])
            self._buffer=self._buffer[:,self.plan.hop_frames:]
            self._next_start+=self.plan.hop_frames

    def finish(self):
        if self._finished or not self.frames_seen:
            raise AudioIntegrityError('Cannot finalize empty or finalized stereo spectrum')
        if self.expected_frames is not None and self.frames_seen!=self.expected_frames:
            raise AudioIntegrityError('Incomplete stereo spectrum expected frame count')
        short=self._windows==0
        if short:
            padded=np.zeros((2,self.plan.fft_frames),dtype=np.float32)
            padded[:,:self._buffer.shape[1]]=self._buffer
            self._process(padded)
        padded_tail = False
        if not short and self.plan.include_partial_tail and self._buffer.shape[1]:
            # Include the remaining real samples in a final Hann
            # window. The default omitting behavior is unchanged.
            padded = np.zeros((2,self.plan.fft_frames), dtype=np.float32)
            padded[:,:self._buffer.shape[1]] = self._buffer
            self._process(padded)
            padded_tail = True
        last_end = ((self._windows-1)*self.plan.hop_frames+self.plan.fft_frames
                    if not short and not padded_tail else self.frames_seen)
        omitted = self.frames_seen-last_end
        if omitted < 0:
            raise AudioIntegrityError('Stereo FFT windows exceed declared source')
        ll=self._power_left/self._windows
        rr=self._power_right/self._windows
        cross=self._cross/self._windows
        mid_psd=self._mid_power/self._windows
        side_psd=self._side_power/self._windows
        bins=[]
        rules=[]
        df=REFERENCE_RATE/self.plan.fft_frames
        edges=self.plan.edges_hz
        for i,(low,high) in enumerate(zip(edges,edges[1:])):
            first=math.ceil(low/df)
            end=math.ceil(high/df) if high!=REFERENCE_RATE/2 else self.plan.fft_frames//2+1
            p_left=float(np.sum(ll[first:end]))
            p_right=float(np.sum(rr[first:end]))
            c=complex(np.sum(cross[first:end]))
            independent=(p_left+p_right)/2
            mono=max(0.,float(np.sum(mid_psd[first:end])))
            side=max(0.,float(np.sum(side_psd[first:end])))
            usable=independent>0
            coherence=(min(1.,max(0.,abs(c)**2/(p_left*p_right)))
                       if p_left>0 and p_right>0 else None)
            retention=(min(1.,math.sqrt(mono/independent)) if usable else None)
            reference_rms=math.sqrt(independent)
            band=StereoBand(float(low),float(high),reference_rms,
                math.sqrt(p_left),math.sqrt(p_right),math.sqrt(mono),math.sqrt(side),
                retention,coherence,float(c.real),float(c.imag),usable)
            bins.append(band)
            if self.limits.minimum_mono_retention is not None:
                if reference_rms<self.limits.minimum_band_reference_rms or (
                    retention is None or retention<self.limits.minimum_mono_retention):
                    rules.append(StereoBandFinding(i,'mono-retention-low',
                        retention,self.limits.minimum_mono_retention,'fraction'))
            if self.limits.minimum_coherence_magnitude_squared is not None:
                if reference_rms<self.limits.minimum_band_reference_rms or (
                    coherence is None or coherence<self.limits.minimum_coherence_magnitude_squared):
                    rules.append(StereoBandFinding(i,'coherence-low',coherence,
                        self.limits.minimum_coherence_magnitude_squared,'fraction_squared'))
        self._finished=True
        self._buffer=np.zeros((2,0),dtype=np.float32)
        return StereoBandReport(REFERENCE_RATE,self.frames_seen,self.plan,self.limits,
            self._windows,short,omitted,tuple(bins),tuple(rules),
            partial_tail_window_added=padded_tail)


def inspect_verified_stereo_bands(path: str | Path,*,
        expected_sha256:str|None=None, plan=StereoBandPlan(),
        limits=StereoBandLimits(),packet_frames=8192)->StereoBandReport:
    if type(packet_frames) is not int or not 1<=packet_frames<=MAX_PACKET_FRAMES:
        raise AudioContractError('Invalid spectral inspection packet size')
    with WavPacketReader(path,packet_frames=packet_frames,expected_sha256=expected_sha256) as reader:
        meter=StereoBandAccumulator(reader.info.sample_rate,reader.info.channels,
            plan=plan,limits=limits,expected_frames=reader.info.frames)
        for packet in reader:
            meter.update(packet)
        if reader.state!='verified' or reader.verified_sha256 is None:
            raise AudioIntegrityError('Stereo band inspection has not authenticated WAV bytes')
        # Only this reader-authenticated path may attach an original WAV digest.
        return replace(meter.finish(),source_sha256=reader.verified_sha256)
