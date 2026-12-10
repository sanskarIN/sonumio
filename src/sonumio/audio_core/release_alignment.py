"""Numerical frame-delay, gain and polarity diagnostics for two verified WAVs.

No mastering, shift correction, resampling or audio alteration is performed.
Three source-clock windows are measured with a finite signed delay search.
Correlation on centered PCM distinguishes offset/gain changes from DC bias.
This is a bounded mathematical reference, not a perceptual comparison.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from .errors import AudioContractError, AudioIntegrityError, AudioLimitError
from .wave_reader import WavPacketReader

MAX_WINDOW_FRAMES = 8192
MAX_LAG_FRAMES = 1024
MAX_PACKET_FRAMES = 65_536
MAX_DURATION_SECONDS = 120
MAX_WORK_PRODUCTS = 128_000_000
MAX_RETAINED_WINDOWS = 3


@dataclass(frozen=True, slots=True)
class AlignmentSettings:
    window_frames: int = 4096
    max_lag_frames: int = 256
    packet_frames: int = 8192
    minimum_reference_rms: float = 1.e-5
    maximum_abs_lag_frames: int | None = None
    minimum_abs_correlation: float | None = None
    maximum_window_lag_spread: int | None = None
    allow_polarity_inversion: bool = True

    def __post_init__(self):
        if (type(self.window_frames) is not int or
            not 256 <= self.window_frames <= MAX_WINDOW_FRAMES or
            self.window_frames & (self.window_frames - 1)):
            raise AudioContractError("Alignment windows must be powers of two from 256..8192")
        if type(self.max_lag_frames) is not int or not 0 <= self.max_lag_frames <= MAX_LAG_FRAMES:
            raise AudioContractError("Maximum search lag must be 0..1024 frames")
        if type(self.packet_frames) is not int or not 1<=self.packet_frames<=MAX_PACKET_FRAMES:
            raise AudioContractError("Invalid alignment read packet size")
        if (type(self.minimum_reference_rms) not in (float,int) or
            not math.isfinite(self.minimum_reference_rms) or
            not 0 <= self.minimum_reference_rms <= 1.):
            raise AudioContractError("Reference activity RMS must be 0..1")
        for name in ("maximum_abs_lag_frames", "maximum_window_lag_spread"):
            value=getattr(self,name)
            if value is not None and (type(value) is not int or not 0<=value<=self.max_lag_frames*2):
                raise AudioContractError(name+" exceeds configured lag search")
        if self.minimum_abs_correlation is not None and (
            type(self.minimum_abs_correlation) not in (int,float) or
            not math.isfinite(self.minimum_abs_correlation) or
            not 0 <= self.minimum_abs_correlation <= 1):
            raise AudioContractError("Minimum alignment similarity must lie in 0..1")
        if type(self.allow_polarity_inversion) is not bool:
            raise AudioContractError("Polarity policy must be boolean")

    def preflight(self,frames:int,channels:int)->None:
        if type(frames) is not int or not 1<=frames<=MAX_DURATION_SECONDS*192000:
            raise AudioLimitError("Alignment source duration out of bounded range")
        if type(channels) is not int or channels not in (1,2):
            raise AudioContractError("Alignment currently supports mono/stereo only")
        if frames < self.window_frames+2*self.max_lag_frames:
            raise AudioLimitError("Alignment stream too short for search radius")
        work=3*channels*self.window_frames*(2*self.max_lag_frames+1)
        if work>MAX_WORK_PRODUCTS:
            raise AudioLimitError("Alignment correlation work exceeds numeric budget")


@dataclass(frozen=True, slots=True)
class AlignmentWindow:
    start_frame: int
    stop_frame: int
    signed_lag_frames: int | None
    signed_correlation: float | None
    absolute_correlation: float | None
    amplitude_ratio: float | None
    centered_residual_rms: float | None
    reference_rms: float
    usable: bool

    def as_dict(self):
        return asdict(self)


@dataclass(frozen=True, slots=True)
class AlignmentFinding:
    code: str
    measured: float | int | None
    limit: float | int
    unit: str

    def as_dict(self):
        return asdict(self)


@dataclass(frozen=True, slots=True)
class VerifiedReleaseAlignment:
    baseline_sha256: str
    candidate_sha256: str
    sample_rate: int
    channels: int
    frames: int
    settings: AlignmentSettings
    windows: tuple[AlignmentWindow,...]
    findings: tuple[AlignmentFinding,...]
    protocol: str = "sonumio-sha-verified-release-waveform-alignment-v1"

    @property
    def passed(self):
        return not self.findings

    def as_dict(self):
        valid=[w for w in self.windows if w.usable]
        lags=[w.signed_lag_frames for w in valid]
        strongest=max(valid,key=lambda x:x.absolute_correlation) if valid else None
        return {
            "protocol":self.protocol,
            "baseline_sha256":self.baseline_sha256,
            "candidate_sha256":self.candidate_sha256,
            "sample_rate":self.sample_rate,"channels":self.channels,
            "frames":self.frames,"settings":asdict(self.settings),
            "windows":[w.as_dict() for w in self.windows],
            "usable_windows":len(valid),"evaluated_windows":len(self.windows),
            "lag_range_frames":max(lags)-min(lags) if lags else None,
            "strongest_signed_lag_frames":strongest.signed_lag_frames if strongest else None,
            "strongest_signed_correlation":strongest.signed_correlation if strongest else None,
            "findings":[f.as_dict() for f in self.findings],
            "passed":self.passed,"both_sources_verified":True,
            "audio_modified":False,"model_inference":False,
            "perceptual_quality_verified":False,
        }

    @property
    def digest(self):
        raw=json.dumps(self.as_dict(),sort_keys=True,separators=(",", ":"),
                       ensure_ascii=True,allow_nan=False).encode("ascii")
        return sha256(raw).hexdigest()


def frame_windows(frames:int,settings:AlignmentSettings)->tuple[int,...]:
    """Three exact well-separated origins; no random sampling."""
    if type(settings) is not AlignmentSettings:
        raise AudioContractError("Expected alignment settings")
    settings.preflight(frames,1)
    lo=settings.max_lag_frames
    hi=frames-settings.window_frames-settings.max_lag_frames
    return tuple(dict.fromkeys((lo,(lo+hi)//2,hi)))


def _capture(reader:WavPacketReader,ranges:tuple[tuple[int,int],...])->tuple[np.ndarray,...]:
    """Retain only requested slices, then require full WAV SHA verification."""
    slots=[]
    for start,stop in ranges:
        if not 0<=start<stop<=reader.info.frames:
            raise AudioContractError("Invalid absolute capture interval")
        slots.append(np.empty((reader.info.channels,stop-start),dtype=np.float32))
    filled=[0]*len(slots)
    for packet in reader:
        for i,(start,stop) in enumerate(ranges):
            left=max(start,packet.start_frame)
            right=min(stop,packet.stop_frame)
            if right>left:
                offset=left-start
                slots[i][:,offset:offset+(right-left)]=packet.samples[:,left-packet.start_frame:right-packet.start_frame]
                filled[i]+=right-left
    if reader.state!="verified" or reader.verified_sha256 is None:
        raise AudioIntegrityError("Alignment source has not been completely verified")
    if any(filled[i]!=stop-start for i,(start,stop) in enumerate(ranges)):
        raise AudioIntegrityError("Alignment window was not fully decoded")
    return tuple(slots)


def correlate_window(base:np.ndarray,candidate:np.ndarray,*,
                     max_lag_frames:int=256,minimum_reference_rms:float=1.e-5,
                     start_frame:int=0)->AlignmentWindow:
    """Signed-lag normalized correlation on centered channel-first PCM.

    A positive lag means the candidate's content appears later. Negative
    signed correlation indicates candidate polarity inversion. The gain
    coefficient is a *signed* least-squares centered-amplitude ratio.
    """
    if (not isinstance(base,np.ndarray) or not isinstance(candidate,np.ndarray)
        or base.ndim!=2 or candidate.ndim!=2 or base.dtype.kind!="f"
        or candidate.dtype.kind!="f" or base.shape[0] not in (1,2)
        or candidate.shape[0]!=base.shape[0] or base.shape[1]<1):
        raise AudioContractError("Invalid channel-first alignment windows")
    if (type(max_lag_frames) is not int or not 0<=max_lag_frames<=MAX_LAG_FRAMES
        or candidate.shape[1]!=base.shape[1]+2*max_lag_frames):
        raise AudioContractError("Candidate window requires symmetric lag halo")
    if type(start_frame) is not int or start_frame<0:
        raise AudioContractError("Invalid window origin")
    if (type(minimum_reference_rms) not in (int,float) or
        not math.isfinite(minimum_reference_rms) or not 0<=minimum_reference_rms<=1.):
        raise AudioContractError("Invalid alignment activity threshold")
    if not (np.isfinite(base).all() and np.isfinite(candidate).all()):
        raise AudioContractError("Nonfinite alignment PCM")
    length=base.shape[1]
    n=2*max_lag_frames+1
    ref=base.astype(np.float64)
    signal=candidate.astype(np.float64)
    ref_centered=ref-ref.mean(axis=1,keepdims=True)
    power_x=float(np.sum(ref_centered*ref_centered))
    rms=float(np.sqrt(np.mean(ref_centered*ref_centered)))
    if rms<minimum_reference_rms or power_x<=1.e-24:
        return AlignmentWindow(start_frame,start_frame+length,None,None,None,None,None,rms,False)
    numerator=np.zeros(n,dtype=np.float64)
    power_y=np.zeros(n,dtype=np.float64)
    for x,y in zip(ref_centered,signal):
        numerator+=np.correlate(y,x,mode="valid")
        prefix=np.empty(len(y)+1,dtype=np.float64)
        prefix[0]=0
        np.cumsum(y,dtype=np.float64,out=prefix[1:])
        sums=prefix[length:]-prefix[:-length]
        np.cumsum(y*y,dtype=np.float64,out=prefix[1:])
        squares=prefix[length:]-prefix[:-length]
        power_y+=np.maximum(0.,squares-sums*sums/length)
    denom=np.sqrt(power_x*power_y)
    usable=denom>1.e-18
    if not np.any(usable):
        return AlignmentWindow(start_frame,start_frame+length,None,None,None,None,None,rms,False)
    correlations=np.divide(numerator,denom,out=np.zeros_like(numerator),where=usable)
    correlations=np.clip(correlations,-1.,1.)
    best=max(np.flatnonzero(usable),key=lambda i:(abs(correlations[i]),-abs(i-max_lag_frames),-(i-max_lag_frames)))
    lag=int(best-max_lag_frames)
    ratio=float(numerator[best]/power_x)
    # Residual is computed after centered optimal gain, not by raw PCM difference.
    err_sq=max(0.,float(power_y[best])-2*ratio*float(numerator[best])+ratio*ratio*power_x)
    return AlignmentWindow(start_frame,start_frame+length,lag,
        float(correlations[best]),float(abs(correlations[best])),ratio,
        math.sqrt(err_sq/(length*base.shape[0])),rms,True)


def evaluate_alignment(settings:AlignmentSettings,
                       windows:tuple[AlignmentWindow,...])->tuple[AlignmentFinding,...]:
    if type(settings) is not AlignmentSettings or type(windows) is not tuple or any(
        type(w) is not AlignmentWindow for w in windows):
        raise AudioContractError("Expected bounded alignment measurement table")
    findings=[]
    valid=[w for w in windows if w.usable]
    if not valid and (settings.minimum_abs_correlation is not None or
                      settings.maximum_abs_lag_frames is not None or
                      settings.maximum_window_lag_spread is not None or
                      not settings.allow_polarity_inversion):
        findings.append(AlignmentFinding("no-usable-reference",None,1,"windows"))
    for item in windows:
        if not item.usable:continue
        if settings.maximum_abs_lag_frames is not None and abs(item.signed_lag_frames)>settings.maximum_abs_lag_frames:
            findings.append(AlignmentFinding("lag-exceeds-limit",abs(item.signed_lag_frames),
                                             settings.maximum_abs_lag_frames,"frames"))
        if settings.minimum_abs_correlation is not None and item.absolute_correlation<settings.minimum_abs_correlation:
            findings.append(AlignmentFinding("correlation-below-limit",item.absolute_correlation,
                                             settings.minimum_abs_correlation,"fraction"))
        if not settings.allow_polarity_inversion and item.signed_correlation<0:
            findings.append(AlignmentFinding("polarity-inversion",item.signed_correlation,0,"signed-correlation"))
    if settings.maximum_window_lag_spread is not None and len(valid)>1:
        lags=[v.signed_lag_frames for v in valid]
        spread=max(lags)-min(lags)
        if spread>settings.maximum_window_lag_spread:
            findings.append(AlignmentFinding("variable-release-lag",spread,
                                             settings.maximum_window_lag_spread,"frames"))
    return tuple(findings)


def inspect_verified_release_alignment(
    baseline_path:str|Path,candidate_path:str|Path,*,
    baseline_sha256:str,candidate_sha256:str,
    settings:AlignmentSettings=AlignmentSettings(),
)->VerifiedReleaseAlignment:
    """Verify two files before returning a bounded three-region alignment report."""
    if type(settings) is not AlignmentSettings:
        raise AudioContractError("Expected alignment settings")
    # Opens are sequential, so only one file descriptor exists at a time.
    with WavPacketReader(baseline_path,packet_frames=settings.packet_frames,
                         expected_sha256=baseline_sha256) as first:
        rate,ch,frames=first.info.sample_rate,first.info.channels,first.info.frames
        if frames>rate*MAX_DURATION_SECONDS:
            raise AudioLimitError("Alignment currently limited to 120-second WAVs")
        settings.preflight(frames,ch)
        origins=frame_windows(frames,settings)
        windows=tuple((start,start+settings.window_frames) for start in origins)
        old=_capture(first,windows)
        old_digest=first.verified_sha256
    with WavPacketReader(candidate_path,packet_frames=settings.packet_frames,
                         expected_sha256=candidate_sha256) as second:
        if (second.info.sample_rate!=rate or second.info.channels!=ch or
            second.info.frames!=frames):
            raise AudioContractError("Alignment requires identical PCM clock, topology, and frames")
        ranges=tuple((s-settings.max_lag_frames,
                      s+settings.window_frames+settings.max_lag_frames) for s in origins)
        new=_capture(second,ranges)
        new_digest=second.verified_sha256
    reports=tuple(correlate_window(a,b,max_lag_frames=settings.max_lag_frames,
        minimum_reference_rms=settings.minimum_reference_rms,start_frame=start)
        for a,b,start in zip(old,new,origins))
    return VerifiedReleaseAlignment(old_digest,new_digest,rate,ch,frames,settings,
                                    reports,evaluate_alignment(settings,reports))
