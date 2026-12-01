"""Bounded Welch-style spectrum diagnostics for rendered mixer streams.

A fixed analysis grid begins at the requested region's first frame, not
at packet boundaries. One-sided bin powers use Parseval normalization
with the declared analysis window. The optional final zero-padded window
is included only when full windows have not covered the end of the region.
These are numerical spectral measurements, not perceptual quality scores.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import numpy as np

from .contracts import AudioBuffer, AudioLayout, check_rate
from .errors import AudioContractError, AudioIntegrityError, AudioLimitError
from .sample_mix_io import MixRecipe
from .sample_mix_render import PreparedMix
from .sample_mix_stream import _bound
from .sample_sequence import SequenceError, _integer, _number
from .sample_sequence_bundle import VerifiedSampleBundle
from .sample_sequence_preview import FrameRegion

MAX_FFT_FRAMES = 8192
MAX_ANALYSIS_WINDOWS = 16384
MAX_SPECTRAL_WORK = 150_000_000
MAX_BANDS = 64


@dataclass(frozen=True, slots=True)
class SpectrumPlan:
    region: FrameRegion
    fft_frames: int = 1024
    hop_frames: int = 512
    window: str = "hann"
    pad_tail: bool = True
    band_edges_hz: tuple[float, ...] = ()

    def __post_init__(self):
        if type(self.region) is not FrameRegion:
            raise SequenceError("expected spectral analysis region")
        _integer(self.fft_frames, "FFT frame count", 32, MAX_FFT_FRAMES)
        if self.fft_frames & (self.fft_frames - 1):
            raise SequenceError("FFT frame count must be a power of two")
        _integer(self.hop_frames, "FFT hop", 1, self.fft_frames)
        if self.window not in ("hann", "rectangular") or type(self.pad_tail) is not bool:
            raise SequenceError("invalid spectral analysis window options")
        if type(self.band_edges_hz) is not tuple or len(self.band_edges_hz) > MAX_BANDS + 1 or len(self.band_edges_hz) == 1:
            raise SequenceError("expected zero or at least two spectral band boundaries")
        for edge in self.band_edges_hz:
            _number(edge, "spectral band edge", 0, 96000)
        if any(a >= b for a,b in zip(self.band_edges_hz,self.band_edges_hz[1:])):
            raise SequenceError("spectral band edges must increase strictly")
        if self.window_count == 0:
            raise SequenceError("spectral region has no complete window; enable tail padding")
        if self.window_count > MAX_ANALYSIS_WINDOWS:
            raise AudioLimitError("spectral window count exceeds budget")

    @property
    def full_windows(self) -> int:
        return max(0, 1 + (self.region.frames - self.fft_frames) // self.hop_frames)

    @property
    def full_coverage(self) -> int:
        count = self.full_windows
        return (count - 1) * self.hop_frames + self.fft_frames if count else 0

    @property
    def window_count(self) -> int:
        return self.full_windows + int(self.pad_tail and self.full_coverage < self.region.frames)

    @property
    def padded_frames(self) -> int:
        if self.window_count == self.full_windows:
            return 0
        valid = self.region.frames - self.full_windows * self.hop_frames
        return self.fft_frames - valid

    @property
    def covered_frames(self) -> int:
        return self.region.frames if self.pad_tail else self.full_coverage

    def check_budget(self, sample_rate: int, channels: int, streams: int = 1) -> None:
        check_rate(sample_rate)
        _integer(channels, "spectral channels", 1, 2)
        _integer(streams, "spectral streams", 1, 17)
        if self.region.stop > sample_rate * 120:
            raise AudioLimitError("spectral region exceeds offline duration")
        if self.band_edges_hz and self.band_edges_hz[-1] > sample_rate / 2:
            raise SequenceError("spectral bands exceed Nyquist")
        work = self.window_count * self.fft_frames * self.fft_frames.bit_length() * channels * streams
        if work > MAX_SPECTRAL_WORK:
            raise AudioLimitError("spectral analysis exceeds FFT work budget")


@dataclass(frozen=True, slots=True)
class SpectralBand:
    low_hz: float
    high_hz: float
    bin_count: int
    power: float
    fraction: float | None


@dataclass(frozen=True, slots=True)
class ChannelSpectrum:
    channel: int
    total_power: float
    rms_equivalent: float
    peak_bin_hz: float | None
    centroid_hz: float | None
    rolloff_85_hz: float | None
    flatness: float | None
    bands: tuple[SpectralBand, ...]
    bin_powers: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class StereoSpectrum:
    cross_real: tuple[float, ...]
    cross_imag: tuple[float, ...]
    coherence: tuple[float | None, ...]
    mid_power: float
    side_power: float


@dataclass(frozen=True, slots=True)
class SpectrumReport:
    sample_rate: int
    plan: SpectrumPlan
    window_count: int
    covered_frames: int
    padded_frames: int
    bin_width_hz: float
    channels: tuple[ChannelSpectrum, ...]
    stereo: StereoSpectrum | None

    def as_dict(self, *, include_bins=True):
        if type(include_bins) is not bool:
            raise SequenceError("include_bins must be boolean")
        result = asdict(self)
        if not include_bins:
            for channel in result["channels"]:
                del channel["bin_powers"]
            if result["stereo"] is not None:
                for key in ("cross_real", "cross_imag", "coherence"):
                    del result["stereo"][key]
        return {**result, "protocol": "sonumio-mix-spectrum-v1", "power_normalization": "one-sided-window-energy",
                "window_averaging": "uniform", "source_mutated": False, "loudness_lufs_measured": False}


def _summary(channel: int, power: np.ndarray, rate: int, plan: SpectrumPlan) -> ChannelSpectrum:
    freqs = np.fft.rfftfreq(plan.fft_frames, d=1/rate)
    total = float(np.sum(power, dtype=np.float64))
    peak = centroid = rolloff = flatness = None
    if total > 0:
        peak = float(freqs[int(np.argmax(power))])
        centroid = float(np.dot(freqs,power) / total)
        index = min(len(freqs)-1,int(np.searchsorted(np.cumsum(power),total*.85,side="left")))
        rolloff = float(freqs[index])
        # The geometric mean is zero when any bin has zero energy. Do not
        # add a hidden epsilon or report a silence flatness score.
        flatness = float(np.exp(np.mean(np.log(power))) / np.mean(power)) if np.all(power > 0) else 0.
        flatness = max(0.,min(1.,flatness))
    bands = []
    edges = plan.band_edges_hz
    for low,high in zip(edges,edges[1:]):
        mask = (freqs >= low) & ((freqs <= high) if high == rate/2 else (freqs < high))
        band_power = float(np.sum(power[mask],dtype=np.float64))
        bands.append(SpectralBand(low,high,int(np.count_nonzero(mask)),band_power,band_power/total if total else None))
    return ChannelSpectrum(channel,total,math.sqrt(total),peak,centroid,rolloff,flatness,tuple(bands),tuple(map(float,power)))


class SpectrumAccumulator:
    """Sequential packet consumer; stores only one analysis window and sums."""
    def __init__(self, sample_rate: int, channels: int, plan: SpectrumPlan):
        if type(plan) is not SpectrumPlan:
            raise SequenceError("expected SpectrumPlan")
        plan.check_budget(sample_rate,channels)
        self.sample_rate,self.channels,self.plan=sample_rate,channels,plan
        self.position=plan.region.start
        self._buffer=np.zeros((channels,plan.fft_frames),dtype=np.float64)
        self._filled=0
        self._windows=0
        self._window=(np.ones(plan.fft_frames) if plan.window=="rectangular" else
                      .5-.5*np.cos(2*np.pi*np.arange(plan.fft_frames)/plan.fft_frames))
        # Parseval: sum of one-sided |FFT|^2 divided by N * sum(window^2).
        # Interior bins represent both positive and negative frequencies.
        self._factor=np.full(plan.fft_frames//2+1,2./(plan.fft_frames*float(np.dot(self._window,self._window))))
        self._factor[[0,-1]]*=.5
        self._power=np.zeros((channels,plan.fft_frames//2+1),dtype=np.float64)
        self._cross=np.zeros(plan.fft_frames//2+1,dtype=np.complex128) if channels==2 else None
        self._result=None

    def _emit(self):
        fft=np.fft.rfft(self._buffer*self._window[None,:],axis=1)
        self._power += (fft.real**2+fft.imag**2)*self._factor[None,:]
        if self._cross is not None:
            self._cross += fft[0]*np.conj(fft[1])*self._factor
        self._windows += 1

    def push(self,start_frame: int,audio: AudioBuffer):
        if self._result is not None or self.position==self.plan.region.stop:
            raise AudioContractError("spectral stream already complete")
        if (type(start_frame) is not int or start_frame!=self.position or not isinstance(audio,AudioBuffer)
                or audio.sample_rate!=self.sample_rate or audio.spec.layout!=AudioLayout.for_channels(self.channels)):
            raise AudioContractError("spectral packet is not contiguous or has incorrect geometry")
        if self.position+audio.frames>self.plan.region.stop:
            raise AudioContractError("spectral packet exceeds declared region")
        offset=0
        while offset<audio.frames:
            count=min(self.plan.fft_frames-self._filled,audio.frames-offset)
            self._buffer[:,self._filled:self._filled+count]=audio.samples[:,offset:offset+count]
            self._filled+=count; offset+=count; self.position+=count
            if self._filled==self.plan.fft_frames:
                self._emit()
                remaining=self.plan.fft_frames-self.plan.hop_frames
                if remaining:
                    self._buffer[:,:remaining]=self._buffer[:,self.plan.hop_frames:].copy()
                self._filled=remaining

    def finish(self) -> SpectrumReport:
        if self._result is not None:
            return self._result
        if self.position!=self.plan.region.stop or self._windows!=self.plan.full_windows:
            raise AudioIntegrityError("incomplete spectral stream")
        if self.plan.padded_frames:
            if self._filled!=self.plan.fft_frames-self.plan.padded_frames:
                raise AudioIntegrityError("invalid spectral tail geometry")
            self._buffer[:,self._filled:]=0
            self._emit()
        if self._windows!=self.plan.window_count:
            raise AudioIntegrityError("spectral window count differs from plan")
        power=self._power/self._windows
        channels=tuple(_summary(i,power[i],self.sample_rate,self.plan) for i in range(self.channels))
        stereo=None
        if self._cross is not None:
            cross=self._cross/self._windows
            product=power[0]*power[1]
            coherence=tuple(float(min(1.,max(0.,(abs(c)**2)/p))) if p>0 else None for c,p in zip(cross,product))
            mid=float(np.sum((power[0]+power[1]+2*cross.real)*.25))
            side=float(np.sum((power[0]+power[1]-2*cross.real)*.25))
            stereo=StereoSpectrum(tuple(map(float,cross.real)),tuple(map(float,cross.imag)),coherence,max(0.,mid),max(0.,side))
        self._result=SpectrumReport(self.sample_rate,self.plan,self._windows,self.plan.covered_frames,self.plan.padded_frames,
                                    self.sample_rate/self.plan.fft_frames,channels,stereo)
        return self._result


@dataclass(frozen=True,slots=True)
class MixSpectra:
    bundle_sha256: str
    recipe_sha256: str
    master: SpectrumReport
    nodes: tuple[tuple[str,SpectrumReport],...]

    def as_dict(self,*,include_bins=True):
        return {"protocol":"sonumio-mix-spectra-v1","bundle_sha256":self.bundle_sha256,"recipe_sha256":self.recipe_sha256,
                "master":self.master.as_dict(include_bins=include_bins),
                "nodes":{name:report.as_dict(include_bins=include_bins) for name,report in self.nodes},"stage":"post-fader"}


def inspect_mix_spectra(bundle: VerifiedSampleBundle,recipe: MixRecipe,plan: SpectrumPlan) -> MixSpectra:
    _bound(bundle,recipe)
    if type(plan) is not SpectrumPlan or plan.region!=recipe.options.region:
        raise SequenceError("spectral analysis must match the recipe region")
    p=bundle.project
    plan.check_budget(p.sample_rate,p.channels,1+len(recipe.options.retain_nodes))
    prepared=PreparedMix(p,bundle.sources,recipe.graph,recipe.options)
    master=SpectrumAccumulator(p.sample_rate,p.channels,plan)
    meters={name:SpectrumAccumulator(p.sample_rate,p.channels,plan) for name in recipe.options.retain_nodes}
    for block in prepared.blocks():
        master.push(block.region.start,block.audio)
        for name,audio in block.nodes:
            meters[name].push(block.region.start,audio)
    return MixSpectra(bundle.archive_sha256,recipe.sha256,master.finish(),tuple((name,meter.finish()) for name,meter in meters.items()))
