"""Bounded, causal linked RMS compression for normalized mono/stereo blocks.

The detector smooths *power*, independently of the output gain. This is a
feed-forward compressor, not a lookahead, oversampled, or true-peak limiter.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import exp, log10, sqrt

MIN_RATE = 8000
MAX_RATE = 192000
MAX_SECONDS = 120
MAX_BLOCK = 16_384


class DynamicsError(ValueError):
    """Invalid normalized input or dynamic processing contract."""


def _integer(value, label, low, high):
    if type(value) is not int or not low <= value <= high:
        raise DynamicsError(f"{label} must be an integer in [{low}, {high}]")
    return value


def _number(value, label, low, high):
    if type(value) not in (int, float) or not low <= value <= high:
        raise DynamicsError(f"{label} must be finite and in [{low}, {high}]")
    return float(value)


@dataclass(frozen=True, slots=True)
class _SoftKneeLaw:
    """Operations shared with the existing vectorized offline compressor."""

    threshold_dbfs: float
    ratio: float
    knee_db: float

    @property
    def slope(self):
        return 1 / self.ratio - 1

    def hard_db(self, above):
        return self.slope * above

    def knee_reduction_db(self, above):
        return self.slope * ((above + self.knee_db / 2) ** 2) / (2 * self.knee_db)

    def at_level(self, level_dbfs):
        """Scalar law; the two polynomial operations also accept arrays."""
        above = level_dbfs - self.threshold_dbfs
        if not self.knee_db:
            return self.hard_db(max(above,0.))
        half = self.knee_db / 2
        if above <= -half:
            return 0.
        if above >= half:
            return self.hard_db(above)
        return self.knee_reduction_db(above)


@dataclass(frozen=True, slots=True)
class LinkedRmsSettings:
    """dBFS threshold, compression ratio, and exponential detector times."""

    threshold_dbfs: float = -18.
    ratio: float = 4.
    attack_seconds: float = .010
    release_seconds: float = .100
    knee_db: float = 6.
    _law: _SoftKneeLaw = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        bounds = (
            ("threshold_dbfs", -96.,0.),
            ("ratio", 1.,40.),
            ("attack_seconds", 0.,2.),
            ("release_seconds", 0.,10.),
            ("knee_db", 0.,24.),
        )
        for name, low, high in bounds:
            _number(getattr(self,name),name,low,high)
        object.__setattr__(self, "_law", _SoftKneeLaw(self.threshold_dbfs,self.ratio,self.knee_db))


@dataclass(frozen=True, slots=True)
class CompressionBlock:
    """Immutable output and applied per-frame linked gain trace."""

    start_frame: int
    samples: tuple[tuple[float, ...], ...]
    gains: tuple[float, ...]
    detector_rms: float
    bypassed: bool

    @property
    def end_frame(self):
        return self.start_frame+len(self.samples)

    @property
    def peak_gain_reduction_db(self):
        minimum = min(self.gains,default=1.)
        return -20.*log10(minimum) if minimum < 1. else 0.


def _time_coefficient(seconds, sample_rate):
    return exp(-1./(seconds*sample_rate)) if seconds else 0.


class LinkedRmsCompressor:
    """One contiguous session; no makeup gain or signal clipping.

    Inputs use a frame-major tuple (tuple of mono/stereo frame tuples).
    Both channels receive the exact same gain. Bypass returns the input
    values while advancing the detector, so reactivation sees current
    program energy rather than a stale state. The toggle itself has no
    crossfade. Reset clears the power memory and may set a new clock.
    """

    __slots__ = ("_settings","_sample_rate","_channels","_attack","_release",
                 "_power","_position")

    def __init__(self, sample_rate: int, channels: int,
                 settings: LinkedRmsSettings = LinkedRmsSettings()):
        _integer(sample_rate,"sample rate",MIN_RATE,MAX_RATE)
        _integer(channels,"channel count",1,2)
        if type(settings) is not LinkedRmsSettings:
            raise DynamicsError("expected LinkedRmsSettings")
        self._settings = settings
        self._sample_rate = sample_rate
        self._channels = channels
        self._attack = _time_coefficient(settings.attack_seconds,sample_rate)
        self._release = _time_coefficient(settings.release_seconds,sample_rate)
        self.reset()

    @property
    def channels(self):
        return self._channels

    @property
    def sample_rate(self):
        return self._sample_rate

    @property
    def position(self):
        return self._position

    @property
    def detector_rms(self):
        return sqrt(self._power)

    def reset(self, *, start_frame: int = 0):
        self._position = _integer(start_frame,"start frame",0,MAX_SECONDS*self.sample_rate)
        self._power = 0.

    def _validate_block(self, block, start_frame, bypass):
        if type(bypass) is not bool:
            raise DynamicsError("bypass must be a boolean")
        if start_frame is not None:
            _integer(start_frame,"start frame",0,MAX_SECONDS*self.sample_rate)
            if start_frame != self._position:
                raise DynamicsError("compressor blocks must be contiguous")
        if type(block) is not tuple or len(block) > MAX_BLOCK:
            raise DynamicsError("expected a bounded frame-major tuple")
        if self._position+len(block) > MAX_SECONDS*self.sample_rate:
            raise DynamicsError("compressor block exceeds score duration")
        for frame in block:
            if type(frame) is not tuple or len(frame) != self.channels:
                raise DynamicsError("compressor frame must match mono or stereo geometry")
            for sample in frame:
                _number(sample,"normalized sample",-1.,1.)

    def process(self, block: tuple[tuple[float, ...], ...], *,
                start_frame: int | None = None, bypass: bool = False) -> CompressionBlock:
        """Validate the whole block before advancing detector or sample clock."""
        self._validate_block(block,start_frame,bypass)
        start = self._position
        power = self._power
        settings = self._settings
        output = []
        gains = []
        for frame in block:
            normalized = tuple(float(x) for x in frame)
            # Average linked channel power; avoid a stereo loudness boost
            # when a mono signal is duplicated. Keep multiplication order
            # independent of how the caller splits contiguous frames.
            current = sum(x*x for x in normalized)/self.channels
            coefficient = self._attack if current > power else self._release
            updated = coefficient*power + (1.-coefficient)*current
            power = max(0.,min(1.,updated))
            gain = 1.
            if not bypass and settings.ratio != 1. and power > 0.:
                level = 10.*log10(power)
                change = settings._law.at_level(level)
                gain = 10.**(change/20.) if change < 0. else 1.
            gains.append(gain)
            output.append(normalized if gain == 1. else tuple(x*gain for x in normalized))
        receipt = CompressionBlock(start,tuple(output),tuple(gains),sqrt(power),bypass)
        self._power = power
        self._position = receipt.end_frame
        return receipt
