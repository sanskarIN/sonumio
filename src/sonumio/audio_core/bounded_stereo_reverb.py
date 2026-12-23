"""Bounded Schroeder-style stereo insert for channel-first offline blocks.

The dry path is instantaneous. Each channel has its own comb and diffuser
histories, with deterministically offset delays on the right. The wet path
has no channel cross-feed, block-dependent gain, or implicit tail flush.
"""
from __future__ import annotations

from array import array
from collections.abc import Iterator
from dataclasses import dataclass
import math

import numpy as np


MAX_BLOCK_FRAMES = 16_384
MAX_STATE_BYTES = 4 * 1024 * 1024
MAX_TAIL_SECONDS = 30
_MIN_WET_HEADROOM = 1.0 - 2.0**-42
_DEFAULT_COMBS = (0.0297, 0.0371, 0.0411, 0.0437)
_DEFAULT_DIFFUSERS = (0.0051, 0.0017)


def _int(name: str, value: int, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer between {low} and {high}")
    return value


def _real(name: str, value: float, low: float, high: float) -> float:
    if type(value) not in (int, float) or not low <= value <= high:
        raise ValueError(f"{name} must be finite and between {low} and {high}")
    return float(value)


def _delays(name: str, value: tuple[float, ...], low: int, high: int,
            minimum: float, maximum: float) -> None:
    if type(value) is not tuple or not low <= len(value) <= high:
        raise ValueError(f"{name} must be a tuple of {low} to {high} delays")
    for i, seconds in enumerate(value):
        _real(f"{name}[{i}]", seconds, minimum, maximum)


def _frames(seconds: float, rate: int) -> int:
    return max(1, math.floor(seconds * rate + 0.5))


@dataclass(frozen=True, slots=True)
class StereoReverbConfig:
    """Immutable parameters in seconds and normalized linear amplitude.

    rt60_seconds sets the nominal *low-frequency* comb decay. Damping
    reduces high-frequency recirculation; it is not an EQ target in Hz.
    The right channel spreads comb delays by stereo_spread_seconds and
    diffuser delays by half that amount. Zero spread makes channels
    identical for identical input; no input is mixed between channels.
    """

    sample_rate: int = 48_000
    wet: float = 0.25
    rt60_seconds: float = 1.2
    damping: float = 0.35
    diffusion: float = 0.5
    stereo_spread_seconds: float = 0.0013
    comb_delays_seconds: tuple[float, ...] = _DEFAULT_COMBS
    diffuser_delays_seconds: tuple[float, ...] = _DEFAULT_DIFFUSERS

    def __post_init__(self) -> None:
        _int("sample_rate", self.sample_rate, 8_000, 96_000)
        _real("wet", self.wet, 0, 1)
        _real("rt60_seconds", self.rt60_seconds, 0.05, 10)
        _real("damping", self.damping, 0, 0.95)
        _real("diffusion", self.diffusion, 0, 0.75)
        _real("stereo_spread_seconds", self.stereo_spread_seconds, 0, 0.02)
        _delays("comb_delays_seconds", self.comb_delays_seconds, 1, 8, 0.001, 0.20)
        _delays("diffuser_delays_seconds", self.diffuser_delays_seconds, 0, 4, 0.000125, 0.05)

    def _layout(self, channel: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
        spread = channel * self.stereo_spread_seconds
        return (
            tuple(_frames(delay + spread, self.sample_rate) for delay in self.comb_delays_seconds),
            tuple(_frames(delay + 0.5 * spread, self.sample_rate) for delay in self.diffuser_delays_seconds),
        )


class _Ring:
    __slots__ = ("data", "index")

    def __init__(self, length: int) -> None:
        self.data = array("d", [0.0]) * length
        self.index = 0

    def read(self) -> float:
        return self.data[self.index]

    def exchange(self, value: float) -> None:
        self.data[self.index] = value
        self.index += 1
        if self.index == len(self.data):
            self.index = 0

    def reset(self) -> None:
        self.data[:] = array("d", [0.0]) * len(self.data)
        self.index = 0

    def peak(self) -> float:
        return max(map(abs, self.data))


class _DampedComb:
    __slots__ = ("delay", "feedback", "damping", "filtered", "weight")

    def __init__(self, length: int, cfg: StereoReverbConfig) -> None:
        self.delay = _Ring(length)
        self.feedback = 10.0 ** (-3.0 * length / (cfg.sample_rate * cfg.rt60_seconds))
        self.damping = cfg.damping
        self.filtered = 0.0
        # A unit-bounded input guarantees delayed amplitude <= 1/(1-g).
        self.weight = (1.0 - self.feedback) / len(cfg.comb_delays_seconds)

    def tick(self, sample: float) -> float:
        delayed = self.delay.read()
        self.filtered = self.damping * self.filtered + (1.0 - self.damping) * delayed
        self.delay.exchange(sample + self.feedback * self.filtered)
        return self.weight * delayed

    def silence_bound(self) -> float:
        # The low-pass update is convex and feedback is strictly below 1.
        return self.weight * max(self.delay.peak(), abs(self.filtered))

    def reset(self) -> None:
        self.delay.reset()
        self.filtered = 0.0


class _AllPass:
    __slots__ = ("delay", "feedback", "feed")

    def __init__(self, length: int, feedback: float) -> None:
        self.delay = _Ring(length)
        self.feedback = feedback
        self.feed = 1.0 - feedback * feedback

    def tick(self, sample: float) -> float:
        delayed = self.delay.read()
        self.delay.exchange(self.feed * sample + self.feedback * delayed)
        return delayed - self.feedback * sample

    def future_bound(self, input_bound: float) -> float:
        # Ring recurrence v = (1-a^2)*x + a*v_delayed. This invariant
        # holds for all future samples given a bound on future x.
        stored = max(self.delay.peak(), (1.0 + self.feedback) * input_bound)
        return stored + self.feedback * input_bound


class _Channel:
    __slots__ = ("combs", "diffusers", "scale")

    def __init__(self, cfg: StereoReverbConfig, channel: int) -> None:
        comb, diffusion = cfg._layout(channel)
        self.combs = tuple(_DampedComb(length, cfg) for length in comb)
        self.diffusers = tuple(_AllPass(length, cfg.diffusion) for length in diffusion)
        # All-pass impulse absolute sum is 1+2a for nonnegative a.
        self.scale = _MIN_WET_HEADROOM / (1.0 + 2.0 * cfg.diffusion) ** len(diffusion)

    def tick(self, sample: float) -> float:
        pooled = 0.0
        for comb in self.combs:
            pooled += comb.tick(sample)
        for diffuser in self.diffusers:
            pooled = diffuser.tick(pooled)
        return pooled * self.scale

    def silence_bound(self) -> float:
        bound = sum(comb.silence_bound() for comb in self.combs)
        for diffuser in self.diffusers:
            bound = diffuser.future_bound(bound)
        return bound * self.scale

    def reset(self) -> None:
        for comb in self.combs:
            comb.reset()
        for diffuser in self.diffusers:
            diffuser.delay.reset()


class StereoReverb:
    """Stateful standalone insert; allocate once per stream and not thread-safe.

    process() accepts a float32/float64 NumPy array shaped (2, frames) with
    finite full-scale normalized samples; it never mutates the caller's
    input and emits owned float64 output of the same shape. No signaled
    empties or invalid inputs change state. wet=0 is exact bypass and does
    not allocate histories. reset() discards all tails.
    """

    __slots__ = ("_config", "_channels", "_state_bytes")

    def __init__(self, config: StereoReverbConfig = StereoReverbConfig()) -> None:
        if type(config) is not StereoReverbConfig:
            raise TypeError("expected StereoReverbConfig")
        self._config = config
        self._state_bytes = 0
        self._channels = ()
        if config.wet:
            lengths = (*config._layout(0), *config._layout(1))
            size = array("d").itemsize * sum(sum(group) for group in lengths)
            if size > MAX_STATE_BYTES:
                raise ValueError("stereo reverb delay state exceeds its byte budget")
            self._channels = (_Channel(config, 0), _Channel(config, 1))
            self._state_bytes = size

    @property
    def config(self) -> StereoReverbConfig:
        return self._config

    @property
    def state_bytes(self) -> int:
        """Delay sample storage only, not output allocation or process RSS."""
        return self._state_bytes

    def reset(self) -> None:
        for channel in self._channels:
            channel.reset()

    def _process(self, block: np.ndarray) -> np.ndarray:
        count = block.shape[1]
        if not count or not self._channels:
            return block.astype(np.float64, copy=True)
        result = np.empty((2, count), dtype=np.float64)
        wet = self.config.wet
        dry = 1.0 - wet
        for channel, state in enumerate(self._channels):
            source = block[channel]
            destination = result[channel]
            for frame in range(count):
                sample = float(source[frame])
                destination[frame] = dry * sample + wet * state.tick(sample)
        if not np.isfinite(result).all() or np.max(np.abs(result)) > 1.0:
            raise ArithmeticError("stereo reverb produced invalid output; reset before reuse")
        return result

    def process(self, block: np.ndarray) -> np.ndarray:
        """Process at most MAX_BLOCK_FRAMES; do not append a tail implicitly."""
        if not isinstance(block, np.ndarray) or block.ndim != 2 or block.shape[0] != 2:
            raise ValueError("stereo block must be a NumPy array shaped (2, frames)")
        if block.dtype not in (np.dtype("float32"), np.dtype("float64")):
            raise ValueError("stereo block must contain float32 or float64 samples")
        if block.shape[1] > MAX_BLOCK_FRAMES:
            raise ValueError("stereo reverb block exceeds frame budget")
        if block.size and (not np.isfinite(block).all() or np.max(np.abs(block)) > 1.0):
            raise ValueError("stereo input must be finite and within full scale")
        return self._process(block)

    def remaining_tail_peak_bound(self) -> float:
        """Conservative absolute amplitude bound for all future zero-input samples.

        It is based on live ring/low-pass state; a value <= a caller's
        threshold bounds every omitted sample, not just the next block.
        It is not an RMS, response calibration, or audibility estimate.
        """
        if not self._channels:
            return 0.0
        # Roundoff conservatism for composing finite convex and gain bounds.
        peak = self.config.wet * max(channel.silence_bound() for channel in self._channels)
        if peak:
            return math.nextafter(peak * (1.0 + 2.0**-40), math.inf)
        return 0.0

    def drain(self, max_frames: int, *, block_frames: int = 1024,
              threshold: float = 0.0001) -> Iterator[np.ndarray]:
        """Feed bounded silence until the future bound is quiet or budget ends.

        Check remaining_tail_peak_bound() when iteration ends to distinguish
        a completed decay from truncation. Pausing/resuming iteration or
        supplying more silence advances the same state, never resets it.
        Do not interleave unrelated input while iterating the generator.
        """
        budget = _int("max_frames", max_frames, 0, self.config.sample_rate * MAX_TAIL_SECONDS)
        size = _int("block_frames", block_frames, 1, MAX_BLOCK_FRAMES)
        floor = _real("threshold", threshold, 1e-9, 1.0)
        silence = np.zeros((2, min(size, budget)), dtype=np.float64)
        while budget and self.remaining_tail_peak_bound() > floor:
            count = min(size, budget)
            yield self._process(silence[:, :count])
            budget -= count
