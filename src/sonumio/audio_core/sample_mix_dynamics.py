"""Additional linked-channel dynamics and stereo processing.

A noise gate uses a linked peak detector, hysteresis, hold and gain ramps;
its floor is a linear attenuation, not a noise-removal estimate. Soft
saturation is an explicitly requested nonlinear effect, never an implicit
master limiter or oversampled anti-aliasing processor.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .sample_sequence import SequenceError, _number


@dataclass(frozen=True, slots=True)
class NoiseGate:
    open_threshold: float = .05
    close_threshold: float = .025
    attack_ms: float = 2.
    release_ms: float = 50.
    hold_ms: float = 20.
    floor: float = 0.

    def __post_init__(self) -> None:
        _number(self.open_threshold, "gate open threshold", 1e-6, 1.)
        _number(self.close_threshold, "gate close threshold", 1e-6, self.open_threshold)
        _number(self.attack_ms, "gate attack", 0, 5000)
        _number(self.release_ms, "gate release", 0, 10000)
        _number(self.hold_ms, "gate hold", 0, 10000)
        _number(self.floor, "gate floor", 0., 1.)


@dataclass(frozen=True, slots=True)
class SoftSaturation:
    drive: float = 1.
    mix: float = 1.

    def __post_init__(self) -> None:
        _number(self.drive, "saturation drive", 1., 16.)
        _number(self.mix, "saturation mix", 0., 1.)


@dataclass(frozen=True, slots=True)
class StereoWidth:
    """Scale the side channel independently from the mid channel.

    Width zero yields dual mono, one is exact identity and two doubles
    the side. Overrange samples remain visible for downstream checking.
    """
    width: float = 1.

    def __post_init__(self) -> None:
        _number(self.width, "stereo width", 0., 2.)


class GateState:
    __slots__ = ("config", "hold_frames", "attack", "release", "gain", "is_open", "remaining")

    def __init__(self, config: NoiseGate, rate: int) -> None:
        self.config = config
        # Round upward so a nonzero authored hold is never shortened.
        self.hold_frames = math.ceil(config.hold_ms * rate / 1000)
        self.attack = 0. if config.attack_ms == 0 else math.exp(-1000 / (config.attack_ms * rate))
        self.release = 0. if config.release_ms == 0 else math.exp(-1000 / (config.release_ms * rate))
        self.gain = float(config.floor)
        self.is_open = False
        self.remaining = 0

    def process(self, samples: np.ndarray, detector: np.ndarray | None = None) -> np.ndarray:
        config = self.config
        gains = np.empty(samples.shape[1], dtype=np.float64)
        gain, is_open, remaining = self.gain, self.is_open, self.remaining
        key = samples if detector is None else detector
        for index, peak in enumerate(np.max(np.abs(key), axis=0)):
            if is_open:
                if peak >= config.close_threshold:
                    remaining = self.hold_frames
                elif remaining:
                    remaining -= 1
                else:
                    is_open = False
            elif peak >= config.open_threshold:
                is_open = True
                remaining = self.hold_frames
            target = 1. if is_open else config.floor
            coefficient = self.attack if target > gain else self.release
            gain = coefficient * gain + (1 - coefficient) * target
            gains[index] = gain
        self.gain, self.is_open, self.remaining = gain, is_open, remaining
        return samples * gains[None, :]


def saturate(samples: np.ndarray, config: SoftSaturation) -> np.ndarray:
    if config.mix == 0:
        return samples.copy()
    wet = np.tanh(samples * config.drive) / math.tanh(config.drive)
    return samples * (1 - config.mix) + wet * config.mix


def adjust_width(samples: np.ndarray, config: StereoWidth) -> np.ndarray:
    if samples.shape[0] != 2:
        raise SequenceError("stereo width requires stereo processing")
    if config.width == 1:
        return samples.copy()
    mid = (samples[0] + samples[1]) * .5
    side = (samples[0] - samples[1]) * (.5 * config.width)
    return np.stack((mid + side, mid - side))
