"""Stable second-order digital filters for the offline mixing engine.

Coefficients use the standard bilinear-transform audio EQ equations. The
normalized denominator is 1 + a1*z^-1 + a2*z^-2. An explicit pole check
rejects invalid or unstable configurations before processing audio.
"""
from __future__ import annotations

from dataclasses import dataclass
import cmath
import math

import numpy as np

from .contracts import check_rate
from .errors import AudioLimitError
from .sample_sequence import SequenceError, _number

MODES = ("lowpass", "highpass", "bandpass", "notch", "allpass", "peaking", "lowshelf", "highshelf")
GAIN_MODES = ("peaking", "lowshelf", "highshelf")
SHELF_MODES = ("lowshelf", "highshelf")
DEFAULT_Q = math.sqrt(.5)


@dataclass(frozen=True, slots=True)
class BiquadInsert:
    """One second-order filter; frequencies in Hz and gain in decibels.

    Q applies to non-shelf modes. Shelf slope is limited to 0 < S <= 1,
    avoiding non-monotonic shelf shapes. The bandpass uses constant peak
    gain (unity at center), not constant skirt gain.
    """
    mode: str
    frequency_hz: float
    q: float = DEFAULT_Q
    gain_db: float = 0.
    shelf_slope: float = 1.

    def __post_init__(self) -> None:
        if type(self.mode) is not str or self.mode not in MODES:
            raise SequenceError("unsupported biquad mode")
        _number(self.frequency_hz, "biquad frequency", 10, 96000)
        _number(self.q, "biquad Q", .05, 24)
        _number(self.gain_db, "biquad gain dB", -24, 24)
        _number(self.shelf_slope, "biquad shelf slope", .1, 1)
        if self.mode not in GAIN_MODES and self.gain_db != 0:
            raise SequenceError("biquad gain applies only to peaking and shelves")
        if self.mode in SHELF_MODES and self.q != DEFAULT_Q:
            raise SequenceError("shelf modes use shelf slope, not Q")
        if self.mode not in SHELF_MODES and self.shelf_slope != 1:
            raise SequenceError("shelf slope applies only to shelves")


@dataclass(frozen=True, slots=True)
class BiquadCoefficients:
    b0: float
    b1: float
    b2: float
    a1: float
    a2: float

    def __post_init__(self) -> None:
        for value in (self.b0, self.b1, self.b2, self.a1, self.a2):
            _number(value, "normalized biquad coefficient", -100, 100)
        if self.pole_radius >= 1.:
            raise SequenceError("unstable digital filter poles")

    @property
    def poles(self) -> tuple[complex, complex]:
        root = cmath.sqrt(self.a1 * self.a1 - 4 * self.a2)
        return (-self.a1 + root) / 2, (-self.a1 - root) / 2

    @property
    def pole_radius(self) -> float:
        return max(abs(pole) for pole in self.poles)

    def response(self, frequency: np.ndarray, rate: int) -> np.ndarray:
        check_rate(rate)
        if (not isinstance(frequency, np.ndarray) or frequency.dtype.kind not in "fi"
                or frequency.ndim != 1 or not 1 <= len(frequency) <= 16384
                or not np.isfinite(frequency).all() or np.any(frequency < 0)
                or np.any(frequency > rate / 2)):
            raise SequenceError("expected bounded frequency vector within Nyquist")
        z = np.exp(-2j * np.pi * frequency.astype(np.float64) / rate)
        return (self.b0 + self.b1 * z + self.b2 * z * z) / (1 + self.a1 * z + self.a2 * z * z)


def design_biquad(insert: BiquadInsert, rate: int) -> BiquadCoefficients:
    if type(insert) is not BiquadInsert:
        raise SequenceError("expected BiquadInsert")
    check_rate(rate)
    if insert.frequency_hz >= rate / 2:
        raise SequenceError("biquad frequency must be below Nyquist")
    mode = insert.mode
    # Exact transparent EQ when a boost/cut band is set to 0 dB. Avoid
    # retaining a nearly cancelling pole/zero pair in the processing path.
    if mode in GAIN_MODES and insert.gain_db == 0:
        return BiquadCoefficients(1., 0., 0., 0., 0.)
    angle = 2 * math.pi * insert.frequency_hz / rate
    c, s = math.cos(angle), math.sin(angle)
    alpha = s / (2 * insert.q)
    a0, a1, a2 = 1 + alpha, -2 * c, 1 - alpha
    if mode == "lowpass":
        b0, b1, b2 = (1 - c) / 2, 1 - c, (1 - c) / 2
    elif mode == "highpass":
        b0, b1, b2 = (1 + c) / 2, -(1 + c), (1 + c) / 2
    elif mode == "bandpass":
        b0, b1, b2 = alpha, 0., -alpha
    elif mode == "notch":
        b0, b1, b2 = 1., -2 * c, 1.
    elif mode == "allpass":
        b0, b1, b2 = 1 - alpha, -2 * c, 1 + alpha
    elif mode == "peaking":
        A = 10 ** (insert.gain_db / 40)
        b0, b1, b2 = 1 + alpha * A, -2 * c, 1 - alpha * A
        a0, a1, a2 = 1 + alpha / A, -2 * c, 1 - alpha / A
    else:
        A = 10 ** (insert.gain_db / 40)
        alpha = s / 2 * math.sqrt((A + 1 / A) * (1 / insert.shelf_slope - 1) + 2)
        term = 2 * math.sqrt(A) * alpha
        plus, minus = A + 1, A - 1
        if mode == "lowshelf":
            b0 = A * (plus - minus * c + term)
            b1 = 2 * A * (minus - plus * c)
            b2 = A * (plus - minus * c - term)
            a0 = plus + minus * c + term
            a1 = -2 * (minus + plus * c)
            a2 = plus + minus * c - term
        else:
            b0 = A * (plus + minus * c + term)
            b1 = -2 * A * (minus + plus * c)
            b2 = A * (plus + minus * c - term)
            a0 = plus - minus * c + term
            a1 = 2 * (minus - plus * c)
            a2 = plus - minus * c - term
    if not math.isfinite(a0) or a0 <= 0:
        raise SequenceError("invalid biquad denominator")
    return BiquadCoefficients(b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0)


class BiquadState:
    """Transposed direct form II, independent state per channel."""
    __slots__ = ("coefficients", "_state")

    def __init__(self, coefficients: BiquadCoefficients, channels: int) -> None:
        if type(coefficients) is not BiquadCoefficients or type(channels) is not int or channels not in (1, 2):
            raise SequenceError("invalid biquad state geometry")
        self.coefficients = coefficients
        self._state = np.zeros((channels, 2), dtype=np.float64)

    def process(self, samples: np.ndarray) -> np.ndarray:
        if (not isinstance(samples, np.ndarray) or samples.dtype != np.float64 or samples.ndim != 2
                or samples.shape[0] != self._state.shape[0] or not 1 <= samples.shape[1] <= 65536
                or not np.isfinite(samples).all() or np.max(np.abs(samples)) > 1e12):
            raise SequenceError("expected bounded finite biquad input")
        c = self.coefficients
        if c == BiquadCoefficients(1., 0., 0., 0., 0.):
            return samples.copy()
        output = np.empty_like(samples)
        next_state = self._state.copy()
        for channel in range(samples.shape[0]):
            s1, s2 = map(float, next_state[channel])
            for frame, value in enumerate(samples[channel]):
                x = float(value)
                y = c.b0 * x + s1
                s1 = c.b1 * x - c.a1 * y + s2
                s2 = c.b2 * x - c.a2 * y
                output[channel, frame] = y
            next_state[channel] = (s1, s2)
        if not np.isfinite(output).all() or np.max(np.abs(output)) > 1e12 or not np.isfinite(next_state).all():
            raise AudioLimitError("biquad state exceeds finite working range")
        self._state[:] = next_state
        return output
