"""Private float64 low-pass states for the offline polyphonic instrument."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np

from .errors import AudioContractError
from .filters import Biquad, FilterSpec, design_biquad


@dataclass(slots=True)
class LowpassState64:
    """Transposed direct form II with a scalar binary64 state per voice."""

    coefficients: Biquad
    delay1: float = 0.
    delay2: float = 0.

    def process(self, source: np.ndarray) -> np.ndarray:
        c = self.coefficients
        b0, b1, b2, a1, a2 = c.b0, c.b1, c.b2, c.a1, c.a2
        d1, d2 = self.delay1, self.delay2
        values = source.tolist()
        for i, sample in enumerate(values):
            value = b0*sample + d1
            d1 = b1*sample - a1*value + d2
            d2 = b2*sample - a2*value
            values[i] = value
        result = np.asarray(values, dtype=np.float64)
        if not (math.isfinite(d1) and math.isfinite(d2) and np.isfinite(result).all()):
            raise AudioContractError("Subtractive voice filter diverged")
        self.delay1, self.delay2 = d1, d2
        return result


def impulse_l1_bound(coefficients: Biquad) -> float:
    """Sum a causal impulse prefix and bound its infinite resonant tail.

    The low-pass policy keeps complex conjugate poles z=r*exp(±iθ).
    If u,v are the first two omitted samples, the tail obeys
    r**n*(u*cos(nθ) + (v-r*u*cosθ)/(r*sinθ)*sin(nθ)).
    Its absolute sum is bounded by the sinusoid's peak divided by 1-r.
    """
    c = coefficients
    r_sin = c.a2 - .25*c.a1*c.a1
    if not 0. < c.a2 < 1. or not r_sin > 0.:
        raise AudioContractError("Expected stable complex low-pass poles")
    radius = math.sqrt(c.a2)
    r_sin = math.sqrt(r_sin)
    # Stable evaluation of 1 - sqrt(a2) near a pole radius of unity.
    one_minus_radius = (1. - c.a2) / (1. + radius)
    state = LowpassState64(c)
    x = np.zeros(192, dtype=np.float64)
    x[0] = 1.
    prefix = math.fsum(abs(value) for value in state.process(x))
    remaining_peak = math.hypot(
        state.delay1, (state.delay2 - .5*c.a1*state.delay1)/r_sin,
    )
    # Add positive slack for binary64 rounding in the bounded domain.
    return (prefix + remaining_peak/one_minus_radius) * (1. + 1e-8) + 1e-8


@lru_cache(maxsize=256)
def compile_lowpass(rate: int, cutoff_hz: float, q: float) -> tuple[Biquad, float]:
    """Reuse the project's checked RBJ coefficient design and cache only data."""
    c = design_biquad(FilterSpec(rate, cutoff_hz, "lowpass", q))
    return c, impulse_l1_bound(c)


class SubtractiveFilter:
    """Two independently stable endpoints, not switching IIR coefficients.

    Feeding both filters continuously makes the convex envelope morph independent
    of block boundaries and prevents stale states when a branch becomes audible.
    """

    __slots__ = ("dark", "bright", "inverse_bound", "_next")

    def __init__(self, rate: int, cutoff_hz: float, bright_hz: float | None, q: float):
        dark, bound = compile_lowpass(rate, cutoff_hz, q)
        self.dark = LowpassState64(dark)
        self.bright = None
        if bright_hz is not None and bright_hz != cutoff_hz:
            bright, bright_bound = compile_lowpass(rate, bright_hz, q)
            self.bright = LowpassState64(bright)
            bound = max(bound, bright_bound)
        self.inverse_bound = 1. / max(1., bound)
        self._next = 0

    @property
    def work_per_frame(self):
        return 12 if self.bright is None else 30

    def _validate_block(self, source: np.ndarray, age: int, morph: np.ndarray | None):
        if age != self._next:
            raise AudioContractError("Subtractive voice requires contiguous frame ages")
        if self.bright is not None and (morph is None or morph.shape != source.shape):
            raise AudioContractError("Subtractive filter envelope shape mismatch")

    def _mix(self, dark: np.ndarray, bright: np.ndarray | None, morph: np.ndarray | None):
        if bright is not None:
            # Convex mix: each endpoint's impulse L1 bound covers every
            # possible bounded oscillator input, including pitch motion.
            dark *= 1. - morph
            dark += bright*morph
        dark *= self.inverse_bound
        return dark

    def process(self, source: np.ndarray, age: int, morph: np.ndarray | None):
        self._validate_block(source, age, morph)
        dark = self.dark.process(source)
        bright = self.bright.process(source) if self.bright is not None else None
        result = self._mix(dark, bright, morph)
        self._next += len(source)
        return result


# Only a dense block of independent stages benefits from NumPy's per-frame
# vector operations. Small/sparse blocks keep the existing scalar recurrence.
MIN_BATCH_STAGES = 96
MIN_BATCH_FRAMES = 64
MAX_BATCH_FRAMES = 512
MAX_BATCH_STAGES = 256  # 64 active + 64 stealing tails, two states per voice


def process_filter_batch(
    blocks: list[tuple[SubtractiveFilter, np.ndarray, int, np.ndarray | None]],
) -> list[np.ndarray] | None:
    """Run the exact scalar recurrence across columns, not across time.

    No approximated impulse response, FFT, fused product/sum, or block reset.
    The bounded source/output matrices together use at most 2 MiB in float64.
    State is committed only after successful processing; allocation refusal
    leaves every input voice unmodified so the caller can use its scalar path.
    """
    if not blocks:
        return []
    frames = len(blocks[0][1])
    if not 1 <= frames <= MAX_BATCH_FRAMES:
        return None
    try:
        if len({id(voice) for voice, _, _, _ in blocks}) != len(blocks):
            raise AudioContractError("Duplicate voice in subtractive filter batch")
        states = []
        for voice, source, age, morph in blocks:
            voice._validate_block(source, age, morph)
            if source.shape != (frames,):
                raise AudioContractError("Inconsistent subtractive batch frame count")
            states.append(voice.dark)
            if voice.bright is not None:
                states.append(voice.bright)
        if len(states) > MAX_BATCH_STAGES:
            return None

        matrix = np.empty((frames, len(states)), dtype=np.float64)
        output = np.empty_like(matrix)
        column = 0
        for voice, source, _, _ in blocks:
            matrix[:, column] = source
            column += 1
            if voice.bright is not None:
                matrix[:, column] = source
                column += 1
        b0, b1, b2, a1, a2 = np.asarray([
            (p.coefficients.b0, p.coefficients.b1, p.coefficients.b2,
             p.coefficients.a1, p.coefficients.a2) for p in states
        ], dtype=np.float64).T.copy()
        d1 = np.asarray([p.delay1 for p in states], dtype=np.float64)
        d2 = np.asarray([p.delay2 for p in states], dtype=np.float64)
        t1 = np.empty_like(d1)
        t2 = np.empty_like(d1)
        mul, add, sub = np.multiply, np.add, np.subtract
        for x, y in zip(matrix, output):
            # Keep the multiplication/subtraction order of LowpassState64
            # exactly, with separate ufuncs so products are rounded first.
            mul(b0, x, out=y)
            add(y, d1, out=y)
            mul(b1, x, out=t1)
            mul(a1, y, out=t2)
            sub(t1, t2, out=t1)
            add(t1, d2, out=d1)
            mul(b2, x, out=d2)
            mul(a2, y, out=t2)
            sub(d2, t2, out=d2)
        if not (np.isfinite(output).all() and np.isfinite(d1).all() and np.isfinite(d2).all()):
            raise AudioContractError("Subtractive voice filter diverged")

        results = []
        column = 0
        for voice, _, _, morph in blocks:
            dark = output[:, column]
            column += 1
            bright = None
            if voice.bright is not None:
                bright = output[:, column]
                column += 1
            results.append(voice._mix(dark, bright, morph))
        next_states = list(zip(d1.tolist(), d2.tolist()))
        next_ages = [voice._next + frames for voice, _, _, _ in blocks]
    except MemoryError:
        return None
    for state, (delay1, delay2) in zip(states, next_states):
        state.delay1, state.delay2 = delay1, delay2
    for (voice, _, _, _), age in zip(blocks, next_ages):
        voice._next = age
    return results
