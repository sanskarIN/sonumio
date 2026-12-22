"""Analytically integrated, bounded smooth frequency automation for offline DSP.

No resampling, numerical phase integration or independent oscillator runtime.
All automation time coordinates are integer ages on the output sample clock.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

MAX_PITCH_POINTS = 128
MIN_PITCH_SEGMENT_MS = 5
MAX_AUTOMATION_CENTS = 1200.0


@dataclass(frozen=True, slots=True)
class PitchPoint:
    frame: int
    cents: float


@dataclass(frozen=True, slots=True)
class PitchTrajectory:
    """Read-only piecewise cubic frequency ratio and analytic primitive.

    On a segment of length L frames, ratio(u)=r0+(r1-r0)(3u²-2u³).
    Integral in frame units is L*(r0*u+(r1-r0)*(u³-u⁴/2)).
    The primitive and instantaneous frequency join continuously, and the
    frequency derivative is zero at both ends of each segment. After the
    final point, the final frequency is held through note release.
    """
    frames: np.ndarray
    ratios: np.ndarray
    cumulative: np.ndarray
    minimum: float
    maximum: float

    @classmethod
    def compile(cls, points: tuple[PitchPoint, ...], rate: int, gate: int):
        # Lazy import keeps shared error/validation semantics without requiring
        # a second contract module or changing the existing public exception.
        from .polyphonic_synthesis import SynthesisError, integer, number
        if type(points) is not tuple or not 1 <= len(points) <= MAX_PITCH_POINTS:
            raise SynthesisError('pitch curve must contain 1..128 points')
        frames = []
        ratios = []
        min_gap = math.ceil(rate * MIN_PITCH_SEGMENT_MS / 1000)
        for point in points:
            if type(point) is not PitchPoint:
                raise SynthesisError('pitch curve entries must be PitchPoint')
            frame = integer(point.frame, 'pitch point frame', 0, gate)
            cents = number(point.cents, 'pitch point cents', -MAX_AUTOMATION_CENTS, MAX_AUTOMATION_CENTS)
            if not frames and frame != 0:
                raise SynthesisError('first pitch point must be at note age zero')
            if frames and frame - frames[-1] < min_gap:
                raise SynthesisError('pitch points must be increasing and at least 5 ms apart')
            frames.append(frame)
            ratios.append(2.0 ** (cents / 1200.0))
        f = np.asarray(frames, dtype=np.float64)
        r = np.asarray(ratios, dtype=np.float64)
        cumulative = np.concatenate(([0.0], np.cumsum(np.diff(f) * (r[:-1] + r[1:]) * .5)))
        # Immutable backing bytes prevent consumers from re-enabling writes.
        freeze = lambda a: np.frombuffer(a.tobytes(), dtype=np.float64)
        return cls(freeze(f), freeze(r), freeze(cumulative), float(r.min()), float(r.max()))

    def integrated_frames(self, age: np.ndarray) -> np.ndarray:
        """Integral of frequency ratio from onset, in sample-frame units."""
        if len(self.frames) == 1:
            return age * self.ratios[0]
        index = np.searchsorted(self.frames, age, side='right') - 1
        index = np.clip(index, 0, len(self.frames)-1)
        # Final segment uses a constant extension, not a division by zero.
        next_index = np.minimum(index+1, len(self.frames)-1)
        span = self.frames[next_index] - self.frames[index]
        dt = age - self.frames[index]
        u = np.divide(dt, span, out=np.zeros_like(dt), where=span > 0)
        delta = self.ratios[next_index] - self.ratios[index]
        return self.cumulative[index] + self.ratios[index]*dt + delta*span*u**3*(1.0-.5*u)

    def instantaneous_ratio(self, age: np.ndarray) -> np.ndarray:
        """Evaluate derivative of primitive; useful for diagnostics."""
        index = np.clip(np.searchsorted(self.frames, age, side='right')-1, 0, len(self.frames)-1)
        next_index = np.minimum(index+1, len(self.frames)-1)
        span = self.frames[next_index]-self.frames[index]
        u = np.divide(age-self.frames[index], span, out=np.zeros_like(age, dtype=np.float64), where=span>0)
        return self.ratios[index] + (self.ratios[next_index]-self.ratios[index])*u*u*(3.-2.*u)

    def integrated_and_instantaneous(self, age: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate both pitch primitive and derivative with one segment lookup.

        This is an optimization for adaptive harmonic tapering, which needs
        instantaneous frequency and integrated frequency at identical ages.
        Conservative rendering keeps the narrower original primitive method.
        """
        x = np.asarray(age, dtype=np.float64)
        if len(self.frames) == 1:
            return x*self.ratios[0], np.full_like(x, self.ratios[0])
        i = np.clip(np.searchsorted(self.frames, x, side='right')-1, 0, len(self.frames)-1)
        j = np.minimum(i+1, len(self.frames)-1)
        span = self.frames[j]-self.frames[i]
        dt = x-self.frames[i]
        u = np.divide(dt,span,out=np.zeros_like(dt),where=span>0)
        delta = self.ratios[j]-self.ratios[i]
        cumulative = self.cumulative[i] + self.ratios[i]*dt + delta*span*u**3*(1.-.5*u)
        instantaneous = self.ratios[i] + delta*u*u*(3.-2.*u)
        return cumulative, instantaneous
