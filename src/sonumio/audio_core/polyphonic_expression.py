"""Bounded sample-clock expression automation with continuously differentiable gain.

An expression curve controls per-note loudness (not pitch). It is deliberately
non-random and bounded in [0,1], so an offline mix bound remains valid.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

MAX_EXPRESSION_POINTS = 128
MIN_EXPRESSION_SEGMENT_MS = 5


@dataclass(frozen=True, slots=True)
class ExpressionPoint:
    frame: int
    level: float


@dataclass(frozen=True, slots=True)
class ExpressionTrajectory:
    frames: np.ndarray
    levels: np.ndarray

    @classmethod
    def compile(cls, points: tuple[ExpressionPoint, ...], rate: int, gate: int):
        from .polyphonic_synthesis import SynthesisError, integer, number
        if type(points) is not tuple or not 1 <= len(points) <= MAX_EXPRESSION_POINTS:
            raise SynthesisError('expression curve must contain 1..128 points')
        ages: list[int] = []
        values: list[float] = []
        min_gap = math.ceil(rate * MIN_EXPRESSION_SEGMENT_MS / 1000)
        for point in points:
            if type(point) is not ExpressionPoint:
                raise SynthesisError('expression curve entries must be ExpressionPoint')
            age = integer(point.frame, 'expression point frame', 0, gate)
            level = number(point.level, 'expression level', 0, 1)
            if not ages and age != 0:
                raise SynthesisError('first expression point must start at zero')
            if ages and age - ages[-1] < min_gap:
                raise SynthesisError('expression points must be at least 5 ms apart')
            ages.append(age)
            values.append(level)
        # Store immutable byte-owned arrays; no caller can mutate a frozen
        # trajectory by switching the NumPy WRITEABLE flag on an owned buffer.
        return cls(np.frombuffer(np.asarray(ages, dtype=np.float64).tobytes(), dtype=np.float64),
                   np.frombuffer(np.asarray(values, dtype=np.float64).tobytes(), dtype=np.float64))

    def evaluate(self, age: np.ndarray) -> np.ndarray:
        """Bounded monotone smoothstep interpolation between neighboring values.

        Left endpoint is exact. After the last point, hold its gain through
        release so the note-off envelope remains the only automatic fade.
        """
        x = np.asarray(age, dtype=np.float64)
        if len(self.frames) == 1:
            return np.full_like(x, self.levels[0])
        i = np.clip(np.searchsorted(self.frames, x, side='right') - 1, 0, len(self.frames)-1)
        j = np.minimum(i+1, len(self.frames)-1)
        width = self.frames[j]-self.frames[i]
        u = np.divide(x-self.frames[i], width, out=np.zeros_like(x), where=width>0)
        u = np.clip(u, 0., 1.)
        curve = u*u*(3.-2.*u)
        return self.levels[i] + (self.levels[j]-self.levels[i])*curve
