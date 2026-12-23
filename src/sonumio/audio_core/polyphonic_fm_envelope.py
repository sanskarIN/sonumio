"""Sample-clock control of the two-operator FM modulation index.

An immutable source-side lookup interpolates the existing normalized Fourier
weights. Oscillator phase and gain-envelope ownership remain with the voice.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

from .polyphonic_spectra import MAX_INDEX, SIDEBAND_ORDER, _raw_weights
from .polyphonic_stage_envelope import EnvelopeSpec
import math

_GRID = 256                # cells per radian; 2049 rows with the endpoint
_MIN_RAMP_SECONDS = .010


@dataclass(frozen=True, slots=True)
class FMEnvelope:
    """Shape FM index between floor * velocity-adjusted index and full index."""

    shape: EnvelopeSpec = field(default_factory=lambda: EnvelopeSpec(
        attack=.025, hold=.02, decay=.13, sustain=.4, release=.10,
        attack_curve="smooth", decay_curve="smooth", release_curve="smooth"))
    floor: float = 0.

    def __post_init__(self):
        if type(self.shape) is not EnvelopeSpec:
            raise ValueError("FM envelope requires EnvelopeSpec")
        if type(self.floor) not in (int, float) or not 0. <= self.floor <= 1.:
            raise ValueError("FM index floor must be finite and in [0, 1]")
        for stage in ("attack", "decay", "release"):
            if getattr(self.shape, stage) < _MIN_RAMP_SECONDS or (
                    getattr(self.shape, f"{stage}_curve") != "smooth"):
                raise ValueError("FM index ramps must use smooth curves of at least 10 ms")

    @property
    def taper_margin_hz(self):
        """Conservative extra taper room, not an exact bound on transient energy."""
        return 8. / min(self.shape.attack, self.shape.decay, self.shape.release)


def dynamic_bands(model, cutoff, gain):
    """Precompile every potentially audible order, including reflected bands."""
    bands = []
    for order in range(-SIDEBAND_ORDER, SIDEBAND_ORDER+1):
        ratio = model.carrier_ratio + order*model.modulator_ratio
        offset = model.carrier_phase + order*model.modulator_phase
        sign = -1. if order < 0 and order % 2 else 1.
        if ratio < 0.:
            ratio, sign, offset = -ratio, -sign, -offset
        if ratio:
            coefficient = sign * cutoff(ratio) * gain
            if coefficient:
                bands.append((abs(order), ratio, coefficient, offset))
    return tuple(bands)


def normalized_weight_rows():
    """Immutable float64-ready table, independent of the legacy FM LRU."""
    rows = []
    for tick in range(int(MAX_INDEX*_GRID)+1):
        weights = _raw_weights(tick/_GRID)
        gain = max(1., math.fsum((abs(weights[0]), *(2*abs(x) for x in weights[1:]))))
        rows.append(tuple(weight/gain for weight in weights))
    return tuple(rows)


@lru_cache(maxsize=1)
def _weight_array():
    import numpy as np
    table = np.asarray(normalized_weight_rows(), dtype=np.float64)
    table.setflags(write=False)
    return table


def weight_columns(index_radians):
    """Return an order accessor using bounded O(block_size) working vectors.

    Runtime caller has already validated the index domain. Clip only the
    roundoff at its endpoints; the last endpoint is the final cell's right
    boundary, not a new cell.
    """
    import numpy as np
    rows = _weight_array()
    x = np.clip(index_radians * _GRID, 0., MAX_INDEX*_GRID)
    cell = np.minimum(x.astype(np.intp), len(rows)-2)
    u = x-cell

    def column(order):
        # Convex combinations preserve the normalized two-sided L1 bound.
        return (1.-u)*rows[cell, order] + u*rows[cell+1, order]

    return column
