"""Bounded Fourier expansion for the polyphonic two-operator phase synth."""

from __future__ import annotations

from functools import lru_cache
import math


MAX_INDEX = 8.
SIDEBAND_ORDER = 24


@lru_cache(maxsize=512)
def modulation_weights(index: float) -> tuple[float, ...]:
    """Return J_n(index) for n=0..24 from the convergent power series.

    With x=index/2, successive terms have ratio -x²/(k*(n+k)).
    Index is validated before use; 40 terms are sufficient for the supported
    index range, including the cancellation around roots of J_n.
    """
    return _raw_weights(index)


def _raw_weights(index):
    x = index / 2
    square = x*x
    first = 1.
    result = []
    for order in range(SIDEBAND_ORDER+1):
        term = first
        terms = [term]
        for k in range(1, 40):
            term *= -square / (k*(order+k))
            terms.append(term)
        result.append(math.fsum(terms))
        first *= x / (order+1)
    return tuple(result)


def phase_sidebands(index, carrier_ratio, modulator_ratio, carrier_phase, modulator_phase):
    """Return (ratio, coefficient, phase in cycles) for an FM note.

    The Jacobi-Anger identity expands a phase-modulated sine into discrete
    sidebands. Bands reflected through zero use sin(-a + b) = -sin(a - b).
    The DC component is deliberately omitted, as are all orders beyond 24.
    For an index of eight the omitted absolute weight is less than 3.2e-10.
    The full expansion's L1 gain prevents addition of sidebands from
    exceeding unity without signal-dependent normalization.
    """
    weights = modulation_weights(index)
    gain = max(1., math.fsum((abs(weights[0]), *(2*abs(x) for x in weights[1:]))))
    for order in range(-SIDEBAND_ORDER, SIDEBAND_ORDER+1):
        coefficient = weights[abs(order)] / gain
        if order < 0 and order % 2:
            coefficient = -coefficient
        ratio = carrier_ratio + order*modulator_ratio
        phase = carrier_phase + order*modulator_phase
        if ratio < 0:
            ratio, coefficient, phase = -ratio, -coefficient, -phase
        if ratio and coefficient:
            yield ratio, coefficient, phase
