"""Bounded bandlimited interpolation over an instrument's integer playback path.

The path includes lead-in, reverse traversal, forward/ping-pong loops and
crossfaded loop samples. A symmetric raised-cosine windowed sinc operates on
that explicit sequence, not on unrelated source samples outside the zone.
Downsampling narrows the low-pass cutoff and expands the kernel support.
This is a finite approximation, not a guarantee of alias-free output.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .contracts import AudioBuffer
from .errors import AudioLimitError
from .sample_instrument_model import InstrumentZone
from .sample_sequence import SequenceError

SINC_MODES = ("sinc16", "sinc32")
MAX_SINC_RATIO = 8.
MAX_SINC_WORK = 100_000_000
MAX_SINC_CHUNK = 128
ROLLOFF = .94


@dataclass(frozen=True, slots=True)
class SincGeometry:
    radius: int
    cutoff: float

    @property
    def taps(self) -> int:
        return 2 * self.radius


def sinc_geometry(mode: str, ratio: float) -> SincGeometry:
    if mode not in SINC_MODES:
        raise SequenceError("unsupported sinc interpolation quality")
    if type(ratio) not in (int, float) or not 0 < ratio <= MAX_SINC_RATIO:
        raise SequenceError("windowed-sinc pitch ratio exceeds supported range")
    base = 16 if mode == "sinc16" else 32
    radius = math.ceil(base * max(1., ratio))
    cutoff = ROLLOFF / ratio if ratio > 1. else 1.
    return SincGeometry(radius, cutoff)


def _integer_path(source: AudioBuffer, zone: InstrumentZone, distance: np.ndarray, exit_distance: int | None = None) -> np.ndarray:
    """Resolve arbitrary signed integer playback distances with zone edges.

    Before the first distance, the first traversed sample is held. For a
    finite one-shot, the last sample is held beyond its end for the filter
    only; the voice compiler still ends playback at the declared source span.
    """
    samples = source.samples[:, zone.start:zone.stop]
    width = zone.stop - zone.start
    steps = np.maximum(distance, 0)
    loop = zone.loop
    if loop is None:
        positions = np.minimum(steps, width - 1)
        if zone.reverse:
            positions = width - 1 - positions
        return samples[:, positions].astype(np.float64)
    low, high = loop.start - zone.start, loop.stop - zone.start
    if loop.mode == "pingpong":
        span = high - low - 1
        cycle = np.remainder(steps - low, 2 * span)
        reflected = low + np.minimum(cycle, 2 * span - cycle)
        positions = np.where(steps >= low, reflected, steps)
        return samples[:, positions].astype(np.float64)
    fade = loop.crossfade
    period = high - low - fade
    positions = np.where(steps >= high, low + fade + np.remainder(steps - high, period), steps)
    if exit_distance is not None:
        positions = np.where(steps >= exit_distance,
                             np.minimum(width - 1, high + steps - exit_distance), positions)
    output = samples[:, positions].astype(np.float64)
    if fade:
        offset = np.maximum(0, positions - (high - fade))
        alpha = offset.astype(np.float64) / fade
        head = samples[:, low + offset].astype(np.float64)
        output = output * (1. - alpha) + head * alpha
    return output


def _weights(fraction: np.ndarray, offsets: np.ndarray, geometry: SincGeometry) -> np.ndarray:
    delta = fraction[:, None] - offsets[None, :]
    window = .5 + .5 * np.cos(np.pi * delta / geometry.radius)
    window[np.abs(delta) >= geometry.radius] = 0.
    weights = geometry.cutoff * np.sinc(geometry.cutoff * delta) * window
    norm = np.sum(weights, axis=1, keepdims=True)
    if not np.isfinite(norm).all() or np.any(np.abs(norm) < 1e-12):
        raise SequenceError("degenerate instrument sinc normalization")
    return weights / norm


def sinc_sample(source: AudioBuffer, zone: InstrumentZone, distances: np.ndarray, ratio: float, *, exit_distance: int | None = None) -> np.ndarray:
    """Return float64 reconstructed samples for one constant-rate segment.

    Fractional positions are independently evaluated, so splitting this
    call into arbitrary subregions cannot change filter state or phase.
    Working arrays are restricted to a small frame chunk and bounded taps.
    """
    if not isinstance(source, AudioBuffer) or type(zone) is not InstrumentZone:
        raise SequenceError("expected source and instrument zone")
    if zone.stop > source.frames:
        raise SequenceError("sinc source region exceeds source")
    if (not isinstance(distances, np.ndarray) or distances.ndim != 1 or distances.dtype.kind != "f"
            or not 1 <= len(distances) <= 16384 or not np.isfinite(distances).all()
            or np.any(distances < 0) or np.any(distances > 2**31)):
        raise SequenceError("invalid bounded instrument sinc distances")
    if exit_distance is not None:
        loop = zone.loop
        if (type(exit_distance) is not int or loop is None or loop.release_mode != "exit"
                or exit_distance < loop.stop - zone.start
                or (exit_distance - (loop.stop - zone.start)) % (loop.stop - loop.start)):
            raise SequenceError("invalid sinc release loop exit distance")
    geometry = sinc_geometry(zone.interpolation, ratio)
    if len(distances) * geometry.taps * source.channels > MAX_SINC_WORK:
        raise AudioLimitError("sinc interpolation exceeds per-call work budget")
    result = np.empty((source.channels, len(distances)), dtype=np.float64)
    offsets = np.arange(-geometry.radius + 1, geometry.radius + 1, dtype=np.int64)
    for start in range(0, len(distances), MAX_SINC_CHUNK):
        stop = min(start + MAX_SINC_CHUNK, len(distances))
        positions = distances[start:stop]
        base = np.floor(positions).astype(np.int64)
        fraction = positions - base
        if geometry.cutoff == 1. and not fraction.any():
            # Cardinal reconstruction at exact integer positions is exact,
            # not an approximate sum with residual sin(pi*n) terms.
            result[:, start:stop] = _integer_path(source, zone, base, exit_distance)
            continue
        indices = base[:, None] + offsets[None, :]
        samples = _integer_path(source, zone, indices, exit_distance)
        weights = _weights(fraction, offsets, geometry)
        values = np.sum(samples * weights[None, :, :], axis=2)
        if geometry.cutoff == 1.:
            exact = fraction == 0.
            if exact.any():
                values[:, exact] = _integer_path(source, zone, base[exact], exit_distance)
        result[:, start:stop] = values
    return result
