"""Original procedural one-shot instrument recordings with resonant partials.

This authors bounded pitched/percussive sample assets from independent
exponentially decaying partials and optional seeded, filtered noise. No
external sounds, model weights, recordings or musical compositions are used.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .contracts import AudioBuffer, check_rate, make_buffer
from .errors import AudioLimitError
from .sample_instrument_periodic import note_frequency
from .sample_sequence import SequenceError, _integer, _number, _tuple
from .sample_sequence_project import MAX_ASSET_BYTES

MAX_TRANSIENT_PARTIALS = 64
MAX_TRANSIENT_FRAMES = 192000 * 10
MAX_TRANSIENT_WORK = 24_000_000
MAX_NOISE_FRAMES = 192000 * 2


@dataclass(frozen=True, slots=True)
class ResonantPartial:
    ratio: float
    amplitude: float
    decay_frames: float
    rise_frames: int = 0
    velocity_exponent: float = 0.
    phase_cycles: float = 0.
    stereo_phase_cycles: float = 0.

    def __post_init__(self) -> None:
        _number(self.ratio, "resonant frequency ratio", .125, 256)
        _number(self.amplitude, "resonant amplitude", 0, 2)
        _number(self.decay_frames, "resonant decay time frames", 1, MAX_TRANSIENT_FRAMES)
        _integer(self.rise_frames, "resonant rise frames", 0, MAX_TRANSIENT_FRAMES)
        _number(self.velocity_exponent, "resonant velocity exponent", 0, 8)
        _number(self.phase_cycles, "resonant phase", -1, 1)
        _number(self.stereo_phase_cycles, "resonant stereo phase", -.5, .5)


@dataclass(frozen=True, slots=True)
class NoiseBurst:
    seed: int
    frames: int
    amplitude: float
    decay_frames: float
    rise_frames: int = 0
    lowpass_hz: float | None = None
    highpass_hz: float | None = None
    velocity_exponent: float = 0.
    stereo: str = "independent"

    def __post_init__(self) -> None:
        _integer(self.seed, "noise seed", 0, 2**64 - 1)
        _integer(self.frames, "noise frames", 1, MAX_NOISE_FRAMES)
        _number(self.amplitude, "noise amplitude", 0, 2)
        _number(self.decay_frames, "noise decay frames", 1, MAX_NOISE_FRAMES)
        _integer(self.rise_frames, "noise rise frames", 0, self.frames)
        if self.lowpass_hz is not None:
            _number(self.lowpass_hz, "noise lowpass", 1, 96000)
        if self.highpass_hz is not None:
            _number(self.highpass_hz, "noise highpass", 1, 96000)
        if self.lowpass_hz is not None and self.highpass_hz is not None and self.highpass_hz >= self.lowpass_hz:
            raise SequenceError("noise highpass must be below lowpass")
        _number(self.velocity_exponent, "noise velocity exponent", 0, 8)
        if self.stereo not in ("independent", "linked"):
            raise SequenceError("unsupported noise stereo policy")


@dataclass(frozen=True, slots=True)
class TransientTimbre:
    frames: int
    partials: tuple[ResonantPartial, ...]
    noise: NoiseBurst | None = None
    channels: int = 1
    gain: float = .7
    end_fade_frames: int = 16
    peak_target: float | None = None

    def __post_init__(self) -> None:
        _integer(self.frames, "transient frames", 1, MAX_TRANSIENT_FRAMES)
        _tuple(self.partials, ResonantPartial, "resonant partials", 0, MAX_TRANSIENT_PARTIALS)
        if self.noise is not None:
            if type(self.noise) is not NoiseBurst or self.noise.frames > self.frames:
                raise SequenceError("noise burst exceeds transient geometry")
        if not any(partial.amplitude > 0 for partial in self.partials) and (self.noise is None or self.noise.amplitude == 0):
            raise SequenceError("transient requires a nonzero source component")
        _integer(self.channels, "transient channels", 1, 2)
        if self.channels == 1 and any(partial.stereo_phase_cycles for partial in self.partials):
            raise SequenceError("mono transient cannot specify stereo phase")
        _number(self.gain, "transient gain", 0, 2)
        _integer(self.end_fade_frames, "transient end fade", 0, self.frames)
        if self.peak_target is not None:
            _number(self.peak_target, "transient peak target", .001, 1)


@dataclass(frozen=True, slots=True)
class TransientSourceResult:
    audio: AudioBuffer
    root_note: int
    velocity: int
    fundamental_hz: float
    included_partials: tuple[int, ...]
    omitted_partials: tuple[int, ...]
    noise_seed: int | None
    peak_before_gain: float
    applied_gain: float

    def summary(self) -> dict:
        return {"protocol": "sonumio-transient-instrument-source-v1", "sample_rate": self.audio.sample_rate,
                "channels": self.audio.channels, "frames": self.audio.frames, "root_note": self.root_note,
                "velocity": self.velocity, "fundamental_hz": self.fundamental_hz,
                "included_partials": list(self.included_partials), "omitted_partials": list(self.omitted_partials),
                "noise_seed": self.noise_seed, "peak_before_gain": self.peak_before_gain, "applied_gain": self.applied_gain,
                "output_peak": float(np.max(np.abs(self.audio.samples))), "original_procedural_pcm": True,
                "model_inference": False}


def transient_preflight(timbre: TransientTimbre, sample_rate: int, root_note: int, velocity: int,
                        *, concert_a: float = 440., maximum_partial_hz: float | None = None) -> tuple[float, tuple[int, ...], tuple[int, ...]]:
    if type(timbre) is not TransientTimbre:
        raise SequenceError("expected transient timbre")
    check_rate(sample_rate)
    _integer(velocity, "capture velocity", 1, 127)
    fundamental = note_frequency(root_note, concert_a)
    limit = sample_rate * .475
    if maximum_partial_hz is not None:
        _number(maximum_partial_hz, "maximum partial frequency", 1, limit)
        limit = maximum_partial_hz
    included = tuple(index for index, partial in enumerate(timbre.partials) if fundamental * partial.ratio <= limit)
    omitted = tuple(index for index in range(len(timbre.partials)) if index not in included)
    if not any(timbre.partials[index].amplitude > 0 for index in included) and (timbre.noise is None or not timbre.noise.amplitude):
        raise SequenceError("frequency limit excludes all active transient partials")
    if timbre.frames * timbre.channels * 4 > MAX_ASSET_BYTES or timbre.frames > sample_rate * 120:
        raise AudioLimitError("transient exceeds source asset geometry")
    work = timbre.frames * timbre.channels * len(included)
    if timbre.noise is not None:
        burst = timbre.noise
        for cutoff in (burst.lowpass_hz, burst.highpass_hz):
            if cutoff is not None and cutoff >= sample_rate / 2:
                raise SequenceError("noise cutoff must be below Nyquist")
        work += burst.frames * timbre.channels * (2 + int(burst.lowpass_hz is not None) + int(burst.highpass_hz is not None))
    if work > MAX_TRANSIENT_WORK:
        raise AudioLimitError("transient synthesis exceeds arithmetic budget")
    return fundamental, included, omitted


def _decay(age: np.ndarray, rise_frames: int, decay_frames: float) -> np.ndarray:
    # Decay time is the e-fold amplitude time after the linear rise stage.
    result = np.exp(-np.maximum(0., age - rise_frames) / decay_frames)
    if rise_frames:
        result *= np.minimum(1., age / rise_frames)
    return result


def _one_pole(signal: np.ndarray, cutoff: float, rate: int, *, highpass: bool = False) -> np.ndarray:
    alpha = -math.expm1(-2. * math.pi * cutoff / rate)
    result = np.empty_like(signal)
    # Each channel has independent filter state; the definition is causal.
    for channel in range(signal.shape[0]):
        state = 0.
        for i, x in enumerate(signal[channel]):
            state += alpha * (float(x) - state)
            result[channel, i] = float(x) - state if highpass else state
    return result


def _noise(burst: NoiseBurst, sample_rate: int, channels: int, velocity: int) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(burst.seed))
    count = 1 if burst.stereo == "linked" else channels
    # Frame-major draws make a stereo pair's time sequence explicit.
    values = (2. * rng.random((burst.frames, count)) - 1.).T.copy()
    if burst.highpass_hz is not None:
        values = _one_pole(values, burst.highpass_hz, sample_rate, highpass=True)
    if burst.lowpass_hz is not None:
        values = _one_pole(values, burst.lowpass_hz, sample_rate)
    values *= _decay(np.arange(burst.frames, dtype=np.float64), burst.rise_frames, burst.decay_frames)
    values *= burst.amplitude * (velocity / 127.) ** burst.velocity_exponent
    if count != channels:
        values = np.repeat(values, channels, axis=0)
    return values


def render_transient_source(timbre: TransientTimbre, sample_rate: int, root_note: int, velocity: int,
                            *, concert_a: float = 440., maximum_partial_hz: float | None = None) -> TransientSourceResult:
    fundamental, included, omitted = transient_preflight(timbre, sample_rate, root_note, velocity,
                                                          concert_a=concert_a, maximum_partial_hz=maximum_partial_hz)
    age = np.arange(timbre.frames, dtype=np.float64)
    output = np.zeros((timbre.channels, timbre.frames), dtype=np.float64)
    for index in included:
        partial = timbre.partials[index]
        phase = np.remainder(age * (fundamental * partial.ratio / sample_rate), 1.)
        amp = partial.amplitude * (velocity / 127.) ** partial.velocity_exponent
        envelope = amp * _decay(age, partial.rise_frames, partial.decay_frames)
        output[0] += envelope * np.sin(2. * np.pi * (phase + partial.phase_cycles))
        if timbre.channels == 2:
            output[1] += envelope * np.sin(2. * np.pi * (phase + partial.phase_cycles + partial.stereo_phase_cycles))
    if timbre.noise is not None:
        output[:, :timbre.noise.frames] += _noise(timbre.noise, sample_rate, timbre.channels, velocity)
    fade = timbre.end_fade_frames
    if fade:
        # Exact zero endpoint, including a one-frame fade.
        output[:, -fade:] *= np.arange(fade - 1, -1, -1, dtype=np.float64) / max(1, fade - 1)
    peak = float(np.max(np.abs(output)))
    gain = timbre.gain
    if timbre.peak_target is not None:
        if peak == 0.:
            raise SequenceError("cannot peak-normalize a silent transient")
        gain *= timbre.peak_target / peak
    audio = make_buffer((output * gain).astype(np.float32), sample_rate, source_note="original resonant/noise instrument sample")
    return TransientSourceResult(audio, root_note, velocity, fundamental, included, omitted,
                                 timbre.noise.seed if timbre.noise is not None else None, peak, gain)
