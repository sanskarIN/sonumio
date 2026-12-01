"""Original procedural multisample assets with phase-aligned sustain loops.

Unlike rendering a one-off oscillator score, this module authors reusable
source PCM and explicit instrument-zone tuning. The sustained portion is an
integer number of fundamental cycles; all harmonic partials repeat at the
same boundary. Attack/decay shape each partial before that stable loop.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import numpy as np

from .contracts import AudioBuffer, check_rate, make_buffer
from .errors import AudioLimitError
from .sample_instrument_model import SampleLoop
from .sample_sequence import SequenceError, _integer, _number, _tuple
from .sample_sequence_project import MAX_ASSET_BYTES

MAX_LOOP_FRAMES = 65536
MAX_HARMONICS = 128
MAX_PERIODIC_LEAD = 192000 * 5
MAX_PERIODIC_WORK = 24_000_000


def note_frequency(key: int, concert_a: float = 440.) -> float:
    _integer(key, "root note", 0, 127)
    _number(concert_a, "concert A", 400., 480.)
    return concert_a * 2. ** ((key - 69) / 12.)


@dataclass(frozen=True, slots=True)
class PeriodSearch:
    minimum_frames: int = 128
    maximum_frames: int = 8192
    tolerance_cents: float = .5

    def __post_init__(self) -> None:
        _integer(self.minimum_frames, "minimum loop frames", 2, MAX_LOOP_FRAMES)
        _integer(self.maximum_frames, "maximum loop frames", self.minimum_frames, MAX_LOOP_FRAMES)
        _number(self.tolerance_cents, "loop tuning tolerance", .0001, 50.)


@dataclass(frozen=True, slots=True)
class PeriodGeometry:
    frames: int
    cycles: int
    target_hz: float
    realized_hz: float
    tuning_cents: float

    @property
    def error_cents(self) -> float:
        return -self.tuning_cents


def choose_period(target_hz: float, sample_rate: int, search: PeriodSearch = PeriodSearch()) -> PeriodGeometry:
    """Choose the shortest allowed loop meeting the pitch-error constraint."""
    check_rate(sample_rate)
    _number(target_hz, "target fundamental", 1., sample_rate * .475)
    if type(search) is not PeriodSearch:
        raise SequenceError("expected integer-period search settings")
    # The nearest positive cycle count minimizes absolute frequency error for
    # a fixed frame count up to the log-asymmetry. Check both neighbors to
    # minimize the exact absolute cents error (ties use fewer cycles).
    for frames in range(search.minimum_frames, search.maximum_frames + 1):
        ideal = target_hz * frames / sample_rate
        candidates = {max(1, math.floor(ideal)), max(1, math.ceil(ideal))}
        choices = []
        for cycles in candidates:
            realized = cycles * sample_rate / frames
            if realized >= sample_rate * .5:
                continue
            correction = 1200. * math.log2(target_hz / realized)
            choices.append((abs(correction), cycles, realized, correction))
        if not choices:
            continue
        error, cycles, realized, correction = min(choices)
        if error <= search.tolerance_cents:
            return PeriodGeometry(frames, cycles, float(target_hz), realized, correction)
    raise SequenceError("no integer-cycle loop satisfies pitch tolerance and frame bounds")


@dataclass(frozen=True, slots=True)
class HarmonicPartial:
    harmonic: int
    amplitude: float
    sustain: float = 1.
    velocity_exponent: float = 0.
    phase_cycles: float = 0.
    stereo_phase_cycles: float = 0.

    def __post_init__(self) -> None:
        _integer(self.harmonic, "harmonic index", 1, 256)
        _number(self.amplitude, "harmonic amplitude", 0, 2)
        _number(self.sustain, "harmonic sustain", 0, 1)
        _number(self.velocity_exponent, "harmonic velocity exponent", 0, 8)
        _number(self.phase_cycles, "harmonic phase cycles", -1, 1)
        _number(self.stereo_phase_cycles, "stereo phase cycles", -.5, .5)


@dataclass(frozen=True, slots=True)
class PeriodicTimbre:
    partials: tuple[HarmonicPartial, ...]
    attack_frames: int = 0
    decay_frames: int = 0
    channels: int = 1
    gain: float = .7
    peak_target: float | None = None

    def __post_init__(self) -> None:
        _tuple(self.partials, HarmonicPartial, "harmonic partials", 1, MAX_HARMONICS)
        if len({partial.harmonic for partial in self.partials}) != len(self.partials):
            raise SequenceError("duplicate harmonic index")
        if not any(partial.amplitude * partial.sustain > 0 for partial in self.partials):
            raise SequenceError("periodic timbre needs nonzero sustained harmonic")
        _integer(self.attack_frames, "source attack frames", 0, MAX_PERIODIC_LEAD)
        _integer(self.decay_frames, "source decay frames", 0, MAX_PERIODIC_LEAD)
        if self.attack_frames + self.decay_frames > MAX_PERIODIC_LEAD:
            raise AudioLimitError("periodic source lead-in exceeds frame budget")
        if self.decay_frames == 0 and any(partial.sustain != 1 for partial in self.partials):
            raise SequenceError("nonunity harmonic sustain requires a decay interval")
        _integer(self.channels, "periodic source channels", 1, 2)
        if self.channels == 1 and any(partial.stereo_phase_cycles for partial in self.partials):
            raise SequenceError("mono timbre cannot specify stereo phase")
        _number(self.gain, "periodic source gain", 0, 2)
        if self.peak_target is not None:
            _number(self.peak_target, "periodic peak target", .001, 1.)


@dataclass(frozen=True, slots=True)
class PeriodicSourceResult:
    audio: AudioBuffer
    loop: SampleLoop
    geometry: PeriodGeometry
    root_note: int
    velocity: int
    included_harmonics: tuple[int, ...]
    omitted_harmonics: tuple[int, ...]
    applied_gain: float
    peak_before_gain: float

    def summary(self) -> dict:
        return {"protocol": "sonumio-periodic-instrument-source-v1", "sample_rate": self.audio.sample_rate,
                "channels": self.audio.channels, "frames": self.audio.frames, "root_note": self.root_note,
                "velocity": self.velocity, "loop": asdict(self.loop), "period": asdict(self.geometry),
                "included_harmonics": list(self.included_harmonics), "omitted_harmonics": list(self.omitted_harmonics),
                "applied_gain": self.applied_gain, "peak_before_gain": self.peak_before_gain,
                "output_peak": float(np.max(np.abs(self.audio.samples))), "original_procedural_pcm": True,
                "model_inference": False, "anti_aliasing_guaranteed": False}


def periodic_preflight(timbre: PeriodicTimbre, sample_rate: int, root_note: int, velocity: int,
                       search: PeriodSearch = PeriodSearch(), *, concert_a: float = 440.,
                       maximum_harmonic_hz: float | None = None) -> tuple[PeriodGeometry, tuple[HarmonicPartial, ...], tuple[int, ...], int]:
    if type(timbre) is not PeriodicTimbre:
        raise SequenceError("expected periodic timbre")
    _integer(velocity, "capture velocity", 1, 127)
    geometry = choose_period(note_frequency(root_note, concert_a), sample_rate, search)
    limit = sample_rate * .475
    if maximum_harmonic_hz is not None:
        _number(maximum_harmonic_hz, "maximum harmonic frequency", 1, limit)
        limit = maximum_harmonic_hz
    included = tuple(sorted((partial for partial in timbre.partials if partial.harmonic * geometry.realized_hz <= limit),
                            key=lambda partial: partial.harmonic))
    omitted = tuple(sorted(partial.harmonic for partial in timbre.partials if partial not in included))
    if not any(partial.amplitude * partial.sustain > 0 for partial in included):
        raise SequenceError("frequency limit excludes all nonzero sustained partials")
    frames = timbre.attack_frames + timbre.decay_frames + geometry.frames
    if frames * timbre.channels * 4 > MAX_ASSET_BYTES or frames > sample_rate * 120:
        raise AudioLimitError("periodic source exceeds instrument asset budget")
    if frames * timbre.channels * len(included) > MAX_PERIODIC_WORK:
        raise AudioLimitError("periodic source harmonic work exceeds budget")
    return geometry, included, omitted, frames


def _partial_amplitude(partial: HarmonicPartial, timbre: PeriodicTimbre, frames: int, velocity: int) -> np.ndarray:
    age = np.arange(frames, dtype=np.float64)
    value = np.full(frames, partial.sustain, dtype=np.float64)
    if timbre.decay_frames:
        offset = age - timbre.attack_frames
        value = np.where((offset >= 0) & (offset < timbre.decay_frames),
                         1. - (1. - partial.sustain) * offset / timbre.decay_frames, value)
    if timbre.attack_frames:
        value = np.where(age < timbre.attack_frames, age / timbre.attack_frames, value)
    return value * partial.amplitude * (velocity / 127.) ** partial.velocity_exponent


def render_periodic_source(timbre: PeriodicTimbre, sample_rate: int, root_note: int, velocity: int,
                           search: PeriodSearch = PeriodSearch(), *, concert_a: float = 440.,
                           maximum_harmonic_hz: float | None = None) -> PeriodicSourceResult:
    geometry, included, omitted, frames = periodic_preflight(timbre, sample_rate, root_note, velocity, search,
                                                             concert_a=concert_a, maximum_harmonic_hz=maximum_harmonic_hz)
    loop_start = timbre.attack_frames + timbre.decay_frames
    # Integer phase numerators guarantee exact phase repetition at the
    # sustain seam. Lead-in phases are defined by the same periodic clock.
    frame_indices = np.arange(frames, dtype=np.int64) - loop_start
    output = np.zeros((timbre.channels, frames), dtype=np.float64)
    for partial in included:
        phase = np.remainder(frame_indices * geometry.cycles * partial.harmonic, geometry.frames) / geometry.frames
        amplitude = _partial_amplitude(partial, timbre, frames, velocity)
        output[0] += amplitude * np.sin(2. * np.pi * (phase + partial.phase_cycles))
        if timbre.channels == 2:
            output[1] += amplitude * np.sin(2. * np.pi * (phase + partial.phase_cycles + partial.stereo_phase_cycles))
    peak = float(np.max(np.abs(output)))
    if not math.isfinite(peak):
        raise AudioLimitError("periodic source produced nonfinite PCM")
    gain = timbre.gain
    if timbre.peak_target is not None:
        if peak == 0.:
            raise SequenceError("cannot peak-normalize a silent periodic source")
        # Normalize before applying the explicit timbre gain.
        gain *= timbre.peak_target / peak
    output *= gain
    audio = make_buffer(output.astype(np.float32), sample_rate, source_note="original integer-cycle harmonic sample")
    return PeriodicSourceResult(audio, SampleLoop(loop_start, frames), geometry, root_note, velocity,
                                tuple(partial.harmonic for partial in included), omitted, gain, peak)
