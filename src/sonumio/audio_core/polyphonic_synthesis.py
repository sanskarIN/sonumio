"""Bounded offline additive, FM and subtractive synthesis; no learned weights."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterator

import numpy as np

from .plucked_string import MAX_STRING_DELAY, MIN_STRING_DELAY, StringVoice, _StringFeedback
from .polyphonic_pitch import PitchPoint, PitchTrajectory, MAX_PITCH_POINTS
from .polyphonic_expression import ExpressionPoint, ExpressionTrajectory, MAX_EXPRESSION_POINTS
from .polyphonic_spectra import MAX_INDEX, phase_sidebands
from .polyphonic_fm_envelope import FMEnvelope, dynamic_bands, weight_columns
from .polyphonic_modulation import VoiceLFO, VoiceModulation, check_lfos
from .polyphonic_stage_envelope import EnvelopeSpec, SampleEnvelope, ScheduledEnvelope
from .polyphonic_subtractive import (
    MAX_BATCH_FRAMES, MIN_BATCH_FRAMES, MIN_BATCH_STAGES, SubtractiveFilter,
    process_filter_batch,
)
from .wavetable import _harmonic_amplitude

RATES = (24000, 44100, 48000, 96000)
MAX_NOTES = 4096
MAX_SECONDS = 120
MAX_BLOCK = 16384
MAX_WORK = 600_000_000  # conservative partial-frame budget
TAU = 2 * math.pi


class SynthesisError(ValueError):
    """Invalid or unsupported synthesis contract."""


def integer(value, name, low, high):
    if type(value) is not int or not low <= value <= high:
        raise SynthesisError(f"{name} must be an integer in [{low}, {high}]")
    return value


def number(value, name, low, high):
    if type(value) not in (int, float) or not low <= value <= high:
        raise SynthesisError(f"{name} must be finite and in [{low}, {high}]")
    return float(value)


def seconds_to_frames(seconds, rate):
    """Nonnegative time, round half up on the binary64 sample clock."""
    return math.floor(number(seconds, 'seconds', 0, MAX_SECONDS) * rate + .5)


def note_frequency(key, cents=0., concert_a=440.):
    return number(concert_a, 'concert_a', 400, 480) * 2 ** (
        (integer(key, 'key', 0, 127) - 69 + number(cents, 'bend_cents', -200, 200) / 100) / 12)


@dataclass(frozen=True, slots=True)
class Envelope:
    attack: float = .012
    decay: float = .18
    sustain: float = .7
    release: float = .2

    def __post_init__(self):
        for name in ('attack', 'decay', 'release'):
            number(getattr(self, name), name, 0, 10)
        number(self.sustain, 'sustain', 0, 1)

    def frames(self, rate):
        return tuple(seconds_to_frames(v, rate) for v in (self.attack, self.decay, self.release))


@dataclass(frozen=True, slots=True)
class Timbre:
    amplitudes: tuple[float, ...]
    damping: float
    damping_power: float
    brightness: float
    envelope: Envelope

    def __post_init__(self):
        if type(self.amplitudes) is not tuple or not 1 <= len(self.amplitudes) <= 32:
            raise SynthesisError('expected 1..32 harmonic amplitudes')
        for x in self.amplitudes:
            number(x, 'harmonic amplitude', -1, 1)
        if not any(self.amplitudes):
            raise SynthesisError('timbre must contain a nonzero harmonic')
        number(self.damping, 'damping', 0, 30)
        number(self.damping_power, 'damping power', 0, 2)
        number(self.brightness, 'brightness', 0, 2)
        if type(self.envelope) is not Envelope:
            raise SynthesisError('expected Envelope')


@dataclass(frozen=True, slots=True)
class SpectralPartial:
    """One independently phased exponential mode relative to the note pitch."""

    ratio: float
    amplitude: float
    phase: float = 0.  # cycles
    damping: float = 0.  # inverse seconds

    def __post_init__(self):
        number(self.ratio, 'partial ratio', .125, 64.)
        number(self.amplitude, 'partial amplitude', -1., 1.)
        number(self.phase, 'partial phase', -1., 1.)
        number(self.damping, 'partial damping', 0., 120.)


@dataclass(frozen=True, slots=True)
class SpectrumTimbre:
    partials: tuple[SpectralPartial, ...]
    envelope: Envelope

    def __post_init__(self):
        if type(self.partials) is not tuple or not 1 <= len(self.partials) <= 48:
            raise SynthesisError('expected 1..48 spectral partials')
        if any(type(partial) is not SpectralPartial for partial in self.partials):
            raise SynthesisError('expected SpectralPartial entries')
        if not any(partial.amplitude for partial in self.partials):
            raise SynthesisError('timbre must contain a nonzero partial')
        if type(self.envelope) is not Envelope:
            raise SynthesisError('expected Envelope')


@dataclass(frozen=True, slots=True)
class FMTimbre:
    """A sine carrier and sine modulator sharing a note's pitch trajectory.

    The modulation index is in radians. Velocity can scale its depth per
    voice; operator phases are expressed in cycles.
    """

    carrier_ratio: float
    modulator_ratio: float
    index: float
    envelope: Envelope
    carrier_phase: float = 0.
    modulator_phase: float = 0.
    velocity_index: float = 1.
    operator_envelope: FMEnvelope | None = None

    def __post_init__(self):
        number(self.carrier_ratio, 'carrier ratio', .125, 16.)
        number(self.modulator_ratio, 'modulator ratio', .125, 16.)
        number(self.index, 'FM index', 0., MAX_INDEX)
        number(self.carrier_phase, 'carrier phase', -1., 1.)
        number(self.modulator_phase, 'modulator phase', -1., 1.)
        number(self.velocity_index, 'velocity index sensitivity', 0., 1.)
        if self.operator_envelope is not None and type(self.operator_envelope) is not FMEnvelope:
            raise SynthesisError('expected FMEnvelope operator envelope')
        if type(self.envelope) is not Envelope:
            raise SynthesisError('expected Envelope')


@dataclass(frozen=True, slots=True)
class SubtractiveTimbre:
    """Band-limited oscillator followed by a resonant low-pass voice filter."""

    waveform: str
    cutoff_hz: float
    envelope: Envelope
    q: float = .7071067811865476
    bright_cutoff_hz: float | None = None
    filter_envelope: Envelope = Envelope(.012, .24, .15, .12)
    key_tracking: float = 0.
    harmonics: int = 24

    def __post_init__(self):
        if type(self.waveform) is not str or self.waveform not in ('saw', 'square', 'triangle'):
            raise SynthesisError('subtractive waveform must be saw, square or triangle')
        number(self.cutoff_hz, 'cutoff hz', 40., 36000.)
        number(self.q, 'subtractive Q', .60, 4.)
        if self.bright_cutoff_hz is not None:
            number(self.bright_cutoff_hz, 'bright cutoff hz', self.cutoff_hz, 36000.)
        number(self.key_tracking, 'filter key tracking', 0., 1.)
        integer(self.harmonics, 'subtractive harmonic count', 1, 32)
        if type(self.envelope) is not Envelope or type(self.filter_envelope) is not Envelope:
            raise SynthesisError('expected amplitude and filter envelopes')


@dataclass(frozen=True, slots=True)
class PluckedStringTimbre:
    """Fixed-delay Karplus–Strong string; shared ADSR handles its note gate."""

    envelope: Envelope
    damping: float = .992
    brightness: float = .48
    pluck_position: float = .22
    excitation_smoothing: int = 3

    def __post_init__(self):
        if type(self.envelope) is not Envelope:
            raise SynthesisError('expected Envelope')
        number(self.damping, 'string damping', .80, .99999)
        number(self.brightness, 'string brightness', 0., 1.)
        number(self.pluck_position, 'pluck position', .02, .48)
        integer(self.excitation_smoothing, 'excitation smoothing', 1, 15)

    def _feedback_controls(self):
        return StringVoice(self.damping, self.brightness, self.pluck_position,
                           0, 0, self.excitation_smoothing)


# Synthetic profiles, not measured acoustic instrument replicas.
PRESETS = {
    'keys': Timbre((1., .34, .20, .09, .055, .03, .014, .008), .38, .8, .65,
                   Envelope(.006, .25, .66, .18)),
    'pluck': Timbre(tuple(math.sin(math.pi * k * .23) / k for k in range(1, 17)),
                    2.6, .85, .7, Envelope(.003, .24, .45, .14)),
    'pad': Timbre((1., .28, .12, .22, .055, .10, .025, .04, .012, .015),
                  0., 1., .35, Envelope(.28, .35, .84, .55)),
    'string': PluckedStringTimbre(Envelope(.001, .15, .83, .18)),
    'sine': Timbre((1.,), 0., 0., 0., Envelope(.01, 0., 1., .10)),
    # Strong high-velocity operator modulation makes a synthetic electric key.
    'fm_keys': FMTimbre(1., 2., 2.4, Envelope(.006, .35, .42, .23), velocity_index=.85),
    'sub_bass': SubtractiveTimbre(
        'saw', 180., Envelope(.006, .19, .74, .16), q=.92,
        bright_cutoff_hz=1700., filter_envelope=Envelope(.007, .16, .23, .12),
        key_tracking=.28,
    ),
    # An illustrative free-decay struck resonator: inharmonic modes and
    # frequency-dependent damping, not fitted to a particular physical bell.
    'bell': SpectrumTimbre((
        SpectralPartial(1., .9, 0., 2.3),
        SpectralPartial(2.01, .58, .08, 3.4),
        SpectralPartial(2.76, .42, -.10, 5.6),
        SpectralPartial(4.07, .29, .24, 7.8),
        SpectralPartial(5.43, .18, -.19, 11.7),
        SpectralPartial(7.31, .11, .14, 19.5),
    ), Envelope(.002, .45, .55, .7)),
}


@dataclass(frozen=True, slots=True)
class Note:
    identity: str
    start: int
    stop: int
    key: int
    velocity: int = 100
    instrument: str = 'keys'
    pan: float = 0.
    bend_cents: float = 0.
    vibrato_depth: float = 0.  # fractional frequency deviation
    vibrato_hz: float = 5.
    pitch_curve: tuple[PitchPoint, ...] = ()
    expression_curve: tuple[ExpressionPoint, ...] = ()
    modulation: tuple[VoiceLFO, ...] = ()

    def __post_init__(self):
        if type(self.identity) is not str or not 1 <= len(self.identity) <= 80:
            raise SynthesisError('note identity must be a nonempty string of at most 80 characters')
        integer(self.start, 'start', 0, MAX_SECONDS * max(RATES)-1)
        integer(self.stop, 'stop', self.start+1, MAX_SECONDS * max(RATES))
        integer(self.key, 'key', 0, 127)
        integer(self.velocity, 'velocity', 1, 127)
        if type(self.instrument) is not str or self.instrument not in PRESETS:
            raise SynthesisError('unknown instrument')
        number(self.pan, 'pan', -1, 1)
        number(self.bend_cents, 'bend_cents', -200, 200)
        number(self.vibrato_depth, 'vibrato_depth', 0, .04)
        number(self.vibrato_hz, 'vibrato_hz', .1, 12)
        if type(self.pitch_curve) is not tuple or len(self.pitch_curve) > MAX_PITCH_POINTS:
            raise SynthesisError('pitch_curve must be a bounded tuple')
        if any(type(point) is not PitchPoint for point in self.pitch_curve):
            raise SynthesisError('invalid pitch curve entry')
        if type(self.expression_curve) is not tuple or len(self.expression_curve) > MAX_EXPRESSION_POINTS:
            raise SynthesisError('expression_curve must be a bounded tuple')
        if any(type(point) is not ExpressionPoint for point in self.expression_curve):
            raise SynthesisError('invalid expression curve entry')
        if type(self.modulation) is not tuple:
            raise SynthesisError('modulation must be a tuple')
        if self.modulation:
            check_lfos(self.modulation, self.vibrato_depth)


@dataclass(frozen=True, slots=True)
class Settings:
    sample_rate: int = 48000
    channels: int = 2
    polyphony: int = 16
    master_gain: float = .9
    concert_a: float = 440.
    seed: int = 0
    steal_ms: float = 5.
    gain_mode: str = "fixed"
    bandlimit_mode: str = "conservative"

    def __post_init__(self):
        if type(self.sample_rate) is not int or self.sample_rate not in RATES:
            raise SynthesisError(f'sample_rate must be one of {RATES}')
        integer(self.channels, 'channels', 1, 2)
        integer(self.polyphony, 'polyphony', 1, 64)
        integer(self.seed, 'seed', 0, 2**32-1)
        number(self.master_gain, 'master_gain', 0, 1)
        number(self.concert_a, 'concert_a', 400, 480)
        number(self.steal_ms, 'steal_ms', 1, 20)
        if type(self.gain_mode) is not str or self.gain_mode not in ('fixed', 'score'):
            raise SynthesisError('gain_mode must be fixed or score')
        if type(self.bandlimit_mode) is not str or self.bandlimit_mode not in ('conservative', 'adaptive'):
            raise SynthesisError('bandlimit_mode must be conservative or adaptive')


@dataclass(frozen=True, slots=True)
class DelayBus:
    """One shared, independent-channel feedback delay after the dry mix."""

    frames: int
    wet: float = .25
    feedback: float = .25

    def __post_init__(self):
        integer(self.frames, 'delay bus frames', 1, max(RATES))
        number(self.wet, 'delay bus wet', 0., 1.)
        number(self.feedback, 'delay bus feedback', -.95, .95)

    def _parameters(self, rate):
        if self.frames > rate:
            raise SynthesisError('delay bus offset exceeds one second')
        decay = abs(self.feedback)
        dry = 1. - self.wet
        # DC/triangle-inequality bound for either sign of feedback. Positive
        # slack covers separately rounded recurrence and wet/dry operations.
        scale = (dry + self.wet / (1. - decay)) * (1. + 1e-12)
        dry, wet = dry / scale, self.wet / scale
        # Beyond k whole delays of silence, the worst omitted wet sample
        # cannot exceed wet * |feedback|**k/(1-|feedback|) at unit input.
        tail = self.frames
        residual = wet * decay / (1. - decay)
        while residual > 1e-4:
            tail += self.frames
            if tail > 8 * rate:
                raise SynthesisError('delay bus tail exceeds eight seconds at -80 dBFS')
            residual *= decay
        return dry, wet, tail


def _smooth(x):
    x = np.clip(x, 0., 1.)
    return x*x*(3.-2.*x)


def held_envelope(age, attack, decay, sustain):
    """Endpoint-exact cubic ADS, defined on integer frame ages."""
    age = np.asarray(age, dtype=np.float64)
    down = 1. - (1.-sustain)*_smooth((age-attack)/decay) if decay else np.where(age >= attack, sustain, 1.)
    return np.where(age < attack, _smooth(age/attack), down) if attack else down


def envelope_values(age, gate, attack, decay, sustain, release):
    """Envelope for monotonically increasing frame ages (renderer clock)."""
    age = np.asarray(age, dtype=np.float64)
    # Avoid calculating inactive envelope stages on every sample. These
    # branches preserve exactly the same endpoint formula.
    if age.size == 0:
        return age
    if age.flat[-1] < gate:
        if age.flat[0] >= attack+decay:
            return np.full_like(age, sustain)
        return held_envelope(age, attack, decay, sustain)
    if not release:
        return np.where(age < gate, held_envelope(age, attack, decay, sustain), 0.)
    level = float(held_envelope(gate, attack, decay, sustain))
    tail = level * (1.-_smooth((age-gate)/release))
    if age.flat[0] >= gate:
        return tail
    return np.where(age < gate, held_envelope(age, attack, decay, sustain), tail)


def _voice_seed(seed, index):
    # Fixed 32-bit integer mixer; independent of Python hash randomization.
    x = (seed ^ ((index+1)*0x9E3779B9)) & 0xffffffff
    x = ((x ^ (x >> 16))*0x85EBCA6B) & 0xffffffff
    x = ((x ^ (x >> 13))*0xC2B2AE35) & 0xffffffff
    return x ^ (x >> 16)


def _seed_phase(seed, index):
    return TAU*(_voice_seed(seed, index)/2**32)


@dataclass(slots=True)
class _Voice:
    note: Note
    index: int
    rate: int
    frequency: float
    phase: float
    partials: tuple[tuple[int, float, float], ...]  # k, amplitude, decay/sec
    attack: int
    decay: int
    release: int
    sustain: float
    left: float
    right: float
    end: int
    trajectory: PitchTrajectory | None = None
    expression: ExpressionTrajectory | None = None
    adaptive: bool = False
    vibrato_margin: float = 0.
    stolen_at: int | None = None
    stolen_end: int | None = None
    # None identifies the legacy integer-harmonic recurrence; an empty
    # tuple identifies a fully pruned spectral voice (silence).
    spectrum: tuple[tuple[float, float, float, float], ...] | None = None
    filtering: SubtractiveFilter | None = None
    filter_envelope: tuple[int, int, float, int] | None = None

    string_controls: StringVoice | None = None
    string_delay: int = 0
    string_seed: int = 0
    string_state: _StringFeedback | None = None
    modulation: VoiceModulation | None = None
    staged_shape: SampleEnvelope | None = None
    staged_state: ScheduledEnvelope | None = None
    fm_shape: SampleEnvelope | None = None
    fm_state: ScheduledEnvelope | None = None
    fm_index_range: tuple[float, float] = (0., 0.)
    fm_bands: tuple[tuple[int, float, float, float], ...] = ()

    @property
    def finish(self):
        return self.end if self.stolen_end is None else min(self.end, self.stolen_end)

    @property
    def direct_partials(self):
        return bool(self.partials and self.partials[-1][0] > 4*len(self.partials))

    @property
    def amplitude_bound(self):
        if self.string_controls is not None:
            return (self.note.velocity/127.)**1.25
        if self.fm_shape is not None:
            return (self.note.velocity/127.)**1.25 if self.fm_bands else 0.
        if self.spectrum is None:
            return math.fsum(abs(a) for _, a, _ in self.partials)
        return math.fsum(abs(a) for _, a, _, _ in self.spectrum)

    @property
    def start_work(self):
        if self.string_controls is None:
            return 0
        return (self.string_controls.excitation_smoothing + 8) * self.string_delay

    @property
    def work_per_frame(self):
        # Account for oscillator recurrence, amplitude/damping operations and
        # bounded automation lookup. Conservative units, not measured CPU cycles.
        modulation_cost = 0 if self.modulation is None else self.modulation.work_per_frame
        staged_cost = 12 if self.staged_shape is not None else 0
        if self.string_controls is not None:
            return 16 + (7 if self.expression is not None else 0) + modulation_cost
        if self.fm_shape is not None:
            count = len(self.fm_bands)
            oscillator = 16*count + 32 if count else 1
        elif self.spectrum is not None:
            count = len(self.spectrum)
            if not count:
                return 1
            # Independent ratio, modulo, sine, coefficient, possible decay.
            oscillator = 8 * count
        else:
            count = len(self.partials)
            if not count:
                return 1 + staged_cost + modulation_cost
            oscillator = count*4 if self.direct_partials else self.partials[-1][0]
        return (max(oscillator, count) +
                (8 if self.trajectory is not None else 0) +
                (7 if self.expression is not None else 0) +
                (4 * count if self.adaptive else 0) +
                (self.filtering.work_per_frame if self.filtering is not None else 0) +
                modulation_cost + staged_cost)

    def values(self, clock, *, prepare_filter=False):
        if self.string_controls is not None:
            # Allocate on rendering an admitted onset, not while compiling the
            # score. Finished or stolen-out voices must not retain their delay
            # ring through _pending, which deliberately retains the metadata.
            if self.string_state is None:
                self.string_state = _StringFeedback(
                    self.string_delay, self.string_controls, self.string_seed)
            y = self.string_state.render(clock.size)
            if clock[-1] + 1 == self.finish:
                self.string_state = None
            y *= self.amplitude_bound
            return self._shape(y, clock-self.note.start, self.note.stop-self.note.start, clock)
        if (self.fm_shape is not None and not self.fm_bands) or self.spectrum == () or (self.filtering is not None and not self.partials):
            return np.zeros_like(clock)
        n = clock - self.note.start
        t = n / self.rate
        # Integral of sinusoidal instantaneous frequency. Absolute age avoids
        # cumulative rounding drift and gives identical phase for any block split.
        instantaneous_ratio = None
        if self.trajectory is None:
            cycles = self.frequency*t
        elif self.adaptive:
            integral, instantaneous_ratio = self.trajectory.integrated_and_instantaneous(n)
            cycles = self.frequency/self.rate*integral
        else:
            cycles = self.frequency/self.rate*self.trajectory.integrated_frames(n)
        if self.note.vibrato_depth:
            w = TAU*self.note.vibrato_hz
            cycles = cycles + self.frequency*self.note.vibrato_depth/w * (
                math.cos(self.phase)-np.cos(w*t+self.phase))
        pitch_lfo = self.modulation if self.modulation is not None and self.modulation.pitch else None
        if pitch_lfo is not None:
            cycles = cycles + self.frequency*pitch_lfo.pitch_integral(t)
        phase = TAU*np.remainder(cycles, 1.) if self.spectrum is None and self.fm_shape is None else None
        y = np.zeros_like(t)
        # When adaptive, fade harmonic gain continuously against the *actual*
        # instantaneous frequency. No phase reset or discontinuous harmonic
        # insertion. A 7%-of-sample-rate transition is deliberately wider
        # than the pitch trajectory's 5-ms minimum segment.
        current_hz = None
        if self.adaptive and (self.partials or self.spectrum or self.fm_bands):
            ratio = instantaneous_ratio if instantaneous_ratio is not None else 1.0
            modulation = (self.note.vibrato_depth*np.sin(TAU*self.note.vibrato_hz*t+self.phase)
                          if self.note.vibrato_depth else 0.0)
            if pitch_lfo is not None:
                modulation = modulation + pitch_lfo.pitch_offset(t)
            current_hz = self.frequency*(ratio + modulation)
        # Most partials are below the taper band for the *entire* block.
        # Use a single min/max reduction per voice rather than running NumPy
        # clip and smoothstep on every partial in those common cases.
        if current_hz is not None:
            min_hz = float(np.min(current_hz))
            max_hz = float(np.max(current_hz))
            lower_hz = .38*self.rate
            upper_hz = .45*self.rate
        def partial_scale(order):
            if current_hz is None:
                return 1.
            if order*max_hz+self.vibrato_margin <= lower_hz:
                return 1.
            if order*min_hz+self.vibrato_margin >= upper_hz:
                return 0.
            normalized = (order*current_hz + self.vibrato_margin)/self.rate
            a = np.clip((normalized-.38)/.07,0.,1.)
            return 1. - a*a*(3.-2.*a)
        if self.fm_shape is not None:
            if self.fm_state is None:
                self.fm_state = ScheduledEnvelope(self.fm_shape, self.note.stop-self.note.start)
            levels = np.array(self.fm_state.render(int(n[0]), n.size), dtype=np.float64)
            if clock[-1] + 1 == self.finish:
                self.fm_state = None
            base, span = self.fm_index_range
            interpolate = weight_columns(base + span*levels)
            for order, ratio, coefficient, offset in self.fm_bands:
                scale = partial_scale(ratio)
                if isinstance(scale, float) and scale == 0.:
                    continue
                term = (coefficient * interpolate(order)
                        * np.sin(TAU*np.remainder(ratio*cycles + offset, 1.)))
                if not (isinstance(scale, float) and scale == 1.):
                    term *= scale
                y += term
        elif self.spectrum is not None:
            for ratio, coefficient, offset, damping in self.spectrum:
                scale = partial_scale(ratio)
                if isinstance(scale, float) and scale == 0.:
                    continue
                # Wrap *after* applying the ratio. Wrapping the fundamental
                # first would reset a noninteger partial at every base cycle.
                term = coefficient*np.sin(TAU*np.remainder(ratio*cycles + offset, 1.))
                if not (isinstance(scale, float) and scale == 1.):
                    term *= scale
                if damping:
                    term *= np.exp(-damping*t)
                y += term
        elif self.partials and self.direct_partials:
            # Sparse spectra: avoid traversing absent harmonic orders.
            for k, coefficient, damping in self.partials:
                scale = partial_scale(k) if self.adaptive else 1.
                if isinstance(scale, float) and scale == 0.:
                    continue
                term = coefficient*np.sin(k*phase)
                if not (isinstance(scale, float) and scale == 1.):
                    term *= scale
                if damping:
                    term *= np.exp(-damping*t)
                y += term
        elif self.partials:
            # Sine recurrence reuses two vector transcendental evaluations
            # instead of one sine per partial. Each block starts from phase,
            # so the recurrence never accumulates error across time.
            previous = np.zeros_like(phase)
            current = np.sin(phase)
            twice_cos = 2.*np.cos(phase) if self.partials[-1][0]>1 else None
            order = 1
            for k, coefficient, damping in self.partials:
                while order < k:
                    previous, current = current, twice_cos*current-previous
                    order += 1
                scale = partial_scale(k) if self.adaptive else 1.
                if isinstance(scale, float) and scale == 0.:
                    continue
                term = coefficient*current
                if not (isinstance(scale, float) and scale == 1.):
                    term *= scale
                if damping:
                    term *= np.exp(-damping*t)
                y += term
        gate = self.note.stop-self.note.start
        if self.filtering is not None:
            morph = (envelope_values(n, gate, *self.filter_envelope)
                     if self.filter_envelope is not None else None)
            if prepare_filter:
                return self.filtering, y, int(n[0]), morph
            y = self.filtering.process(y, int(n[0]), morph)
        return self._shape(y, n, gate, clock)

    def _shape(self, y, n, gate, clock):
        if self.staged_shape is None:
            y *= envelope_values(n, gate, self.attack, self.decay, self.sustain, self.release)
        else:
            if self.staged_state is None:
                # Only an admitted voice allocates mutable state; each
                # repeated pitch keeps its own note lifetime and gate.
                self.staged_state = ScheduledEnvelope(self.staged_shape, gate)
            y *= self.staged_state.render(int(n[0]), n.size)
            if clock[-1] + 1 == self.finish:
                self.staged_state = None
        if self.expression is not None:
            y *= self.expression.evaluate(n)
        if self.modulation is not None and self.modulation.gain:
            y *= self.modulation.gain_at(n/self.rate)
        if self.stolen_at is not None:
            y *= 1.-_smooth((clock-self.stolen_at)/(self.stolen_end-self.stolen_at))
        return y


def _compile_spectrum(timbre, velocity, cut):
    velocity_gain = velocity**1.25
    if type(timbre) is SpectrumTimbre:
        norm = math.fsum(abs(partial.amplitude) for partial in timbre.partials)
        # Normalize by the original bank, not gliding frequency-dependent
        # survivors, to avoid surprising gain jumps or register changes.
        candidates = (
            (partial.ratio, partial.amplitude / norm, partial.phase, partial.damping)
            for partial in timbre.partials
        )
    else:
        depth = timbre.index * (1. - timbre.velocity_index*(1. - velocity))
        candidates = (
            (ratio, amplitude, phase, 0.)
            for ratio, amplitude, phase in phase_sidebands(
                depth, timbre.carrier_ratio, timbre.modulator_ratio,
                timbre.carrier_phase, timbre.modulator_phase,
            )
        )
    result = []
    for ratio, amplitude, phase, damping in candidates:
        coefficient = amplitude * cut(ratio) * velocity_gain
        if coefficient:
            result.append((ratio, coefficient, phase, damping))
    return tuple(result)


def _compile(note, index, settings, timbre, envelope=None):
    if envelope is not None and type(timbre) is not Timbre:
        raise SynthesisError(f'note {note.identity}: staged envelope supports additive voices only')
    staged_shape = envelope.compile(settings.sample_rate) if envelope is not None else None
    f = note_frequency(note.key, note.bend_cents, settings.concert_a)
    modulation = VoiceModulation.compile(note.modulation, settings.sample_rate) if note.modulation else None
    if type(timbre) is PluckedStringTimbre and (
            note.pitch_curve or note.vibrato_depth or (modulation is not None and modulation.pitch)):
        raise SynthesisError(f'note {note.identity}: fixed-delay string does not support dynamic pitch')
    # Conservative static cutoff for the entire vibrato trajectory, with a
    # smooth transition from 0.38 Fs to 0.45 Fs and extra FM sideband margin.
    trajectory = PitchTrajectory.compile(note.pitch_curve, settings.sample_rate, note.stop-note.start) if note.pitch_curve else None
    depth = note.vibrato_depth
    if modulation is not None:
        depth += modulation.pitch_depth
    if trajectory is None:
        highest = f*(1.+depth)
    else:
        highest = f*(trajectory.maximum+depth)
    if highest >= .45*settings.sample_rate:
        raise SynthesisError(f'note {note.identity}: fundamental exceeds supported band')
    expression = (ExpressionTrajectory.compile(note.expression_curve,settings.sample_rate,note.stop-note.start)
                  if note.expression_curve else None)
    velocity = note.velocity/127.
    partials = []
    # Conservative mode uses a fixed high-water cutoff. Adaptive mode uses
    # the minimum pitch to decide whether a partial can *ever* be audible,
    # then applies a continuously varying taper at render time.
    lowest = f*((trajectory.minimum if trajectory is not None else 1.) - depth)
    margin = 8*note.vibrato_hz if note.vibrato_depth else 0.
    if modulation is not None:
        margin += modulation.pitch_margin_hz
    def cutoff(ratio):
        worst = ratio*(lowest if settings.bandlimit_mode == 'adaptive' else highest) + margin
        u = max(0., min(1., (worst/settings.sample_rate-.38)/.07))
        taper = 1.-u*u*(3.-2.*u)
        if settings.bandlimit_mode == 'adaptive':
            taper = 1. if taper else 0.
        return taper
    filtering = None
    filter_envelope = None
    string = {}
    dynamic_fm = {}
    if type(timbre) is FMTimbre and timbre.operator_envelope is not None and timbre.index:
        operator = timbre.operator_envelope
        if operator.floor != 1.:
            shape = operator.shape.compile(settings.sample_rate)
            if note.stop-note.start + shape.release > MAX_SECONDS*settings.sample_rate:
                raise SynthesisError(f'note {note.identity}: FM operator envelope exceeds the sample clock')
            depth = timbre.index * (1. - timbre.velocity_index*(1. - velocity))
            margin += operator.taper_margin_hz
            bands = dynamic_bands(timbre, cutoff, velocity**1.25)
            dynamic_fm = dict(fm_shape=shape, fm_bands=bands,
                              fm_index_range=(operator.floor*depth, (1.-operator.floor)*depth))
    if type(timbre) is PluckedStringTimbre:
        controls = timbre._feedback_controls()
        delay = round(settings.sample_rate/f - (1. - controls.brightness)/2.)
        if not MIN_STRING_DELAY <= delay <= MAX_STRING_DELAY:
            raise SynthesisError(f'note {note.identity}: string outside stable feedback loop range')
        string = dict(string_controls=controls, string_delay=delay,
                      string_seed=_voice_seed(settings.seed, index))
        spectrum = None
    elif type(timbre) is Timbre:
        norm = sum(abs(x) for x in timbre.amplitudes)
        for k, a in enumerate(timbre.amplitudes, 1):
            coefficient = a/norm * cutoff(k) * velocity**1.25 * math.exp(-timbre.brightness*(1.-velocity)*(k-1)/4)
            if coefficient:
                partials.append((k, coefficient, timbre.damping*k**timbre.damping_power))
        spectrum = None
    elif type(timbre) is SubtractiveTimbre:
        # Fourier weights and the ordinary harmonic path avoid introducing
        # a discontinuous, aliasing oscillator ahead of the causal filter.
        amplitudes = tuple(_harmonic_amplitude(timbre.waveform, k) for k in range(1, timbre.harmonics+1))
        norm = math.fsum(abs(a) for a in amplitudes)
        for k, amplitude in enumerate(amplitudes, 1):
            coefficient = amplitude/norm * cutoff(k) * velocity**1.25
            if coefficient:
                partials.append((k, coefficient, 0.))
        spectrum = None
        tracking = (f/440.)**timbre.key_tracking
        def tracked(hz):
            return min(.42*settings.sample_rate, max(40., hz*tracking))
        bright = None if timbre.bright_cutoff_hz is None else tracked(timbre.bright_cutoff_hz)
        filtering = SubtractiveFilter(settings.sample_rate, tracked(timbre.cutoff_hz), bright, timbre.q)
        if filtering.bright is not None:
            attack, decay, release = timbre.filter_envelope.frames(settings.sample_rate)
            filter_envelope = (attack, decay, timbre.filter_envelope.sustain, release)
    elif dynamic_fm:
        spectrum = None
    else:
        spectrum = _compile_spectrum(timbre, velocity, cutoff)
    a, d, r = timbre.envelope.frames(settings.sample_rate)
    if staged_shape is not None:
        r = staged_shape.release
    theta = (note.pan+1)*math.pi/4
    return _Voice(note, index, settings.sample_rate, f, _seed_phase(settings.seed,index),
                  tuple(partials), a, d, r, timbre.envelope.sustain,
                  math.cos(theta), math.sin(theta), note.stop+r, trajectory, expression,
                  settings.bandlimit_mode == 'adaptive', margin, spectrum=spectrum,
                  filtering=filtering, filter_envelope=filter_envelope,
                  modulation=modulation, staged_shape=staged_shape, **string, **dynamic_fm)


@dataclass(slots=True)
class Statistics:
    started: int = 0
    stolen: int = 0
    dropped: int = 0
    peak_active: int = 0
    peak_tails: int = 0
    peak: float = 0.
    sum_squares: float = 0.
    clipping: int = 0
    samples: int = 0

    def summary(self):
        return {**{k: getattr(self,k) for k in ('started','stolen','dropped','peak_active','peak_tails','peak','clipping','samples')},
                'rms': math.sqrt(self.sum_squares/self.samples) if self.samples else 0.}


def _score_gain(voices, settings):
    """Conservative static per-channel amplitude bound over nominal lifetimes.

    Stolen voices cannot outlive their nominal end and dropped voices only
    reduce the sum. Sweep all score intervals (including release) and use
    the tighter of that bound and the existing 2P absolute bound. No limiter,
    lookahead audio rendering or time-varying gain is involved.
    """
    events = []
    for v in voices:
        amplitude = v.amplitude_bound
        bounds = (amplitude,) if settings.channels == 1 else (amplitude*v.left, amplitude*v.right)
        events.append((v.note.start, 1, bounds))
        events.append((v.end, -1, bounds))
    # End before start at identical frames: nominal intervals are half-open.
    current = [0.0]*settings.channels
    peak = 0.0
    for _, sign, bounds in sorted(events, key=lambda x: (x[0], x[1])):
        for c, value in enumerate(bounds):
            current[c] += sign*value
            peak = max(peak, current[c])
    # Positive slack covers accumulated binary64 rounding in the sweep and
    # mixer (at most 8192 events). Do not amplify past unity master gain.
    denominator = min(2*settings.polyphony, max(1.0, peak + 1e-10))
    return settings.master_gain/denominator


class PolyphonicRenderer:
    """One-shot stateful renderer. All timing is in output frames.

    Notes are explicit paired on/off events. At equal start frames, input
    order wins; expired voices are removed before new onsets. A release-stage
    voice is stolen before a held voice, then oldest onset / input index.
    At most P active and P fading voices; if the latter pool is full, new
    notes are rejected (counted), never silently truncate an existing fade.
    """
    def __init__(self, notes, settings=Settings(), *, duration_frames=None, timbres=None,
                 delay_bus=None, voice_envelopes=None):
        if type(settings) is not Settings:
            raise SynthesisError('expected Settings')
        if not isinstance(notes, (tuple,list)) or len(notes)>MAX_NOTES:
            raise SynthesisError('notes must be a bounded list or tuple')
        if any(type(n) is not Note for n in notes):
            raise SynthesisError('expected Note entries')
        identities = {n.identity for n in notes}
        if len(identities) != len(notes):
            raise SynthesisError('duplicate note identity')
        if voice_envelopes is not None and (type(voice_envelopes) is not dict or any(
                type(key) is not str or key not in identities or type(shape) is not EnvelopeSpec
                for key, shape in voice_envelopes.items())):
            raise SynthesisError('voice_envelopes must map existing note identities to EnvelopeSpec')
        envelope_bank = {} if voice_envelopes is None else voice_envelopes
        bank = dict(PRESETS)
        if timbres is not None:
            if type(timbres) is not dict or any(
                k not in bank or type(v) not in (Timbre, FMTimbre, SpectrumTimbre, SubtractiveTimbre, PluckedStringTimbre)
                for k, v in timbres.items()
            ):
                raise SynthesisError('custom timbres must replace known presets')
            bank.update(timbres)
        self.settings = settings
        self._pending = sorted((_compile(n,i,settings,bank[n.instrument],envelope_bank.get(n.identity))
                                for i,n in enumerate(notes)), key=lambda v:(v.note.start,v.index))
        required = max((v.end for v in self._pending), default=0)
        self.frames = required if duration_frames is None else integer(duration_frames,'duration_frames',0,MAX_SECONDS*settings.sample_rate)
        if not required <= self.frames <= MAX_SECONDS*settings.sample_rate:
            raise SynthesisError('duration must include every release and fit the duration budget')
        work = sum(v.start_work + (v.end-v.note.start)*v.work_per_frame
                   for v in self._pending)
        if work > MAX_WORK:
            raise SynthesisError('partial-frame work exceeds budget')
        self._delay = None
        if delay_bus is not None:
            if type(delay_bus) is not DelayBus:
                raise SynthesisError('expected DelayBus')
            if delay_bus.frames > settings.sample_rate:
                raise SynthesisError('delay bus offset exceeds one second')
            if delay_bus.wet and self.frames and self._pending:
                dry, wet, tail = delay_bus._parameters(settings.sample_rate)
                total = self.frames + tail
                if total > MAX_SECONDS * settings.sample_rate:
                    raise SynthesisError('delay bus tail exceeds score duration budget')
                # Same conservative per-frame cost as the existing mixer insert.
                if work + 8 * settings.channels * total > MAX_WORK:
                    raise SynthesisError('delay bus work exceeds budget')
                from .sample_mix_effects import DelayInsert, InsertProcessor
                config = DelayInsert(delay_bus.frames, dry, wet, delay_bus.feedback)
                self._delay = InsertProcessor(config, settings.channels, settings.sample_rate)
                self.frames = total
        self._has_filters = any(v.filtering is not None for v in self._pending)
        self._active = []
        self._tails = []
        self._cursor = 0
        self.position = 0
        self.stats = Statistics()
        self._fade = max(1,seconds_to_frames(settings.steal_ms/1000,settings.sample_rate))
        self._gain = settings.master_gain/(2*settings.polyphony)
        if settings.gain_mode == 'score':
            self._gain = _score_gain(self._pending, settings)

    @property
    def mix_gain(self):
        """Fixed score-wide gain; never changes between render blocks."""
        return self._gain

    def _dispatch(self):
        now = self.position
        self._active = [v for v in self._active if v.finish>now]
        self._tails = [v for v in self._tails if v.finish>now]
        while self._cursor < len(self._pending) and self._pending[self._cursor].note.start == now:
            v = self._pending[self._cursor]
            self._cursor += 1
            if len(self._active) == self.settings.polyphony:
                if len(self._tails) == self.settings.polyphony:
                    self.stats.dropped += 1
                    continue
                victim = min(self._active,key=lambda x:(x.note.stop>now,x.note.start,x.index))
                self._active.remove(victim)
                victim.stolen_at = now
                victim.stolen_end = now+self._fade
                self._tails.append(victim)
                self.stats.stolen += 1
            self._active.append(v)
            self.stats.started += 1
            self.stats.peak_active = max(self.stats.peak_active,len(self._active))
            self.stats.peak_tails = max(self.stats.peak_tails,len(self._tails))

    def render_block(self, frames):
        integer(frames,'block frames',1,MAX_BLOCK)
        stop = min(self.frames,self.position+frames)
        out = np.zeros((stop-self.position,self.settings.channels),dtype=np.float64)
        origin = self.position
        while self.position < stop:
            self._dispatch()
            end = stop
            if self._cursor < len(self._pending):
                end = min(end,self._pending[self._cursor].note.start)
            voices = sorted(self._active+self._tails,key=lambda v:v.index)
            if voices:
                end = min(end,*(v.finish for v in voices))
            filtered = None
            clock = None
            if (self._has_filters and 2*len(voices) >= MIN_BATCH_STAGES
                    and end-self.position >= MIN_BATCH_FRAMES):
                bank = [v for v in voices if v.filtering is not None and v.partials]
                stages = sum(1 + (v.filtering.bright is not None) for v in bank)
                if stages >= MIN_BATCH_STAGES:
                    end = min(end, self.position + MAX_BATCH_FRAMES)
                    clock = np.arange(self.position, end, dtype=np.float64)
                    try:
                        blocks = [v.values(clock, prepare_filter=True) for v in bank]
                    except MemoryError:
                        blocks = None
                    outputs = None if blocks is None else process_filter_batch(blocks)
                    if outputs is not None:
                        filtered = {v.index: y for v, y in zip(bank, outputs)}
            if clock is None:
                clock = np.arange(self.position,end,dtype=np.float64)
            dest = out[self.position-origin:end-origin]
            for voice in voices:
                y = None if filtered is None else filtered.get(voice.index)
                if y is None:
                    y = voice.values(clock)
                else:
                    y = voice._shape(y, clock - voice.note.start,
                                     voice.note.stop - voice.note.start, clock)
                y = y*self._gain
                if self.settings.channels == 1:
                    dest[:,0] += y
                else:
                    dest[:,0] += voice.left*y
                    dest[:,1] += voice.right*y
            self.position = end
        if out.size:
            if self._delay is not None:
                out = self._delay.process(out.T, origin).T
            self.stats.peak = max(self.stats.peak,float(np.max(np.abs(out))))
            self.stats.sum_squares += float(np.sum(out*out))
            self.stats.clipping += int(np.count_nonzero(np.abs(out)>1.))
            self.stats.samples += out.size
        return out

    def blocks(self, block_frames=4096) -> Iterator[np.ndarray]:
        integer(block_frames,'block frames',1,MAX_BLOCK)
        while self.position < self.frames:
            yield self.render_block(block_frames)
