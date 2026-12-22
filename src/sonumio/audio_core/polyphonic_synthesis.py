"""Bounded offline additive instrument rendering; no samples or learned weights."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterator

import numpy as np

from .polyphonic_pitch import PitchPoint, PitchTrajectory, MAX_PITCH_POINTS
from .polyphonic_expression import ExpressionPoint, ExpressionTrajectory, MAX_EXPRESSION_POINTS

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


# Synthetic modal profiles, not measured acoustic instrument replicas.
PRESETS = {
    'keys': Timbre((1., .34, .20, .09, .055, .03, .014, .008), .38, .8, .65,
                   Envelope(.006, .25, .66, .18)),
    'pluck': Timbre(tuple(math.sin(math.pi * k * .23) / k for k in range(1, 17)),
                    2.6, .85, .7, Envelope(.003, .24, .45, .14)),
    'pad': Timbre((1., .28, .12, .22, .055, .10, .025, .04, .012, .015),
                  0., 1., .35, Envelope(.28, .35, .84, .55)),
    'sine': Timbre((1.,), 0., 0., 0., Envelope(.01, 0., 1., .10)),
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


def _seed_phase(seed, index):
    # Fixed 32-bit integer mixer; independent of Python hash randomization.
    x = (seed ^ ((index+1)*0x9E3779B9)) & 0xffffffff
    x = ((x ^ (x >> 16))*0x85EBCA6B) & 0xffffffff
    x = ((x ^ (x >> 13))*0xC2B2AE35) & 0xffffffff
    return TAU*((x ^ (x >> 16))/2**32)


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

    @property
    def finish(self):
        return self.end if self.stolen_end is None else min(self.end, self.stolen_end)

    @property
    def direct_partials(self):
        return bool(self.partials and self.partials[-1][0] > 4*len(self.partials))

    @property
    def work_per_frame(self):
        # Account for oscillator recurrence, amplitude/damping operations and
        # bounded automation lookup. Conservative units, not measured CPU cycles.
        if not self.partials:
            return 1
        oscillator = len(self.partials)*4 if self.direct_partials else self.partials[-1][0]
        return (max(oscillator, len(self.partials)) +
                (8 if self.trajectory is not None else 0) +
                (7 if self.expression is not None else 0) +
                (4 * len(self.partials) if self.adaptive else 0))

    def values(self, clock):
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
        phase = TAU*np.remainder(cycles, 1.)
        y = np.zeros_like(t)
        # When adaptive, fade harmonic gain continuously against the *actual*
        # instantaneous frequency. No phase reset or discontinuous harmonic
        # insertion. A 7%-of-sample-rate transition is deliberately wider
        # than the pitch trajectory's 5-ms minimum segment.
        current_hz = None
        if self.adaptive and self.partials:
            ratio = instantaneous_ratio if instantaneous_ratio is not None else 1.0
            modulation = (self.note.vibrato_depth*np.sin(TAU*self.note.vibrato_hz*t+self.phase)
                          if self.note.vibrato_depth else 0.0)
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
        if self.partials and self.direct_partials:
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
        y *= envelope_values(n, self.note.stop-self.note.start, self.attack,
                             self.decay, self.sustain, self.release)
        if self.expression is not None:
            y *= self.expression.evaluate(n)
        if self.stolen_at is not None:
            y *= 1.-_smooth((clock-self.stolen_at)/(self.stolen_end-self.stolen_at))
        return y


def _compile(note, index, settings, timbre):
    f = note_frequency(note.key, note.bend_cents, settings.concert_a)
    # Conservative static cutoff for the entire vibrato trajectory, with a
    # smooth transition from 0.38 Fs to 0.45 Fs and extra FM sideband margin.
    trajectory = PitchTrajectory.compile(note.pitch_curve, settings.sample_rate, note.stop-note.start) if note.pitch_curve else None
    if trajectory is None:
        highest = f*(1.+note.vibrato_depth)
    else:
        highest = f*(trajectory.maximum+note.vibrato_depth)
    if highest >= .45*settings.sample_rate:
        raise SynthesisError(f'note {note.identity}: fundamental exceeds supported band')
    expression = (ExpressionTrajectory.compile(note.expression_curve,settings.sample_rate,note.stop-note.start)
                  if note.expression_curve else None)
    velocity = note.velocity/127.
    norm = sum(abs(x) for x in timbre.amplitudes)
    partials = []
    # Conservative mode uses a fixed high-water cutoff. Adaptive mode uses
    # the minimum pitch to decide whether a partial can *ever* be audible,
    # then applies a continuously varying taper at render time.
    lowest = f*((trajectory.minimum if trajectory is not None else 1.) - note.vibrato_depth)
    margin = 8*note.vibrato_hz if note.vibrato_depth else 0.
    for k, a in enumerate(timbre.amplitudes, 1):
        worst = k*(lowest if settings.bandlimit_mode == 'adaptive' else highest) + margin
        u = max(0., min(1., (worst/settings.sample_rate-.38)/.07))
        taper = 1.-u*u*(3.-2.*u)
        if settings.bandlimit_mode == 'adaptive':
            taper = 1. if taper else 0.
        coefficient = a/norm * taper * velocity**1.25 * math.exp(-timbre.brightness*(1.-velocity)*(k-1)/4)
        if coefficient:
            partials.append((k, coefficient, timbre.damping*k**timbre.damping_power))
    a, d, r = timbre.envelope.frames(settings.sample_rate)
    theta = (note.pan+1)*math.pi/4
    return _Voice(note, index, settings.sample_rate, f, _seed_phase(settings.seed,index),
                  tuple(partials), a, d, r, timbre.envelope.sustain,
                  math.cos(theta), math.sin(theta), note.stop+r, trajectory, expression,
                  settings.bandlimit_mode == 'adaptive', margin)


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
        amplitude = math.fsum(abs(a) for _, a, _ in v.partials)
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
    def __init__(self, notes, settings=Settings(), *, duration_frames=None, timbres=None):
        if type(settings) is not Settings:
            raise SynthesisError('expected Settings')
        if not isinstance(notes, (tuple,list)) or len(notes)>MAX_NOTES:
            raise SynthesisError('notes must be a bounded list or tuple')
        if any(type(n) is not Note for n in notes):
            raise SynthesisError('expected Note entries')
        if len({n.identity for n in notes}) != len(notes):
            raise SynthesisError('duplicate note identity')
        bank = dict(PRESETS)
        if timbres is not None:
            if type(timbres) is not dict or any(k not in bank or type(v) is not Timbre for k,v in timbres.items()):
                raise SynthesisError('custom timbres must replace known presets')
            bank.update(timbres)
        self.settings = settings
        self._pending = sorted((_compile(n,i,settings,bank[n.instrument]) for i,n in enumerate(notes)),
                               key=lambda v:(v.note.start,v.index))
        required = max((v.end for v in self._pending), default=0)
        self.frames = required if duration_frames is None else integer(duration_frames,'duration_frames',0,MAX_SECONDS*settings.sample_rate)
        if not required <= self.frames <= MAX_SECONDS*settings.sample_rate:
            raise SynthesisError('duration must include every release and fit the duration budget')
        work = sum((v.end-v.note.start)*v.work_per_frame for v in self._pending)
        if work > MAX_WORK:
            raise SynthesisError('partial-frame work exceeds budget')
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
            clock = np.arange(self.position,end,dtype=np.float64)
            dest = out[self.position-origin:end-origin]
            for voice in voices:
                y = voice.values(clock)*self._gain
                if self.settings.channels == 1:
                    dest[:,0] += y
                else:
                    dest[:,0] += voice.left*y
                    dest[:,1] += voice.right*y
            self.position = end
        if out.size:
            self.stats.peak = max(self.stats.peak,float(np.max(np.abs(out))))
            self.stats.sum_squares += float(np.sum(out*out))
            self.stats.clipping += int(np.count_nonzero(np.abs(out)>1.))
            self.stats.samples += out.size
        return out

    def blocks(self, block_frames=4096) -> Iterator[np.ndarray]:
        integer(block_frames,'block frames',1,MAX_BLOCK)
        while self.position < self.frames:
            yield self.render_block(block_frames)
