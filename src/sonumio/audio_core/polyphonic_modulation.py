"""Bounded, phase-continuous per-note low-frequency modulation."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

MAX_VOICE_LFOS = 4
MAX_PITCH_DEPTH = .04


@dataclass(frozen=True, slots=True)
class VoiceLFO:
    """An explicit sine route; phase is in cycles, fade-in in seconds."""

    target: str
    frequency_hz: float
    depth: float
    phase_cycles: float = 0.
    fade_in: float = 0.

    def __post_init__(self):
        from .polyphonic_synthesis import SynthesisError, number
        if type(self.target) is not str or self.target not in ('pitch', 'gain'):
            raise SynthesisError('LFO target must be pitch or gain')
        number(self.frequency_hz, 'LFO frequency', .1, 12.)
        number(self.depth, 'LFO depth', 0., MAX_PITCH_DEPTH if self.target == 'pitch' else 1.)
        number(self.phase_cycles, 'LFO phase cycles', 0., 1.)
        number(self.fade_in, 'LFO fade in', 0., 10.)


def check_lfos(routes, legacy_depth):
    from .polyphonic_synthesis import SynthesisError
    if (type(routes) is not tuple or len(routes) > MAX_VOICE_LFOS
            or any(type(route) is not VoiceLFO for route in routes)):
        raise SynthesisError('modulation must be a tuple of at most four VoiceLFO routes')
    if math.fsum((legacy_depth, *(r.depth for r in routes if r.target == 'pitch'))) > MAX_PITCH_DEPTH:
        raise SynthesisError('combined pitch LFO and legacy vibrato depth exceeds 0.04')


@dataclass(frozen=True, slots=True)
class _Oscillator:
    omega: float
    phase: float
    depth: float
    ramp: float
    ramp_integral: float

    @classmethod
    def compile(cls, route, rate):
        omega = math.tau * route.frequency_hz
        phase = math.tau * (route.phase_cycles % 1.)
        ramp = math.floor(route.fade_in * rate + .5) / rate
        ramp_integral = 0.
        if ramp:
            x = omega*ramp
            ramp_integral = (
                math.sin(phase+x)-math.sin(phase)-x*math.cos(phase+x)
            ) / (omega*omega*ramp)
        return cls(omega, phase, route.depth, ramp, ramp_integral)

    def value(self, time):
        signal = np.sin((self.omega*time)+self.phase)
        return signal * np.minimum(time/self.ramp, 1.) if self.ramp else signal

    def integral(self, time):
        x = self.omega*time
        if not self.ramp:
            return (math.cos(self.phase)-np.cos(self.phase+x))/self.omega
        # Integrate the linear amplitude ramp analytically, then continue
        # the same phase from the exact fade boundary without a state reset.
        boundary = self.omega*self.ramp
        active = np.minimum(x,boundary)
        inside = (np.sin(self.phase+active)-math.sin(self.phase)
                  -active*np.cos(self.phase+active))/(self.omega*self.omega*self.ramp)
        outside = self.ramp_integral + (
            math.cos(self.phase+boundary)-np.cos(self.phase+x))/self.omega
        return np.where(time >= self.ramp, outside, inside)

    def attenuation(self, time):
        signal = .5 + .5*np.sin((self.omega*time)+self.phase)
        if self.ramp:
            signal *= np.minimum(time/self.ramp, 1.)
        return 1. - self.depth*signal


@dataclass(frozen=True, slots=True)
class VoiceModulation:
    pitch: tuple[_Oscillator, ...]
    gain: tuple[_Oscillator, ...]
    pitch_depth: float
    pitch_margin_hz: float

    @classmethod
    def compile(cls, routes, rate):
        live = tuple(route for route in routes if route.depth)
        if not live:
            return None
        pitch = tuple(r for r in live if r.target == 'pitch')
        gain = tuple(r for r in live if r.target == 'gain')
        return cls(tuple(_Oscillator.compile(r,rate) for r in pitch),
                   tuple(_Oscillator.compile(r,rate) for r in gain),
                   math.fsum(r.depth for r in pitch),
                   8.*math.fsum(r.frequency_hz for r in pitch))

    @property
    def work_per_frame(self):
        # Conservative planning units for separate trig and envelope arrays.
        return 24*len(self.pitch) + 10*len(self.gain)

    def pitch_integral(self, time):
        out = np.zeros_like(time)
        for oscillator in self.pitch:
            out += oscillator.depth*oscillator.integral(time)
        return out

    def pitch_offset(self, time):
        out = np.zeros_like(time)
        for oscillator in self.pitch:
            out += oscillator.depth*oscillator.value(time)
        return out

    def gain_at(self, time):
        out = np.ones_like(time)
        for oscillator in self.gain:
            out *= oscillator.attenuation(time)
        return out
