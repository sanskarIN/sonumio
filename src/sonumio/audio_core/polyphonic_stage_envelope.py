"""Independent bounded ADSHR control kernel on an integer sample clock.

This is intentionally standalone: it neither imports NumPy nor changes the
existing polyphonic renderer's default envelope.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import expm1, floor
from typing import Literal

RATES = (24000, 44100, 48000, 96000)
MAX_SECONDS = 120
MAX_STAGE_SECONDS = 10
MAX_BLOCK = 16_384
MAX_EVENTS_PER_BLOCK = 256
Curve = Literal["linear", "smooth", "exponential"]
EventKind = Literal["on", "off", "restart"]
_CURVES = ("linear", "smooth", "exponential")
_EXP_CURVE = 6.
_EXP_NORMALIZER = -expm1(-_EXP_CURVE)


class EnvelopeError(ValueError):
    """Invalid curve, timing, or batch contract."""


def _integer(value, label, high):
    if type(value) is not int or not 0 <= value <= high:
        raise EnvelopeError(f"{label} must be an integer in [0, {high}]")
    return value


def _number(value, label, high):
    if type(value) not in (int, float) or not 0 <= value <= high:
        raise EnvelopeError(f"{label} must be finite and in [0, {high}]")
    return float(value)


def _sample_rate(value):
    if type(value) is not int or value not in RATES:
        raise EnvelopeError(f"sample rate must be one of {RATES}")
    return value


def _curve(value, label):
    if type(value) is not str or value not in _CURVES:
        raise EnvelopeError(f"{label} must be linear, smooth, or exponential")


def _between(start, end, age, length, curve):
    if length == 0 or age >= length:
        return end
    if age == 0 or start == end:
        return start
    x = age / length
    if curve == "smooth":
        x = x*x*(3. - 2.*x)
    elif curve == "exponential":
        x = -expm1(-_EXP_CURVE*x)/_EXP_NORMALIZER
    # The explicit endpoint and bound also cover binary64 rounding
    # in the near-end portion of the smoothstep.
    y = start + (end-start)*x
    return max(min(start, end), min(max(start, end), y))


@dataclass(frozen=True, slots=True)
class EnvelopeSpec:
    """User controls in seconds. Sustain is an absolute 0..1 multiplier."""

    attack: float = .01
    hold: float = 0.
    decay: float = .10
    sustain: float = .7
    release: float = .20
    attack_curve: Curve = "linear"
    decay_curve: Curve = "exponential"
    release_curve: Curve = "exponential"

    def __post_init__(self):
        for name in ("attack", "hold", "decay", "release"):
            _number(getattr(self, name), name, MAX_STAGE_SECONDS)
        _number(self.sustain, "sustain", 1)
        for name in ("attack_curve", "decay_curve", "release_curve"):
            _curve(getattr(self, name), name)

    def compile(self, sample_rate: int) -> SampleEnvelope:
        """Quantize each duration once, nearest frame with half-up ties."""
        rate = _sample_rate(sample_rate)
        def frames(seconds):
            return floor(seconds*rate + .5)
        return SampleEnvelope(rate, frames(self.attack), frames(self.hold),
                              frames(self.decay), self.sustain, frames(self.release),
                              self.attack_curve, self.decay_curve, self.release_curve)


@dataclass(frozen=True, slots=True)
class SampleEnvelope:
    """Immutable validated envelope geometry, shareable by many voices."""

    sample_rate: int
    attack: int
    hold: int
    decay: int
    sustain: float
    release: int
    attack_curve: Curve = "linear"
    decay_curve: Curve = "exponential"
    release_curve: Curve = "exponential"

    def __post_init__(self):
        rate = _sample_rate(self.sample_rate)
        for name in ("attack", "hold", "decay", "release"):
            _integer(getattr(self, name), name, MAX_STAGE_SECONDS*rate)
        _number(self.sustain, "sustain", 1)
        for name in ("attack_curve", "decay_curve", "release_curve"):
            _curve(getattr(self, name), name)

    def new_voice(self, *, start_frame: int = 0) -> EnvelopeState:
        return EnvelopeState(self, start_frame=start_frame)


@dataclass(frozen=True, slots=True)
class EnvelopeEvent:
    """A gate action within a block, before sampling the frame at offset."""

    offset: int
    kind: EventKind

    def __post_init__(self):
        _integer(self.offset, "event offset", MAX_BLOCK)
        if type(self.kind) is not str or self.kind not in ("on", "off", "restart"):
            raise EnvelopeError("event kind must be on, off, or restart")


class EnvelopeState:
    """One voice's control state. Independent instances share only geometry.

    Gate-off starts from the exact level at that frame. Gate-on in "on"
    mode captures the current level; "restart" deliberately starts from
    zero. Configured zero-length stages transition immediately.
    """

    __slots__ = ("_shape", "_position", "_origin", "_entry", "_held", "_released")

    def __init__(self, shape: SampleEnvelope, *, start_frame: int = 0):
        if type(shape) is not SampleEnvelope:
            raise EnvelopeError("expected a SampleEnvelope")
        self._shape = shape
        self.reset(start_frame=start_frame)

    @property
    def position(self):
        return self._position

    @property
    def value(self):
        """Level at the next output frame, before a new gate event."""
        return self._level_at(self._position)

    @property
    def stage(self):
        """Label the state selected at the next output frame."""
        age = self._position-self._origin
        shape = self._shape
        if not self._held:
            return "release" if self._released and age < shape.release else "idle"
        if age < shape.attack:
            return "attack"
        if age < shape.attack + shape.hold:
            return "hold"
        if age < shape.attack + shape.hold + shape.decay:
            return "decay"
        return "sustain"

    def reset(self, *, start_frame: int = 0):
        maximum = MAX_SECONDS*self._shape.sample_rate
        frame = _integer(start_frame, "envelope start frame", maximum)
        self._position = self._origin = frame
        self._entry = 0.
        self._held = self._released = False

    def gate_on(self, *, restart: bool = False):
        if type(restart) is not bool:
            raise EnvelopeError("restart must be a boolean")
        start = 0. if restart else self.value
        self._origin, self._entry = self._position, start
        self._held, self._released = True, False

    def gate_off(self):
        if not self._held:
            return
        self._entry = self.value
        self._origin = self._position
        self._held = False
        self._released = self._entry > 0.

    def _level_at(self, frame):
        age = frame-self._origin
        shape = self._shape
        if not self._held:
            if self._released and age < shape.release:
                return _between(self._entry, 0., age, shape.release, shape.release_curve)
            return 0.
        if age < shape.attack:
            return _between(self._entry, 1., age, shape.attack, shape.attack_curve)
        age -= shape.attack
        if age < shape.hold:
            return 1.
        age -= shape.hold
        if age < shape.decay:
            return _between(1., shape.sustain, age, shape.decay, shape.decay_curve)
        return float(shape.sustain)

    def _append_to(self, buffer, stop):
        buffer.extend(self._level_at(frame) for frame in range(self._position, stop))
        self._position = stop

    def render(self, frames: int, events: tuple[EnvelopeEvent, ...] = ()) -> tuple[float, ...]:
        """Render an absolute-clock span; a valid event may occur at its end.

        Equal offsets execute in the supplied order. If using multiple
        blocks, assign each absolute event to exactly one block. Validate
        the whole batch before changing position, even for a zero-frame call.
        """
        frames = _integer(frames, "envelope block", MAX_BLOCK)
        start = self._position
        stop = start+frames
        if stop > MAX_SECONDS*self._shape.sample_rate:
            raise EnvelopeError("envelope block exceeds score duration")
        if type(events) is not tuple or len(events) > MAX_EVENTS_PER_BLOCK:
            raise EnvelopeError("events must be a bounded tuple")
        previous = 0
        for event in events:
            if type(event) is not EnvelopeEvent:
                raise EnvelopeError("expected EnvelopeEvent")
            if not previous <= event.offset <= frames:
                raise EnvelopeError("event offsets must be ordered and fit the block")
            previous = event.offset
        output = []
        for event in events:
            self._append_to(output, start+event.offset)
            if event.kind == "off":
                self.gate_off()
            else:
                self.gate_on(restart=event.kind == "restart")
        self._append_to(output, stop)
        return tuple(output)


class ScheduledEnvelope:
    """Advance one admitted voice against its immutable nominal gate frame.

    A render sequence starts at note age zero and is strictly contiguous.
    A planned key-up is applied once, including when the key-up lands
    exactly on an external block boundary. The caller may end advancement
    early when its steal fade expires.
    """
    __slots__ = ("_state", "_gate", "_gate_pending")

    def __init__(self, shape: SampleEnvelope, gate_frames: int):
        if type(shape) is not SampleEnvelope:
            raise EnvelopeError("expected a SampleEnvelope")
        gate = _integer(gate_frames, "voice gate", MAX_SECONDS*shape.sample_rate-shape.release)
        if not gate:
            raise EnvelopeError("voice gate must be positive")
        self._state = shape.new_voice()
        self._state.gate_on()
        self._gate = gate
        self._gate_pending = True

    @property
    def position(self):
        return self._state.position

    def render(self, age: int, frames: int) -> tuple[float, ...]:
        if type(age) is not int or age != self.position:
            raise EnvelopeError("voice envelope requires contiguous note ages")
        count = _integer(frames, "envelope block", MAX_BLOCK)
        release = self._gate_pending and age <= self._gate <= age+count
        events = (EnvelopeEvent(self._gate-age, "off"),) if release else ()
        result = self._state.render(count, events)
        if release:
            self._gate_pending = False
        return result
