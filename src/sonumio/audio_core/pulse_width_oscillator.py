"""Bounded, phase-continuous pulse-width modulation for offline synthesis."""
from __future__ import annotations

from array import array
from dataclasses import dataclass
from collections.abc import Sequence


MIN_DUTY = 0.02
MAX_DUTY = 0.98
MAX_FREQUENCY_RATIO = 0.30
MAX_BLOCK_FRAMES = 16384
_MAX_EDGE_FRACTION = 0.5


def _number(value: float, name: str, low: float, high: float) -> float:
    if type(value) not in (int, float) or not low <= value <= high:
        raise ValueError(f"{name} must be a finite number in [{low}, {high}]")
    return float(value)


def _unit_saw(phase: float, step: float) -> float:
    """Apply a quadratic PolyBLEP to one falling unit saw discontinuity."""
    raw = 2.0 * phase - 1.0
    if phase < step:
        t = phase / step
        return raw + (1.0 - t) ** 2
    if phase > 1.0 - step:
        t = (1.0 - phase) / step
        return raw - (1.0 - t) ** 2
    return raw


@dataclass(frozen=True, slots=True)
class PulseState:
    """State at the next sample; phase and duty are fractions of one cycle."""

    phase: float = 0.0
    duty: float = 0.5

    def __post_init__(self) -> None:
        value = _number(self.phase, "phase", 0.0, 1.0)
        if value == 1.0:
            raise ValueError("phase must be below one cycle")
        object.__setattr__(self, "phase", value)
        object.__setattr__(self, "duty", _number(self.duty, "duty", MIN_DUTY, MAX_DUTY))


class PulseWidthOscillator:
    """Generate a DC-centered pulse using two edge-corrected saws.

    Frequency and duty target may each be scalar or a per-frame sequence.
    Duty follows the target with a slew bound proportional to the cycle
    increment, so its moving edge cannot stop or reverse. The two PolyBLEP
    widths use their respective instantaneous forward velocities.
    """

    def __init__(self, sample_rate: int, *, state: PulseState = PulseState()) -> None:
        if type(sample_rate) is not int or not 8000 <= sample_rate <= 384000:
            raise ValueError("sample rate must be an integer within 8000..384000")
        if type(state) is not PulseState:
            raise ValueError("state must be a PulseState")
        self._sample_rate = sample_rate
        self._state = state

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def state(self) -> PulseState:
        return self._state

    def render(
        self,
        frames: int,
        frequency_hz: float | Sequence[float],
        duty_target: float | Sequence[float],
    ) -> array:
        """Return one double-precision sample per frame, with abs(sample) ≤ 1.

        Empty blocks are no-ops. A rejected block does not consume phase or
        change duty. A new instance with the same rate and state can resume
        exactly; the caller owns the separately scheduled control streams.
        """
        if type(frames) is not int or not 0 <= frames <= MAX_BLOCK_FRAMES:
            raise ValueError(f"frames must be an integer within 0..{MAX_BLOCK_FRAMES}")
        hz = _Control(frequency_hz, frames, "frequency", 1.0,
                      self.sample_rate * MAX_FREQUENCY_RATIO)
        target = _Control(duty_target, frames, "duty target", MIN_DUTY, MAX_DUTY)
        result = array("d")
        phase, duty = self.state.phase, self.state.duty
        for index in range(frames):
            step = hz[index] / self.sample_rate
            limit = step * _MAX_EDGE_FRACTION
            requested_duty = target[index]
            requested = requested_duty - duty
            if requested < -limit:
                following = duty - limit
            elif requested > limit:
                following = duty + limit
            else:
                following = requested_duty
            motion = following - duty

            # 0.5 * (shifted saw - unshifted saw) is the ideal pulse
            # minus its cycle mean, with fixed headroom for moving edges.
            shifted = _unit_saw((phase - duty) % 1.0, step - motion)
            result.append(0.5 * (shifted - _unit_saw(phase, step)))
            phase = (phase + step) % 1.0
            duty = following
        if frames:
            self._state = PulseState(phase, duty)
        return result


class _Control:
    def __init__(self, value: float | Sequence[float], frames: int, name: str,
                 low: float, high: float) -> None:
        self._values: Sequence[float] | None = None
        self._scalar = 0.0
        self._name, self._low, self._high = name, low, high
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            if len(value) != frames:
                raise ValueError(f"{name} sequence must contain exactly {frames} values")
            self._values = value
        else:
            self._scalar = _number(value, name, low, high)

    def __getitem__(self, index: int) -> float:
        if self._values is None:
            return self._scalar
        return _number(self._values[index], self._name, self._low, self._high)
