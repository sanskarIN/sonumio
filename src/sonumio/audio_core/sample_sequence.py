"""Bounded musical-clock compiler for the non-destructive sample slicer.

Ticks are integer positions; tempo integration is exact rational arithmetic.
The compiler is independent of PCM rendering and has no filesystem or RNG
state. The optional renderer delegates audio contracts to sample_slicer.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .contracts import AudioBuffer
    from .sample_slicer import SampleSlice, SamplerResult

MAX_TICKS = 10_000_000
MAX_TEMPOS = 256
MAX_PATTERNS = 128
MAX_PLACEMENTS = 1024
MAX_STEPS = 512
MAX_CANDIDATES = 32_768
MAX_EVENTS = 2048  # sample_slicer.MAX_TRIGGERS
MAX_FRAMES = 120 * 192000
MAX_SLICES = 1024


class SequenceError(ValueError):
    """Malformed sequence or a sequence exceeding the offline limits."""


def _integer(value: int, name: str, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise SequenceError(f"{name} must be an integer in [{low}, {high}]")
    return value


def _number(value: float, name: str, low: float, high: float) -> float:
    if type(value) not in (int, float) or not low <= value <= high:
        raise SequenceError(f"{name} must be finite and in [{low}, {high}]")
    return float(value)


def _label(value: str, name: str) -> None:
    if (type(value) is not str or not 1 <= len(value) <= 64
            or not value.isascii()
            or any(not (c.isalnum() or c in "_-.") for c in value)):
        raise SequenceError(f"{name} must be a nonempty ASCII identifier")


def _tuple(value, cls, name: str, low: int, high: int) -> None:
    if (type(value) is not tuple or not low <= len(value) <= high
            or any(type(item) is not cls for item in value)):
        raise SequenceError(f"{name} must be a bounded tuple of {cls.__name__}")


def _round_frame(value: Fraction) -> int:
    """Round nonnegative sample-clock positions, ties toward the future."""
    return (2 * value.numerator + value.denominator) // (2 * value.denominator)


@dataclass(frozen=True, slots=True)
class TempoPoint:
    tick: int
    milli_bpm: int

    def __post_init__(self) -> None:
        _integer(self.tick, "tempo tick", 0, MAX_TICKS)
        _integer(self.milli_bpm, "tempo milli-BPM", 20_000, 400_000)


@dataclass(frozen=True, slots=True)
class TempoMap:
    ppq: int
    points: tuple[TempoPoint, ...]

    def __post_init__(self) -> None:
        _integer(self.ppq, "ticks per quarter", 1, 9600)
        _tuple(self.points, TempoPoint, "tempo points", 1, MAX_TEMPOS)
        ticks = tuple(point.tick for point in self.points)
        if ticks[0] != 0 or any(a >= b for a, b in zip(ticks, ticks[1:])):
            raise SequenceError("tempo points must start at zero and increase strictly")

    def clock(self, sample_rate: int) -> FrameClock:
        return FrameClock(self, sample_rate)


class FrameClock:
    """Exact piecewise-constant tempo integration, indexed by tempo boundary."""

    __slots__ = ("_rate", "_ticks", "_slopes", "_origins")

    def __init__(self, tempo: TempoMap, sample_rate: int) -> None:
        if type(tempo) is not TempoMap:
            raise SequenceError("expected TempoMap")
        self._rate = _integer(sample_rate, "sample rate", 8000, 192000)
        self._ticks = tuple(point.tick for point in tempo.points)
        self._slopes = tuple(
            Fraction(self._rate * 60_000, point.milli_bpm * tempo.ppq)
            for point in tempo.points
        )
        origins = [Fraction(0)]
        for i in range(1, len(self._ticks)):
            origins.append(origins[-1] + self._slopes[i - 1]
                           * (self._ticks[i] - self._ticks[i - 1]))
        self._origins = tuple(origins)

    def exact_frame(self, tick: int) -> Fraction:
        _integer(tick, "clock tick", 0, MAX_TICKS)
        index = bisect_right(self._ticks, tick) - 1
        return self._origins[index] + self._slopes[index] * (tick - self._ticks[index])

    def frame(self, tick: int) -> int:
        return _round_frame(self.exact_frame(tick))

    def first_tick_at_or_after(self, frame: int, stop_tick: int) -> int:
        """First integer tick whose rounded frame reaches frame; no extrapolation."""
        _integer(frame, "target frame", 0, MAX_FRAMES)
        _integer(stop_tick, "stop tick", 0, MAX_TICKS)
        if self.frame(stop_tick) < frame:
            raise SequenceError("frame lies beyond the requested tick range")
        low, high = 0, stop_tick
        while low < high:
            mid = (low + high) // 2
            if self.frame(mid) < frame:
                low = mid + 1
            else:
                high = mid
        return low


@dataclass(frozen=True, slots=True)
class Step:
    tick: int
    slice_index: int
    velocity: float = 1.0
    rate: float = 1.0
    reverse: bool = False
    pan: float = 0.0
    fade_frames: int = 8
    chance_per_mille: int = 1000
    offset_ticks: int = 0

    def __post_init__(self) -> None:
        _integer(self.tick, "step tick", 0, MAX_TICKS - 1)
        _integer(self.slice_index, "slice index", 0, MAX_SLICES - 1)
        _number(self.velocity, "velocity", 0, 1)
        _number(self.rate, "playback rate", .125, 4)
        _number(self.pan, "pan", -1, 1)
        _integer(self.fade_frames, "fade frames", 0, 8192)
        _integer(self.chance_per_mille, "chance per mille", 0, 1000)
        _integer(self.offset_ticks, "microtiming offset", -9600, 9600)
        if type(self.reverse) is not bool:
            raise SequenceError("reverse must be boolean")


@dataclass(frozen=True, slots=True)
class Pattern:
    name: str
    length_ticks: int
    steps: tuple[Step, ...]
    swing_grid_ticks: int = 1
    swing_delay_ticks: int = 0

    def __post_init__(self) -> None:
        _label(self.name, "pattern name")
        _integer(self.length_ticks, "pattern length", 1, MAX_TICKS)
        _tuple(self.steps, Step, "pattern steps", 0, MAX_STEPS)
        _integer(self.swing_grid_ticks, "swing grid", 1, self.length_ticks)
        _integer(self.swing_delay_ticks, "swing delay", 0, self.swing_grid_ticks - 1)
        for step in self.steps:
            if step.tick >= self.length_ticks:
                raise SequenceError("step is outside pattern")
            self.local_tick(step)

    def local_tick(self, step: Step) -> int:
        # Only offbeat grid-aligned steps are swung. Unaligned events retain
        # their authored ticks and may still carry an explicit micro-offset.
        tick = step.tick
        if tick % self.swing_grid_ticks == 0 and (tick // self.swing_grid_ticks) % 2:
            tick += self.swing_delay_ticks
        tick += step.offset_ticks
        if not 0 <= tick < self.length_ticks:
            raise SequenceError("swing/microtiming moved step outside pattern")
        return tick


@dataclass(frozen=True, slots=True)
class Placement:
    name: str
    pattern: str
    start_tick: int
    repeats: int = 1
    gain: float = 1.0

    def __post_init__(self) -> None:
        _label(self.name, "placement name")
        _label(self.pattern, "pattern reference")
        _integer(self.start_tick, "placement start", 0, MAX_TICKS - 1)
        _integer(self.repeats, "placement repeats", 1, 1024)
        _number(self.gain, "placement gain", 0, 1)


@dataclass(frozen=True, slots=True)
class SequencePlan:
    tempo: TempoMap
    length_ticks: int
    patterns: tuple[Pattern, ...]
    placements: tuple[Placement, ...]
    seed: int = 0

    def __post_init__(self) -> None:
        if type(self.tempo) is not TempoMap:
            raise SequenceError("expected TempoMap")
        _integer(self.length_ticks, "sequence length", 1, MAX_TICKS)
        _tuple(self.patterns, Pattern, "patterns", 1, MAX_PATTERNS)
        _tuple(self.placements, Placement, "placements", 0, MAX_PLACEMENTS)
        _integer(self.seed, "seed", 0, 2**64 - 1)
        if self.tempo.points[-1].tick >= self.length_ticks:
            raise SequenceError("tempo changes must lie inside sequence")
        by_name = {p.name: p for p in self.patterns}
        if len(by_name) != len(self.patterns):
            raise SequenceError("duplicate pattern name")
        if len({p.name for p in self.placements}) != len(self.placements):
            raise SequenceError("duplicate placement name")
        candidates = 0
        for placement in self.placements:
            pattern = by_name.get(placement.pattern)
            if pattern is None:
                raise SequenceError("placement references unknown pattern")
            if placement.start_tick + placement.repeats * pattern.length_ticks > self.length_ticks:
                raise SequenceError("placement extends outside sequence")
            candidates += placement.repeats * len(pattern.steps)
            if candidates > MAX_CANDIDATES:
                raise SequenceError("sequence exceeds candidate event budget")


@dataclass(frozen=True, slots=True)
class SequenceEvent:
    tick: int
    frame: int
    placement: str
    pattern: str
    repeat_index: int
    step_index: int
    step: Step
    velocity: float


@dataclass(frozen=True, slots=True)
class CompiledSequence:
    sample_rate: int
    frames: int
    candidate_count: int
    skipped_count: int
    events: tuple[SequenceEvent, ...]


def _accepted(seed: int, placement: str, repeat: int, index: int, chance: int) -> bool:
    if chance == 0:
        return False
    if chance == 1000:
        return True
    # Independent of iteration order and unrelated placement insertions.
    material = f"sonumio-sequence-v1:{seed}:{placement}:{repeat}:{index}".encode("ascii")
    value = int.from_bytes(sha256(material).digest()[:8], "big")
    return value * 1000 < chance * 2**64


def compile_sequence(plan: SequencePlan, sample_rate: int, *, tail_frames: int = 0) -> CompiledSequence:
    """Compile deterministic tick events, with an explicit optional sample tail.

    The tail is not an implicit loop extension. Sample lengths are validated
    separately by the existing slicer, which rejects voices past output end.
    """
    if type(plan) is not SequencePlan:
        raise SequenceError("expected SequencePlan")
    _integer(tail_frames, "tail frames", 0, MAX_FRAMES)
    clock = plan.tempo.clock(sample_rate)
    body_frames = clock.frame(plan.length_ticks)
    frames = body_frames + tail_frames
    if not 1 <= frames <= min(MAX_FRAMES, sample_rate * 120):
        raise SequenceError("sequence duration exceeds offline render bounds or is empty")
    by_name = {p.name: p for p in plan.patterns}
    events: list[SequenceEvent] = []
    candidate_count = skipped_count = 0
    for placement in plan.placements:
        pattern = by_name[placement.pattern]
        if not pattern.steps:
            continue
        for repeat in range(placement.repeats):
            start = placement.start_tick + repeat * pattern.length_ticks
            for index, step in enumerate(pattern.steps):
                candidate_count += 1
                if not _accepted(plan.seed, placement.name, repeat, index, step.chance_per_mille):
                    skipped_count += 1
                    continue
                tick = start + pattern.local_tick(step)
                frame = clock.frame(tick)
                if frame >= frames:
                    raise SequenceError("event rounds to output endpoint; add an explicit tail")
                events.append(SequenceEvent(tick, frame, placement.name, pattern.name,
                                            repeat, index, step, step.velocity * placement.gain))
                if len(events) > MAX_EVENTS:
                    raise SequenceError("sequence exceeds sampler trigger limit")
    events.sort(key=lambda e: (e.frame, e.tick, e.placement, e.repeat_index, e.step_index))
    return CompiledSequence(sample_rate, frames, candidate_count, skipped_count, tuple(events))


def render_sequence(source: AudioBuffer, slices: tuple[SampleSlice, ...], plan: SequencePlan,
                    *, channels: int = 2, gain: float = .5,
                    tail_frames: int = 0) -> tuple[CompiledSequence, SamplerResult]:
    """Render the compiled sequence through Sonumio's existing bounded slicer."""
    from .contracts import AudioBuffer
    from .sample_slicer import SamplerSettings, SamplerTrigger, render_sampler

    if not isinstance(source, AudioBuffer):
        raise SequenceError("expected an AudioBuffer source")
    compiled = compile_sequence(plan, source.sample_rate, tail_frames=tail_frames)
    triggers = tuple(SamplerTrigger(
        start_frame=e.frame, slice_index=e.step.slice_index, velocity=e.velocity,
        rate=e.step.rate, reverse=e.step.reverse, pan=e.step.pan,
        fade_frames=e.step.fade_frames,
    ) for e in compiled.events)
    result = render_sampler(source, slices, triggers,
                            SamplerSettings(frames=compiled.frames, channels=channels, gain=gain))
    return compiled, result
