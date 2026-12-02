"""Exact tick-clock arrangements for Sonumio's offline sample slicer.

The compiler has no filesystem or NumPy dependency. It resolves repeated
patterns, tempo changes, swing, and seeded event probability before the
existing sampler allocates any PCM. All output timestamps use half-up
rounding of the absolute rational sample clock, never accumulated rounding.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
from fractions import Fraction
from hashlib import sha256
from math import ceil, isfinite
import re

MAX_TICKS = 100_000_000
MAX_PATTERNS = 128
MAX_PATTERN_STEPS = 512
MAX_PLACEMENTS = 512
MAX_EXPANDED_STEPS = 32_768
MAX_TRIGGERS = 2048
MAX_SLICES = 1024
MAX_POLYPHONY = 64
MAX_DURATION_SECONDS = 120
MAX_SAMPLE_WORK = 35_000_000
MAX_WORK_BYTES = 192 * 1024 * 1024
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z")


class SequenceError(ValueError):
    """Malformed or unsupported symbolic sample arrangement."""


class SequenceLimitError(SequenceError):
    """An arrangement exceeds an explicit resource budget."""


def integer(value: int, name: str, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise SequenceError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return value


def number(value: float, name: str, minimum: float, maximum: float) -> float:
    if type(value) not in (int, float):
        raise SequenceError(f"{name} must be a finite number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise SequenceError(f"{name} must be a finite number") from exc
    if not isfinite(result) or not minimum <= result <= maximum:
        raise SequenceError(f"{name} must be in [{minimum}, {maximum}]")
    return result


def identifier(value: str, name: str) -> str:
    if type(value) is not str or not _NAME.fullmatch(value):
        raise SequenceError(f"Invalid {name}: expected a portable identifier")
    return value


def bounded_tuple(value, kind, name, minimum, maximum):
    if type(value) is not tuple or not minimum <= len(value) <= maximum:
        raise SequenceError(f"{name} must be a tuple of {minimum}..{maximum} items")
    if any(type(item) is not kind for item in value):
        raise SequenceError(f"Invalid {name} item")
    return value


def unique_ids(items, name):
    ids = [item.id for item in items]
    if len(set(ids)) != len(ids):
        raise SequenceError(f"Duplicate {name} identifiers")


def half_up(value: Fraction) -> int:
    """Round nonnegative rational time to the nearest frame, ties upward."""
    return (2 * value.numerator + value.denominator) // (2 * value.denominator)


@dataclass(frozen=True, slots=True)
class TempoPoint:
    tick: int
    microseconds_per_quarter: int

    def __post_init__(self):
        integer(self.tick, "tempo tick", 0, MAX_TICKS)
        integer(self.microseconds_per_quarter, "tempo period", 150_000, 6_000_000)


@dataclass(frozen=True, slots=True)
class TempoMap:
    ticks_per_quarter: int
    points: tuple[TempoPoint, ...]
    _ticks: tuple[int, ...] = field(init=False, repr=False, compare=False)
    _elapsed: tuple[Fraction, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        integer(self.ticks_per_quarter, "ticks per quarter", 1, 9600)
        bounded_tuple(self.points, TempoPoint, "tempo points", 1, 1024)
        ticks = tuple(point.tick for point in self.points)
        if ticks[0] != 0 or any(a >= b for a, b in zip(ticks, ticks[1:])):
            raise SequenceError("Tempo points must start at zero and strictly increase")
        elapsed = [Fraction(0)]
        for previous, following in zip(self.points, self.points[1:]):
            elapsed.append(elapsed[-1] + Fraction(
                (following.tick - previous.tick) * previous.microseconds_per_quarter,
                self.ticks_per_quarter,
            ))
        object.__setattr__(self, "_ticks", ticks)
        object.__setattr__(self, "_elapsed", tuple(elapsed))

    def microseconds(self, tick: int | Fraction) -> Fraction:
        if type(tick) not in (int, Fraction) or not 0 <= tick <= MAX_TICKS:
            raise SequenceError("Tick must be a bounded nonnegative integer or rational")
        index = bisect_right(self._ticks, tick) - 1
        point = self.points[index]
        return self._elapsed[index] + Fraction(
            (tick - point.tick) * point.microseconds_per_quarter,
            self.ticks_per_quarter,
        )

    def frame(self, tick: int | Fraction, sample_rate: int) -> int:
        integer(sample_rate, "sample rate", 8000, 192000)
        return half_up(self.microseconds(tick) * sample_rate / 1_000_000)


@dataclass(frozen=True, slots=True)
class Step:
    id: str
    tick: int
    slice_index: int
    velocity: float = 1.0
    rate: float = 1.0
    reverse: bool = False
    pan: float = 0.0
    fade_frames: int = 8
    probability_ppm: int = 1_000_000
    ratchets: int = 1
    ratchet_spacing_ticks: int = 1

    def __post_init__(self):
        identifier(self.id, "step ID")
        integer(self.tick, "step tick", 0, MAX_TICKS)
        integer(self.slice_index, "slice index", 0, MAX_SLICES - 1)
        for name, low, high in (("velocity", 0, 1), ("rate", .125, 4), ("pan", -1, 1)):
            object.__setattr__(self, name, number(getattr(self, name), name, low, high))
        if type(self.reverse) is not bool:
            raise SequenceError("reverse must be boolean")
        integer(self.fade_frames, "fade frames", 0, 8192)
        integer(self.probability_ppm, "probability", 0, 1_000_000)
        integer(self.ratchets, "ratchet count", 1, 16)
        integer(self.ratchet_spacing_ticks, "ratchet spacing", 1, MAX_TICKS)

    @property
    def last_tick(self):
        return self.tick + (self.ratchets - 1) * self.ratchet_spacing_ticks


@dataclass(frozen=True, slots=True)
class Pattern:
    id: str
    length_ticks: int
    steps: tuple[Step, ...]
    swing_grid_ticks: int = 1
    swing_ppm: int = 0

    def __post_init__(self):
        identifier(self.id, "pattern ID")
        integer(self.length_ticks, "pattern length", 1, MAX_TICKS)
        bounded_tuple(self.steps, Step, "pattern steps", 0, MAX_PATTERN_STEPS)
        unique_ids(self.steps, "step")
        integer(self.swing_grid_ticks, "swing grid", 1, MAX_TICKS)
        integer(self.swing_ppm, "swing amount", 0, 750_000)
        for step in self.steps:
            if step.last_tick >= self.length_ticks:
                raise SequenceError("Ratchets must stay inside the pattern")
            for index in range(step.ratchets):
                tick = step.tick + index * step.ratchet_spacing_ticks
                if self.swung_tick(tick) >= self.length_ticks:
                    raise SequenceError("Swing moves a trigger beyond its pattern")

    def swung_tick(self, tick: int) -> Fraction:
        """Delay every odd grid boundary; leave off-grid steps unchanged."""
        grid, remainder = divmod(tick, self.swing_grid_ticks)
        delay = Fraction(self.swing_grid_ticks * self.swing_ppm, 1_000_000)
        return Fraction(tick) + (delay if grid % 2 and remainder == 0 else 0)


@dataclass(frozen=True, slots=True)
class Placement:
    id: str
    pattern_id: str
    start_tick: int
    repeats: int = 1
    gain: float = 1.0
    muted: bool = False

    def __post_init__(self):
        identifier(self.id, "placement ID")
        identifier(self.pattern_id, "referenced pattern ID")
        integer(self.start_tick, "placement tick", 0, MAX_TICKS)
        integer(self.repeats, "repeat count", 1, 512)
        object.__setattr__(self, "gain", number(self.gain, "placement gain", 0, 1))
        if type(self.muted) is not bool:
            raise SequenceError("muted must be boolean")


@dataclass(frozen=True, slots=True)
class Arrangement:
    tempo: TempoMap
    end_tick: int
    patterns: tuple[Pattern, ...]
    placements: tuple[Placement, ...]
    seed: int = 0
    tail_frames: int = 0
    channels: int = 2
    gain: float = .5

    def __post_init__(self):
        if type(self.tempo) is not TempoMap:
            raise SequenceError("Expected TempoMap")
        integer(self.end_tick, "arrangement end", 1, MAX_TICKS)
        bounded_tuple(self.patterns, Pattern, "patterns", 1, MAX_PATTERNS)
        bounded_tuple(self.placements, Placement, "placements", 0, MAX_PLACEMENTS)
        unique_ids(self.patterns, "pattern")
        unique_ids(self.placements, "placement")
        integer(self.seed, "seed", 0, 2**64 - 1)
        integer(self.tail_frames, "tail frames", 0, 192000 * MAX_DURATION_SECONDS)
        integer(self.channels, "output channels", 1, 2)
        object.__setattr__(self, "gain", number(self.gain, "master gain", 0, 1))
        if self.tempo.points[-1].tick >= self.end_tick:
            raise SequenceError("Tempo changes must precede arrangement end")
        patterns = {pattern.id: pattern for pattern in self.patterns}
        expanded = 0
        for placement in self.placements:
            if placement.pattern_id not in patterns:
                raise SequenceError("Placement references an unknown pattern")
            pattern = patterns[placement.pattern_id]
            if placement.start_tick + pattern.length_ticks * placement.repeats > self.end_tick:
                raise SequenceError("Placement exceeds arrangement end")
            # Budget even muted and zero-probability steps. Untrusted scores
            # cannot hide arbitrarily large expansion behind a filter.
            expanded += placement.repeats * sum(step.ratchets for step in pattern.steps)
            if expanded > MAX_EXPANDED_STEPS:
                raise SequenceLimitError("Arrangement expansion budget exceeded")


@dataclass(frozen=True, slots=True)
class ScheduledTrigger:
    placement_id: str
    pattern_id: str
    step_id: str
    repetition: int
    ratchet: int
    tick: Fraction
    start_frame: int
    stop_frame: int
    slice_index: int
    velocity: float
    rate: float
    reverse: bool
    pan: float
    fade_frames: int


@dataclass(frozen=True, slots=True)
class CompiledSequence:
    sample_rate: int
    source_channels: int
    channels: int
    output_frames: int
    gain: float
    triggers: tuple[ScheduledTrigger, ...]
    peak_polyphony: int
    rendered_samples: int
    muted_hits: int
    probability_skips: int


def _chosen(seed: int, placement_id: str, pattern_id: str, step_id: str,
            repetition: int, ppm: int) -> bool:
    if ppm == 0:
        return False
    if ppm == 1_000_000:
        return True
    # Stable identity, independent of insertion order or Python RNG version.
    # ASCII IDs cannot contain the delimiter. One decision covers a ratchet run.
    payload = f"sonumio-seq-v1:{seed}:{placement_id}:{pattern_id}:{step_id}:{repetition}"
    value = int.from_bytes(sha256(payload.encode("ascii")).digest()[:8], "big")
    return value * 1_000_000 < ppm * (1 << 64)


def _polyphony(triggers: list[ScheduledTrigger]) -> int:
    edges = [(event.start_frame, 1) for event in triggers]
    edges.extend((event.stop_frame, -1) for event in triggers)
    active = peak = 0
    # Half-open spans: note-offs precede note-ons at the same frame.
    for _, delta in sorted(edges):
        active += delta
        peak = max(peak, active)
        if peak > MAX_POLYPHONY:
            raise SequenceLimitError("Arrangement exceeds sampler polyphony limit")
    return peak


def compile_sequence(arrangement: Arrangement, *, sample_rate: int,
                     source_channels: int, slice_lengths: tuple[int, ...]) -> CompiledSequence:
    """Resolve a bounded symbolic arrangement into concrete sampler events.

    Slice lengths must come from the exact immutable source passed to the
    renderer. The adapter verifies them, rather than trusting a user receipt.
    """
    if type(arrangement) is not Arrangement:
        raise SequenceError("Expected Arrangement")
    integer(sample_rate, "sample rate", 8000, 192000)
    integer(source_channels, "source channels", 1, 2)
    if source_channels == 2 and arrangement.channels == 1:
        raise SequenceError("Implicit stereo downmix is not supported")
    if type(slice_lengths) is not tuple or not 1 <= len(slice_lengths) <= MAX_SLICES:
        raise SequenceError("Expected a bounded tuple of slice lengths")
    for length in slice_lengths:
        integer(length, "slice length", 1, sample_rate * MAX_DURATION_SECONDS)
    frames = arrangement.tempo.frame(arrangement.end_tick, sample_rate) + arrangement.tail_frames
    if not 1 <= frames <= sample_rate * MAX_DURATION_SECONDS:
        raise SequenceLimitError("Arrangement output exceeds the sample duration limit")
    output_bytes = frames * arrangement.channels * 4
    if output_bytes > 128 * 1024 * 1024 or output_bytes * 4 > MAX_WORK_BYTES:
        raise SequenceLimitError("Arrangement output exceeds memory budget")
    patterns = {pattern.id: pattern for pattern in arrangement.patterns}
    for pattern in patterns.values():
        for step in pattern.steps:
            if step.slice_index >= len(slice_lengths):
                raise SequenceError("Step references an unknown source slice")
            if step.pan != 0 and (source_channels == 2 or arrangement.channels == 1):
                raise SequenceError("Panning requires mono source and stereo output")
    triggers = []
    muted = skipped = work = 0
    for placement in arrangement.placements:
        pattern = patterns[placement.pattern_id]
        for repetition in range(placement.repeats):
            origin = placement.start_tick + repetition * pattern.length_ticks
            for step in pattern.steps:
                if placement.muted:
                    muted += step.ratchets
                    continue
                if not _chosen(arrangement.seed, placement.id, pattern.id, step.id,
                               repetition, step.probability_ppm):
                    skipped += step.ratchets
                    continue
                duration = ceil(slice_lengths[step.slice_index] / step.rate)
                for ratchet in range(step.ratchets):
                    tick = origin + pattern.swung_tick(step.tick + ratchet * step.ratchet_spacing_ticks)
                    start = arrangement.tempo.frame(tick, sample_rate)
                    stop = start + duration
                    if stop > frames:
                        raise SequenceError("Trigger extends past output; increase explicit tail")
                    if len(triggers) >= MAX_TRIGGERS:
                        raise SequenceLimitError("Arrangement exceeds sampler trigger count")
                    work += duration
                    if (work * arrangement.channels > MAX_SAMPLE_WORK or
                            output_bytes * 4 + work * 24 > MAX_WORK_BYTES):
                        raise SequenceLimitError("Arrangement exceeds sampler work budget")
                    triggers.append(ScheduledTrigger(
                        placement.id, pattern.id, step.id, repetition, ratchet,
                        tick, start, stop, step.slice_index, step.velocity * placement.gain,
                        step.rate, step.reverse, step.pan, step.fade_frames,
                    ))
    triggers.sort(key=lambda event: (event.start_frame, event.tick, event.placement_id,
                                    event.step_id, event.repetition, event.ratchet))
    peak = _polyphony(triggers)
    return CompiledSequence(sample_rate, source_channels, arrangement.channels, frames,
                            arrangement.gain, tuple(triggers), peak,
                            work * arrangement.channels, muted, skipped)
