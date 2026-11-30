"""Immutable note transformations for instrument performances.

All operations select explicit note identifiers, retain the original score,
and validate the resulting score before returning. They operate in musical
integer ticks, not rounded output frames. Project-level compilation is a
separate gate because editing may move a note beyond its mapped sample zone.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from fractions import Fraction
from typing import Callable

from .sample_instrument_model import InstrumentNote, InstrumentScore, MAX_INSTRUMENT_NOTES
from .sample_sequence import MAX_TICKS, SequenceError, _integer, _label


def _selection(score: InstrumentScore, names: tuple[str, ...]) -> tuple[InstrumentNote, ...]:
    if type(score) is not InstrumentScore:
        raise SequenceError("expected instrument score")
    if (type(names) is not tuple or not 1 <= len(names) <= MAX_INSTRUMENT_NOTES
            or any(type(name) is not str for name in names) or len(set(names)) != len(names)):
        raise SequenceError("expected unique nonempty note selection")
    mapping = {note.name: note for note in score.notes}
    if set(names) - set(mapping):
        raise SequenceError("note selection contains unknown note")
    return tuple(mapping[name] for name in names)


def _transform(score: InstrumentScore, names: tuple[str, ...],
               operation: Callable[[InstrumentNote], InstrumentNote]) -> InstrumentScore:
    selected = _selection(score, names)
    replacements = {note.name: operation(note) for note in selected}
    if any(type(note) is not InstrumentNote or note.name != name for name, note in replacements.items()):
        raise SequenceError("note transformation cannot change note identity")
    return replace(score, notes=tuple(replacements.get(note.name, note) for note in score.notes))


def _round_fraction(value: Fraction) -> int:
    """Round to nearest integer, ties toward the future (including negatives)."""
    return (2 * value.numerator + value.denominator) // (2 * value.denominator)


def _grid_tick(tick: int, grid: int, origin: int, strength: int) -> int:
    quotient = _round_fraction(Fraction(tick - origin, grid))
    target = origin + quotient * grid
    return tick + _round_fraction(Fraction((target - tick) * strength, 1000))


@dataclass(frozen=True, slots=True)
class QuantizeNotes:
    grid_ticks: int
    origin_tick: int = 0
    strength_per_mille: int = 1000
    mode: str = "move"
    boundary: str = "reject"

    def __post_init__(self) -> None:
        _integer(self.grid_ticks, "quantize grid", 1, MAX_TICKS)
        _integer(self.origin_tick, "quantize origin", 0, MAX_TICKS)
        _integer(self.strength_per_mille, "quantize strength", 0, 1000)
        if self.mode not in ("move", "endpoints", "end"):
            raise SequenceError("unknown note quantization mode")
        if self.boundary not in ("reject", "clamp"):
            raise SequenceError("unknown note boundary policy")


def _bounded_span(start: int, stop: int, length: int, policy: str,
                  *, preserve_duration: bool = False) -> tuple[int, int]:
    if policy == "clamp":
        if preserve_duration:
            duration = stop - start
            if not 1 <= duration <= length:
                raise SequenceError("note duration cannot fit score")
            start = min(length - duration, max(0, start))
            stop = start + duration
        else:
            start = min(length - 1, max(0, start))
            stop = min(length, max(start + 1, stop))
    if not 0 <= start < stop <= length:
        raise SequenceError("transformed note lies outside score or has zero duration")
    return start, stop


def quantize_notes(score: InstrumentScore, names: tuple[str, ...], config: QuantizeNotes) -> InstrumentScore:
    if type(config) is not QuantizeNotes:
        raise SequenceError("expected note quantization settings")

    def quantize(note: InstrumentNote) -> InstrumentNote:
        start = note.start_tick if config.mode == "end" else _grid_tick(
            note.start_tick, config.grid_ticks, config.origin_tick, config.strength_per_mille)
        if config.mode == "move":
            stop = start + note.stop_tick - note.start_tick
        else:
            stop = _grid_tick(note.stop_tick, config.grid_ticks, config.origin_tick, config.strength_per_mille)
        start, stop = _bounded_span(start, stop, score.length_ticks, config.boundary, preserve_duration=config.mode == "move")
        return replace(note, start_tick=start, stop_tick=stop)

    return _transform(score, names, quantize)


def shift_notes(score: InstrumentScore, names: tuple[str, ...], offset_ticks: int,
                *, boundary: str = "reject") -> InstrumentScore:
    _integer(offset_ticks, "note shift", -MAX_TICKS, MAX_TICKS)
    if boundary not in ("reject", "clamp"):
        raise SequenceError("unknown note shift boundary policy")

    def shift(note: InstrumentNote) -> InstrumentNote:
        start, stop = _bounded_span(note.start_tick + offset_ticks, note.stop_tick + offset_ticks,
                                    score.length_ticks, boundary, preserve_duration=True)
        return replace(note, start_tick=start, stop_tick=stop)

    return _transform(score, names, shift)


def transpose_notes(score: InstrumentScore, names: tuple[str, ...], semitones: int,
                    *, boundary: str = "reject") -> InstrumentScore:
    _integer(semitones, "note transpose", -127, 127)
    if boundary not in ("reject", "clamp"):
        raise SequenceError("unknown transpose boundary policy")
    parts = {part.name: part for part in score.parts} if type(score) is InstrumentScore else {}

    def transpose(note: InstrumentNote) -> InstrumentNote:
        key = note.key + semitones
        part_shift = parts[note.part].transpose
        low, high = max(0, -part_shift), min(127, 127 - part_shift)
        if boundary == "clamp":
            key = min(high, max(low, key))
        _integer(key, "transformed note key", low, high)
        return replace(note, key=key)

    return _transform(score, names, transpose)


@dataclass(frozen=True, slots=True)
class ScaleNoteTiming:
    numerator: int
    denominator: int
    origin_tick: int = 0
    mode: str = "endpoints"
    boundary: str = "reject"

    def __post_init__(self) -> None:
        _integer(self.numerator, "timing scale numerator", 1, 1024)
        _integer(self.denominator, "timing scale denominator", 1, 1024)
        _integer(self.origin_tick, "timing scale origin", 0, MAX_TICKS)
        if self.mode not in ("endpoints", "duration", "move") or self.boundary not in ("reject", "clamp"):
            raise SequenceError("unsupported timing scale mode or boundary")


def scale_note_timing(score: InstrumentScore, names: tuple[str, ...], config: ScaleNoteTiming) -> InstrumentScore:
    if type(config) is not ScaleNoteTiming:
        raise SequenceError("expected note timing scale settings")
    ratio = Fraction(config.numerator, config.denominator)

    def stretch(note: InstrumentNote) -> InstrumentNote:
        def convert(tick: int) -> int:
            return config.origin_tick + _round_fraction((tick - config.origin_tick) * ratio)
        if config.mode == "duration":
            start = note.start_tick
            stop = start + _round_fraction((note.stop_tick - note.start_tick) * ratio)
        elif config.mode == "move":
            start = convert(note.start_tick)
            stop = start + note.stop_tick - note.start_tick
        else:
            start, stop = convert(note.start_tick), convert(note.stop_tick)
        start, stop = _bounded_span(start, stop, score.length_ticks, config.boundary,
                                    preserve_duration=config.mode == "move")
        return replace(note, start_tick=start, stop_tick=stop)

    return _transform(score, names, stretch)


def scale_note_velocity(score: InstrumentScore, names: tuple[str, ...], *, numerator: int = 1,
                        denominator: int = 1, offset: int = 0, boundary: str = "reject") -> InstrumentScore:
    _integer(numerator, "velocity scale numerator", 0, 1024)
    _integer(denominator, "velocity scale denominator", 1, 1024)
    _integer(offset, "velocity offset", -127, 127)
    if boundary not in ("reject", "clamp"):
        raise SequenceError("unknown velocity boundary policy")
    ratio = Fraction(numerator, denominator)

    def transform(note: InstrumentNote) -> InstrumentNote:
        velocity = _round_fraction(note.velocity * ratio) + offset
        if boundary == "clamp":
            velocity = min(127, max(1, velocity))
        _integer(velocity, "transformed velocity", 1, 127)
        return replace(note, velocity=velocity)

    return _transform(score, names, transform)


@dataclass(frozen=True, slots=True)
class HumanizeNotes:
    seed: int
    max_shift_ticks: int = 0
    max_duration_ticks: int = 0
    max_velocity: int = 0
    boundary: str = "reject"

    def __post_init__(self) -> None:
        _integer(self.seed, "humanize seed", 0, 2**64 - 1)
        _integer(self.max_shift_ticks, "humanize timing bound", 0, MAX_TICKS)
        _integer(self.max_duration_ticks, "humanize duration bound", 0, MAX_TICKS)
        _integer(self.max_velocity, "humanize velocity bound", 0, 126)
        if self.boundary not in ("reject", "clamp"):
            raise SequenceError("unknown humanize boundary policy")


def _jitter(seed: int, name: str, field: str, maximum: int) -> int:
    if maximum == 0:
        return 0
    # Independent per-field hashes make unrelated selection changes inert.
    # Rejection removes modulo bias; the rejection path is bounded in
    # practice by these small, explicitly bounded integer domains.
    modulus = 2 * maximum + 1
    ceiling = (2**64 // modulus) * modulus
    prefix = b"sonumio-note-humanize-v1\0" + seed.to_bytes(8, "little") + name.encode("ascii") + b"\0" + field.encode("ascii")
    for attempt in range(32):
        value = int.from_bytes(sha256(prefix + attempt.to_bytes(1, "little")).digest()[:8], "little")
        if value < ceiling:
            return value % modulus - maximum
    raise SequenceError("deterministic humanize draw exhausted")


def humanize_notes(score: InstrumentScore, names: tuple[str, ...], config: HumanizeNotes) -> InstrumentScore:
    if type(config) is not HumanizeNotes:
        raise SequenceError("expected humanize settings")

    def transform(note: InstrumentNote) -> InstrumentNote:
        start = note.start_tick + _jitter(config.seed, note.name, "start", config.max_shift_ticks)
        duration = note.stop_tick - note.start_tick + _jitter(config.seed, note.name, "duration", config.max_duration_ticks)
        if config.boundary == "clamp":
            duration = max(1, min(score.length_ticks, duration))
        start, stop = _bounded_span(start, start + duration, score.length_ticks, config.boundary, preserve_duration=True)
        velocity = note.velocity + _jitter(config.seed, note.name, "velocity", config.max_velocity)
        if config.boundary == "clamp":
            velocity = min(127, max(1, velocity))
        _integer(velocity, "humanized velocity", 1, 127)
        return replace(note, start_tick=start, stop_tick=stop, velocity=velocity)

    return _transform(score, names, transform)


def duplicate_notes(score: InstrumentScore, names: tuple[str, ...], prefix: str, offset_ticks: int,
                    *, part: str | None = None, repeats: int = 1) -> InstrumentScore:
    selected = _selection(score, names)
    _label(prefix, "duplicate note prefix")
    _integer(offset_ticks, "duplication tick offset", -MAX_TICKS, MAX_TICKS)
    _integer(repeats, "duplicate repeats", 1, 128)
    if part is not None:
        _label(part, "destination part")
        if part not in {item.name for item in score.parts}:
            raise SequenceError("unknown destination part")
    if len(score.notes) + len(selected) * repeats > MAX_INSTRUMENT_NOTES:
        raise SequenceError("duplicated notes exceed score note limit")
    existing = {note.name for note in score.notes}
    new_notes = []
    for repeat in range(1, repeats + 1):
        for note in selected:
            name = f"{prefix}-{repeat}-{note.name}"
            _label(name, "duplicated note identity")
            if name in existing:
                raise SequenceError("duplicated note name already exists")
            existing.add(name)
            start, stop = _bounded_span(note.start_tick + offset_ticks * repeat, note.stop_tick + offset_ticks * repeat,
                                        score.length_ticks, "reject", preserve_duration=True)
            new_notes.append(replace(note, name=name, part=note.part if part is None else part,
                                     start_tick=start, stop_tick=stop))
    return replace(score, notes=score.notes + tuple(new_notes))


def legato_notes(score: InstrumentScore, names: tuple[str, ...], *, gap_ticks: int = 0,
                 include_unselected_boundaries: bool = True) -> InstrumentScore:
    """End selected notes at their part's next distinct onset minus a gap.

    Chord members share the same next onset. The final onset in each part
    retains its original duration. Unselected notes are never modified.
    """
    selected = _selection(score, names)
    _integer(gap_ticks, "legato gap", 0, MAX_TICKS)
    if type(include_unselected_boundaries) is not bool:
        raise SequenceError("include_unselected_boundaries must be boolean")
    onset_sets: dict[str, set[int]] = {}
    for note in score.notes if include_unselected_boundaries else selected:
        onset_sets.setdefault(note.part, set()).add(note.start_tick)
    following = {}
    for part, values in onset_sets.items():
        ordered = sorted(values)
        following.update({(part, a): b for a, b in zip(ordered, ordered[1:])})

    def transform(note: InstrumentNote) -> InstrumentNote:
        next_onset = following.get((note.part, note.start_tick))
        if next_onset is None:
            return note
        stop = next_onset - gap_ticks
        if stop <= note.start_tick:
            raise SequenceError("legato gap collapses note duration")
        return replace(note, stop_tick=stop)

    return _transform(score, names, transform)


def arpeggiate_chord(score: InstrumentScore, names: tuple[str, ...], *, step_ticks: int,
                     gate_ticks: int, direction: str = "up", start_tick: int | None = None) -> InstrumentScore:
    """Convert one same-part, same-onset chord into a bounded ordered phrase."""
    selected = _selection(score, names)
    if len({(note.part, note.start_tick) for note in selected}) != 1:
        raise SequenceError("arpeggiation requires one same-part chord onset")
    _integer(step_ticks, "arpeggio step", 1, MAX_TICKS)
    _integer(gate_ticks, "arpeggio gate", 1, MAX_TICKS)
    if direction not in ("up", "down", "selection"):
        raise SequenceError("unsupported arpeggio direction")
    if start_tick is None:
        start_tick = selected[0].start_tick
    _integer(start_tick, "arpeggio start", 0, score.length_ticks - 1)
    if direction == "up":
        selected = tuple(sorted(selected, key=lambda note: (note.key, note.name)))
    elif direction == "down":
        selected = tuple(sorted(selected, key=lambda note: (-note.key, note.name)))
    starts = {note.name: start_tick + i * step_ticks for i, note in enumerate(selected)}

    def transform(note: InstrumentNote) -> InstrumentNote:
        start = starts[note.name]
        start, stop = _bounded_span(start, start + gate_ticks, score.length_ticks, "reject")
        return replace(note, start_tick=start, stop_tick=stop)

    return _transform(score, names, transform)
