"""Strict, bounded JSON interchange for sample sequence plans.

The format stores authored integer timing, never rounded sample positions.
No asset paths or arbitrary objects are resolved by this parser.
"""
from __future__ import annotations

from dataclasses import asdict
import json

from .sample_sequence import (
    MAX_PATTERNS, MAX_PLACEMENTS, MAX_STEPS, MAX_TEMPOS,
    Pattern, Placement, SequenceError, SequencePlan, Step, TempoMap, TempoPoint,
)

FORMAT = "sonumio-sample-sequence-v1"
MAX_JSON_BYTES = 4 * 1024 * 1024


def _object(value, required: set[str], optional: set[str], label: str) -> dict:
    if type(value) is not dict:
        raise SequenceError(f"{label} must be an object")
    keys = set(value)
    if not required <= keys or not keys <= required | optional:
        raise SequenceError(f"{label} has missing or unknown fields")
    return value


def _array(value, limit: int, label: str) -> list:
    if type(value) is not list or len(value) > limit:
        raise SequenceError(f"{label} must be a bounded array")
    return value


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for name, value in pairs:
        if name in result:
            raise SequenceError(f"duplicate JSON key: {name}")
        result[name] = value
    return result


def _invalid_constant(value: str):
    raise SequenceError(f"nonfinite JSON number: {value}")


def _parse_step(raw: object) -> Step:
    obj = _object(raw, {"tick", "slice_index"}, {
        "velocity", "rate", "reverse", "pan", "fade_frames", "chance_per_mille", "offset_ticks",
    }, "step")
    return Step(**obj)


def _parse_pattern(raw: object) -> Pattern:
    obj = _object(raw, {"name", "length_ticks", "steps"}, {
        "swing_grid_ticks", "swing_delay_ticks",
    }, "pattern")
    steps = tuple(_parse_step(s) for s in _array(obj["steps"], MAX_STEPS, "steps"))
    return Pattern(**{**obj, "steps": steps})


def _parse_placement(raw: object) -> Placement:
    obj = _object(raw, {"name", "pattern", "start_tick"}, {"repeats", "gain"}, "placement")
    return Placement(**obj)


def _parse_tempo(raw: object) -> TempoMap:
    obj = _object(raw, {"ppq", "points"}, set(), "tempo")
    points = tuple(TempoPoint(**_object(p, {"tick", "milli_bpm"}, set(), "tempo point"))
                   for p in _array(obj["points"], MAX_TEMPOS, "tempo points"))
    return TempoMap(obj["ppq"], points)


def parse_sequence(data: bytes) -> SequencePlan:
    """Accept UTF-8 bytes only, reject duplicate keys and unsupported versions."""
    if type(data) is not bytes or not 1 <= len(data) <= MAX_JSON_BYTES:
        raise SequenceError("sequence JSON exceeds byte bounds or is empty")
    try:
        raw = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_object,
                         parse_constant=_invalid_constant)
    except SequenceError:
        raise
    except (ValueError, RecursionError) as exc:
        raise SequenceError("invalid UTF-8 or JSON sequence") from exc
    obj = _object(raw, {"format", "tempo", "length_ticks", "patterns", "placements"}, {"seed"}, "sequence")
    if obj["format"] != FORMAT:
        raise SequenceError("unsupported sequence format")
    patterns = tuple(_parse_pattern(p) for p in _array(obj["patterns"], MAX_PATTERNS, "patterns"))
    placements = tuple(_parse_placement(p) for p in _array(obj["placements"], MAX_PLACEMENTS, "placements"))
    return SequencePlan(_parse_tempo(obj["tempo"]), obj["length_ticks"], patterns,
                        placements, obj.get("seed", 0))


def encode_sequence(plan: SequencePlan) -> bytes:
    """Canonical key order and explicit defaults; reject non-roundtrippable plans."""
    if type(plan) is not SequencePlan:
        raise SequenceError("expected SequencePlan")
    raw = {"format": FORMAT, **asdict(plan)}
    data = json.dumps(raw, ensure_ascii=True, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")
    if len(data) > MAX_JSON_BYTES:
        raise SequenceError("encoded sequence exceeds JSON byte budget")
    return data
