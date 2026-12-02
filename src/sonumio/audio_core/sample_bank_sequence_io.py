"""Strict, canonical JSON interchange for symbolic sample arrangements."""
from __future__ import annotations

from dataclasses import fields
from hashlib import sha256
import json
from math import isfinite
import re

from .sample_bank_sequence import (
    Arrangement, Pattern, Placement, Step, TempoMap, TempoPoint,
    CompiledSequence, SequenceError, SequenceLimitError,
    MAX_PATTERNS, MAX_PATTERN_STEPS, MAX_PLACEMENTS,
)

SCHEMA = "sonumio-sample-bank-sequence-v1"
MAX_JSON_BYTES = 2 * 1024 * 1024
MAX_DEPTH = 16
_SHA = re.compile(r"[0-9a-f]{64}\Z")


def validate_digest(value: str) -> str:
    if type(value) is not str or not _SHA.fullmatch(value):
        raise SequenceError("Expected lowercase SHA-256 hex digest")
    return value


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise SequenceError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _bad_constant(value):
    raise SequenceError(f"Nonfinite JSON constant: {value}")


def _parse_int(value):
    if len(value) > 21:
        raise SequenceError("JSON integer exceeds supported precision")
    return int(value)


def _parse_float(value):
    # json.loads accepts ordinary exponent syntax such as 1e999 even
    # with parse_constant installed. Reject resulting infinities before
    # validating schema or canonicalizing any nested document.
    if len(value) > 128:
        raise SequenceError("JSON float literal exceeds supported precision")
    parsed = float(value)
    if not isfinite(parsed):
        raise SequenceError("Nonfinite JSON float")
    return parsed


def _check_nesting(data: bytes):
    # Scan before json.loads, so deeply nested untrusted documents cannot
    # consume the Python recursion stack. The decoder checks actual syntax.
    depth = 0
    quoted = escaped = False
    for byte in data:
        if quoted:
            if escaped:
                escaped = False
            elif byte == 92:
                escaped = True
            elif byte == 34:
                quoted = False
        elif byte == 34:
            quoted = True
        elif byte in (91, 123):
            depth += 1
            if depth > MAX_DEPTH:
                raise SequenceLimitError("JSON nesting limit exceeded")
        elif byte in (93, 125):
            depth -= 1
            if depth < 0:
                raise SequenceError("Unbalanced JSON delimiters")


def _object(value, required, optional=()):
    if type(value) is not dict:
        raise SequenceError("Expected JSON object")
    missing = set(required) - value.keys()
    extra = value.keys() - set(required) - set(optional)
    if missing or extra:
        raise SequenceError(f"Unexpected object fields: missing={sorted(missing)}, extra={sorted(extra)}")
    return value


def _array(value, minimum, maximum):
    if type(value) is not list or not minimum <= len(value) <= maximum:
        raise SequenceError(f"Expected JSON array of {minimum}..{maximum} entries")
    return value


def _construct(kind, value, required):
    allowed = {field.name for field in fields(kind) if field.init}
    return kind(**_object(value, required, allowed - set(required)))


def _read_pattern(value):
    pattern = dict(_object(value, ("id", "length_ticks", "steps"),
                           ("swing_grid_ticks", "swing_ppm")))
    pattern["steps"] = tuple(_construct(Step, step, ("id", "tick", "slice_index"))
                             for step in _array(pattern["steps"], 0, MAX_PATTERN_STEPS))
    return Pattern(**pattern)


def parse_arrangement(data: bytes) -> Arrangement:
    """Parse a bounded UTF-8 plan; reject unknown fields, duplicates and NaN."""
    if type(data) is not bytes:
        raise SequenceError("Expected UTF-8 JSON bytes")
    if not 1 <= len(data) <= MAX_JSON_BYTES:
        raise SequenceLimitError("JSON plan exceeds size limit or is empty")
    _check_nesting(data)
    try:
        root = json.loads(data.decode("utf-8"), object_pairs_hook=_pairs,
                          parse_constant=_bad_constant, parse_int=_parse_int,
                          parse_float=_parse_float)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise SequenceError("Malformed UTF-8 JSON plan") from exc
    root = dict(_object(root, ("schema", "tempo", "end_tick", "patterns", "placements"),
                        ("seed", "tail_frames", "channels", "gain")))
    if root.pop("schema") != SCHEMA:
        raise SequenceError("Unsupported sample-sequence schema")
    tempo = _object(root["tempo"], ("ticks_per_quarter", "points"))
    points = tuple(_construct(TempoPoint, item, ("tick", "microseconds_per_quarter"))
                   for item in _array(tempo["points"], 1, 1024))
    root["tempo"] = TempoMap(tempo["ticks_per_quarter"], points)
    root["patterns"] = tuple(_read_pattern(item)
                             for item in _array(root["patterns"], 1, MAX_PATTERNS))
    root["placements"] = tuple(_construct(Placement, item, ("id", "pattern_id", "start_tick"))
                               for item in _array(root["placements"], 0, MAX_PLACEMENTS))
    return Arrangement(**root)


def _field_values(value, omit=()):
    return {field.name: getattr(value, field.name) for field in fields(value)
            if field.init and field.name not in omit}


def arrangement_record(arrangement: Arrangement) -> dict:
    if type(arrangement) is not Arrangement:
        raise SequenceError("Expected Arrangement")
    result = _field_values(arrangement, ("tempo", "patterns", "placements"))
    result["schema"] = SCHEMA
    result["tempo"] = {
        "ticks_per_quarter": arrangement.tempo.ticks_per_quarter,
        "points": [_field_values(point) for point in arrangement.tempo.points],
    }
    result["patterns"] = []
    for pattern in sorted(arrangement.patterns, key=lambda item: item.id):
        record = _field_values(pattern, ("steps",))
        record["steps"] = [_field_values(step) for step in sorted(pattern.steps, key=lambda item: item.id)]
        result["patterns"].append(record)
    result["placements"] = [_field_values(item) for item in sorted(arrangement.placements, key=lambda item: item.id)]
    return result


def canonical_bytes(value: dict) -> bytes:
    try:
        return (json.dumps(value, ensure_ascii=True, allow_nan=False, sort_keys=True,
                           separators=(",", ":")) + "\n").encode("ascii")
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        raise SequenceError("Value cannot be encoded as finite canonical JSON") from exc


def encode_arrangement(arrangement: Arrangement) -> bytes:
    data = canonical_bytes(arrangement_record(arrangement))
    if len(data) > MAX_JSON_BYTES:
        raise SequenceLimitError("Canonical plan exceeds JSON size limit")
    return data


def arrangement_sha256(arrangement: Arrangement) -> str:
    return sha256(encode_arrangement(arrangement)).hexdigest()


def schedule_record(compiled: CompiledSequence) -> dict:
    if type(compiled) is not CompiledSequence:
        raise SequenceError("Expected CompiledSequence")
    result = _field_values(compiled, ("triggers",))
    result["schema"] = "sonumio-sample-schedule-v1"
    result["triggers"] = []
    for trigger in compiled.triggers:
        entry = _field_values(trigger, ("tick",))
        entry["tick"] = [trigger.tick.numerator, trigger.tick.denominator]
        result["triggers"].append(entry)
    return result


def schedule_sha256(compiled: CompiledSequence) -> str:
    return sha256(canonical_bytes(schedule_record(compiled))).hexdigest()
