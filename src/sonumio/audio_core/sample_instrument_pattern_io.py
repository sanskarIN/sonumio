"""Strict portable pattern-plan interchange for pitched instruments."""
from __future__ import annotations

from dataclasses import asdict

from .errors import AudioLimitError
from .sample_instrument_io import parse_lane, parse_note, parse_part, parse_note_curve
from .sample_instrument_model import MAX_CONTROL_LANES, MAX_CONTROL_POINTS, MAX_INSTRUMENTS, MAX_INSTRUMENT_NOTES, PerformancePoint
from .sample_instrument_pattern import (MAX_PATTERNS, MAX_PATTERN_NOTES, MAX_PATTERN_PLACEMENTS,
    InstrumentPattern, InstrumentPatternPlacement, InstrumentPatternPlan, PatternControl, PatternNote)
from .sample_sequence import SequenceError
from .sample_sequence_io import _array, _object, _parse_tempo
from .sample_sequence_project import _decode, _json

FORMAT = "sonumio-instrument-pattern-plan-v1"
MAX_PATTERN_JSON = 2 * 1024 * 1024


def parse_pattern_note(raw: object) -> PatternNote:
    row = _object(raw, {"name", "start_tick", "stop_tick", "key"},
        {"velocity", "gain", "pan", "chance_per_mille", "curves"}, "local pattern note")
    return PatternNote(**{**row, "curves": tuple(parse_note_curve(curve) for curve in
        _array(row.get("curves", []), 3, "pattern note curves"))})


def parse_pattern_control(raw: object) -> PatternControl:
    row = _object(raw, {"control", "points"}, set(), "local pattern control")
    points = tuple(PerformancePoint(**_object(point, {"tick", "value"}, set(), "pattern controller point"))
                   for point in _array(row["points"], MAX_CONTROL_POINTS, "local controller points"))
    return PatternControl(row["control"], points)


def parse_pattern(raw: object) -> InstrumentPattern:
    row = _object(raw, {"name", "length_ticks"}, {"notes", "controls"}, "instrument pattern")
    notes = tuple(parse_pattern_note(note) for note in _array(row.get("notes", []), MAX_PATTERN_NOTES, "local notes"))
    controls = tuple(parse_pattern_control(lane) for lane in _array(row.get("controls", []), 4, "local controllers"))
    return InstrumentPattern(row["name"], row["length_ticks"], notes, controls)


def parse_placement(raw: object) -> InstrumentPatternPlacement:
    return InstrumentPatternPlacement(**_object(raw, {"name", "pattern", "part", "tick"},
        {"repeats", "stride_ticks", "transpose", "velocity_percent", "gain", "pan", "muted"}, "instrument pattern placement"))


def parse_instrument_patterns(data: bytes) -> InstrumentPatternPlan:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_PATTERN_JSON:
        raise AudioLimitError("invalid bounded instrument pattern JSON")
    row = _object(_decode(data), {"format", "tempo", "length_ticks", "parts", "patterns", "placements"},
        {"base_notes", "base_controls", "tail_frames", "seed"}, "instrument pattern plan")
    if row["format"] != FORMAT:
        raise SequenceError("unsupported instrument pattern plan format")
    return InstrumentPatternPlan(_parse_tempo(row["tempo"]), row["length_ticks"],
        tuple(parse_part(part) for part in _array(row["parts"], MAX_INSTRUMENTS, "parts")),
        tuple(parse_pattern(pattern) for pattern in _array(row["patterns"], MAX_PATTERNS, "patterns")),
        tuple(parse_placement(placement) for placement in _array(row["placements"], MAX_PATTERN_PLACEMENTS, "placements")),
        tuple(parse_note(note) for note in _array(row.get("base_notes", []), MAX_INSTRUMENT_NOTES, "base notes")),
        tuple(parse_lane(lane) for lane in _array(row.get("base_controls", []), MAX_CONTROL_LANES, "base controls")),
        row.get("tail_frames", 0), row.get("seed", 0))


def encode_instrument_patterns(plan: InstrumentPatternPlan) -> bytes:
    if type(plan) is not InstrumentPatternPlan:
        raise SequenceError("expected instrument pattern plan")
    data = _json({"format": FORMAT, **asdict(plan)})
    if len(data) > MAX_PATTERN_JSON:
        raise AudioLimitError("instrument pattern JSON exceeds byte budget")
    return data
