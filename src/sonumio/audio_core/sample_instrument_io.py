"""Strict versioned JSON interchange for instrument banks and performances."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256

from .errors import AudioLimitError
from .sample_instrument_compile import compile_instrument
from .sample_instrument_expression import NoteCurve, NoteCurvePoint, MAX_NOTE_CURVE_POINTS
from .sample_instrument_model import (
    MAX_CONTROL_LANES, MAX_CONTROL_POINTS, MAX_INSTRUMENT_ASSETS, MAX_INSTRUMENT_NOTES,
    MAX_INSTRUMENT_ZONES, MAX_INSTRUMENTS, InstrumentBank, InstrumentNote, InstrumentPart,
    InstrumentProgram, InstrumentRenderOptions, InstrumentScore, InstrumentZone,
    PerformanceLane, PerformancePoint, SampleLoop, VoiceEnvelope,
)
from .sample_sequence import SequenceError
from .sample_sequence_io import _array, _object, _parse_tempo
from .sample_sequence_project import SourceIdentity, _decode, _json

BANK_FORMAT = "sonumio-sample-instrument-bank-v1"
SCORE_FORMAT = "sonumio-sample-instrument-score-v1"
PROJECT_FORMAT = "sonumio-sample-instrument-project-v1"
MAX_BANK_JSON = 2 * 1024 * 1024
MAX_SCORE_JSON = 2 * 1024 * 1024
MAX_INSTRUMENT_JSON = MAX_BANK_JSON + MAX_SCORE_JSON + 4096


def _bounded_decode(data: bytes, maximum: int, label: str):
    if type(data) is not bytes or not 1 <= len(data) <= maximum:
        raise SequenceError(f"invalid bounded {label} JSON")
    return _decode(data)


def _bounded_encode(value: object, maximum: int, label: str) -> bytes:
    data = _json(value)
    if len(data) > maximum:
        raise AudioLimitError(f"{label} JSON exceeds byte budget")
    return data


def parse_zone(raw: object) -> InstrumentZone:
    obj = _object(raw, {"name", "source", "start", "stop"}, {
        "root_note", "key_low", "key_high", "velocity_low", "velocity_high",
        "tuning_cents", "gain", "pan", "envelope", "loop", "alternate_group",
        "reverse", "interpolation", "trigger", "choke_group", "choke_fade",
    }, "instrument zone")
    fields = dict(obj)
    if "envelope" in fields:
        fields["envelope"] = VoiceEnvelope(**_object(fields["envelope"], set(),
                                                    {"attack", "hold", "decay", "sustain", "release"}, "voice envelope"))
    if fields.get("loop") is not None:
        fields["loop"] = SampleLoop(**_object(fields["loop"], {"start", "stop"},
                                             {"mode", "crossfade", "release_mode"}, "sample loop"))
    return InstrumentZone(**fields)


def parse_program(raw: object) -> InstrumentProgram:
    obj = _object(raw, {"name", "zones"}, {"gain", "velocity_exponent", "bend_range_cents", "key_tuning_cents"}, "instrument program")
    zones = tuple(parse_zone(zone) for zone in _array(obj["zones"], MAX_INSTRUMENT_ZONES, "instrument zones"))
    return InstrumentProgram(**{**obj, "zones": zones, "key_tuning_cents": tuple(_array(obj.get("key_tuning_cents", []), 128, "key tuning offsets"))})


def parse_bank_object(raw: object) -> InstrumentBank:
    obj = _object(raw, {"format", "assets", "programs"}, set(), "instrument bank")
    if obj["format"] != BANK_FORMAT:
        raise SequenceError("unsupported instrument bank format")
    assets = tuple(SourceIdentity(**_object(asset, {"name", "sample_rate", "frames", "channels", "sha256"},
                                            set(), "instrument source"))
                   for asset in _array(obj["assets"], MAX_INSTRUMENT_ASSETS, "instrument assets"))
    programs = tuple(parse_program(program) for program in _array(obj["programs"], MAX_INSTRUMENTS, "instrument programs"))
    return InstrumentBank(assets, programs)


def bank_object(bank: InstrumentBank) -> dict:
    if type(bank) is not InstrumentBank:
        raise SequenceError("expected InstrumentBank")
    return {"format": BANK_FORMAT, **asdict(bank)}


def parse_bank(data: bytes) -> InstrumentBank:
    return parse_bank_object(_bounded_decode(data, MAX_BANK_JSON, "bank"))


def encode_bank(bank: InstrumentBank) -> bytes:
    return _bounded_encode(bank_object(bank), MAX_BANK_JSON, "bank")


def parse_note_curve(raw: object) -> NoteCurve:
    row = _object(raw, {"kind", "points"}, {"interpolation"}, "note expression curve")
    points = tuple(NoteCurvePoint(**_object(point, {"position_per_mille", "value"}, set(), "note curve point"))
                   for point in _array(row["points"], MAX_NOTE_CURVE_POINTS, "note curve points"))
    return NoteCurve(row["kind"], points, row.get("interpolation", "linear"))


def parse_note(raw: object) -> InstrumentNote:
    row = _object(raw, {"name", "part", "start_tick", "stop_tick", "key"},
                  {"velocity", "gain", "pan", "chance_per_mille", "curves"}, "instrument note")
    curves = tuple(parse_note_curve(curve) for curve in _array(row.get("curves", []), 3, "note curves"))
    return InstrumentNote(**{**row, "curves": curves})


def parse_part(raw: object) -> InstrumentPart:
    return InstrumentPart(**_object(raw, {"name", "program"}, {"gain", "pan", "transpose", "muted"}, "instrument part"))


def parse_lane(raw: object) -> PerformanceLane:
    obj = _object(raw, {"part", "control", "points"}, set(), "performance lane")
    points = tuple(PerformancePoint(**_object(point, {"tick", "value"}, set(), "performance point"))
                   for point in _array(obj["points"], MAX_CONTROL_POINTS, "performance points"))
    return PerformanceLane(obj["part"], obj["control"], points)


def parse_score_object(raw: object) -> InstrumentScore:
    obj = _object(raw, {"format", "tempo", "length_ticks", "parts", "notes"},
                  {"controls", "tail_frames", "seed"}, "instrument score")
    if obj["format"] != SCORE_FORMAT:
        raise SequenceError("unsupported instrument score format")
    parts = tuple(parse_part(part) for part in _array(obj["parts"], MAX_INSTRUMENTS, "instrument parts"))
    notes = tuple(parse_note(note) for note in _array(obj["notes"], MAX_INSTRUMENT_NOTES, "instrument notes"))
    controls = tuple(parse_lane(lane) for lane in _array(obj.get("controls", []), MAX_CONTROL_LANES, "performance lanes"))
    return InstrumentScore(_parse_tempo(obj["tempo"]), obj["length_ticks"], parts, notes, controls,
                           obj.get("tail_frames", 0), obj.get("seed", 0))


def score_object(score: InstrumentScore) -> dict:
    if type(score) is not InstrumentScore:
        raise SequenceError("expected InstrumentScore")
    return {"format": SCORE_FORMAT, **asdict(score)}


def encode_score(score: InstrumentScore) -> bytes:
    return _bounded_encode(score_object(score), MAX_SCORE_JSON, "score")


def parse_score(data: bytes) -> InstrumentScore:
    return parse_score_object(_bounded_decode(data, MAX_SCORE_JSON, "score"))


def parse_options(raw: object) -> InstrumentRenderOptions:
    return InstrumentRenderOptions(**_object(raw, set(), {"sample_rate", "channels", "master_gain", "allow_unmapped"}, "instrument options"))


@dataclass(frozen=True, slots=True)
class InstrumentProject:
    bank: InstrumentBank
    score: InstrumentScore
    options: InstrumentRenderOptions = InstrumentRenderOptions()

    def __post_init__(self) -> None:
        # This checks cross-document constraints and all scheduled geometry,
        # independently of opening or rendering any source audio.
        compile_instrument(self.bank, self.score, self.options)

    def as_object(self) -> dict:
        return {"format": PROJECT_FORMAT, "bank": bank_object(self.bank),
                "score": score_object(self.score), "options": asdict(self.options)}

    def encode(self) -> bytes:
        return _bounded_encode(self.as_object(), MAX_INSTRUMENT_JSON, "project")

    @property
    def sha256(self) -> str:
        return sha256(self.encode()).hexdigest()

    @property
    def bank_sha256(self) -> str:
        return sha256(encode_bank(self.bank)).hexdigest()

    @property
    def score_sha256(self) -> str:
        return sha256(encode_score(self.score)).hexdigest()


def parse_instrument_project(data: bytes) -> InstrumentProject:
    obj = _object(_bounded_decode(data, MAX_INSTRUMENT_JSON, "instrument project"),
                  {"format", "bank", "score"}, {"options"}, "instrument project")
    if obj["format"] != PROJECT_FORMAT:
        raise SequenceError("unsupported instrument project format")
    # Keep standalone bank and score byte budgets authoritative even when
    # someone embeds them in a larger project object.
    bank = parse_bank(_bounded_encode(obj["bank"], MAX_BANK_JSON, "bank"))
    score = parse_score(_bounded_encode(obj["score"], MAX_SCORE_JSON, "score"))
    return InstrumentProject(bank, score, parse_options(obj.get("options", {})))
