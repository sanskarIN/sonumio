"""Bounded Scala scale and keyboard mapping interchange for pitched samples.

Tuning offsets are absolute deviations from A4=440 equal temperament, not
intervals relative to a sample's root. Source recordings are still calibrated
against equal temperament; applying a table therefore retunes even a root key.
Scala files are data only. No filesystem includes or external synthesizers.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from hashlib import sha256
import math
import re

from .errors import AudioIntegrityError, AudioLimitError
from .sample_sequence import SequenceError, _integer, _number
from .sample_sequence_project import _sha

MAX_SCALE_BYTES = 64 * 1024
MAX_SCALE_DEGREES = 128
MAX_OFFSET_CENTS = 4800.
_RATIO = re.compile(r"[1-9][0-9]{0,11}(?:/[1-9][0-9]{0,11})?\Z")
_DECIMAL = re.compile(r"[+]?[0-9]{1,8}\.[0-9]{0,10}\Z")
_INT = re.compile(r"-?[0-9]{1,6}\Z")


def validate_tuning(table: tuple[float, ...]) -> None:
    if type(table) is not tuple or len(table) not in (0, 128):
        raise SequenceError("program tuning must be empty or contain all 128 MIDI key offsets")
    for value in table:
        _number(value, "key tuning offset", -MAX_OFFSET_CENTS, MAX_OFFSET_CENTS)


def key_offset(table: tuple[float, ...], key: int) -> float:
    return float(table[key]) if table else 0.


def _lines(data: bytes) -> list[str]:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_SCALE_BYTES:
        raise AudioLimitError("invalid bounded tuning file size")
    try:
        text = data.decode("utf-8-sig", errors="strict")
    except UnicodeDecodeError as exc:
        raise SequenceError("tuning file must be UTF-8") from exc
    if any(ord(c) < 32 and c not in '\t\r\n' for c in text):
        raise SequenceError("control character in tuning file")
    rows = [line.split('!', 1)[0].strip() for line in text.splitlines()]
    rows = [line for line in rows if line]
    if len(rows) > MAX_SCALE_DEGREES + 8 or any(len(line) > 512 for line in rows):
        raise AudioLimitError("tuning file exceeds structural limits")
    return rows


def _int(value: str, name: str, lo: int, hi: int) -> int:
    if not _INT.fullmatch(value):
        raise SequenceError(f"invalid {name}")
    return _integer(int(value), name, lo, hi)


def _interval(token: str) -> float:
    # Scala denotes a cents value with a decimal point, otherwise a ratio.
    # A bare integer is a ratio over one (e.g. 2 = one octave).
    if _DECIMAL.fullmatch(token):
        value = float(token)
    elif _RATIO.fullmatch(token):
        ratio = Fraction(token)
        value = 1200 * math.log2(ratio.numerator / ratio.denominator)
    else:
        raise SequenceError("unsupported Scala interval syntax")
    return _number(value, "Scala interval cents", 0.000001, 9600.)


@dataclass(frozen=True, slots=True)
class ScalaScale:
    description: str
    intervals: tuple[float, ...]
    source_sha256: str

    def __post_init__(self):
        if type(self.description) is not str or not 1 <= len(self.description) <= 512:
            raise SequenceError("invalid scale description")
        if type(self.intervals) is not tuple or not 1 <= len(self.intervals) <= MAX_SCALE_DEGREES:
            raise SequenceError("invalid scale degree count")
        for value in self.intervals:
            _number(value, "scale interval", 0.000001, 9600.)
        if any(a >= b for a, b in zip(self.intervals, self.intervals[1:])):
            raise SequenceError("supported scale intervals must strictly increase")
        _sha(self.source_sha256)

    @property
    def period(self) -> float:
        return self.intervals[-1]

    def degree_cents(self, degree: int) -> float:
        _integer(degree, "scale degree", -32768, 32768)
        periods, index = divmod(degree, len(self.intervals))
        return periods * self.period + (self.intervals[index - 1] if index else 0.)


def parse_scala_scale(data: bytes) -> ScalaScale:
    rows = _lines(data)
    if len(rows) < 3:
        raise SequenceError("incomplete Scala scale")
    count = _int(rows[1], "scale degree count", 1, MAX_SCALE_DEGREES)
    if len(rows) != count + 2:
        raise SequenceError("Scala degree count does not match file")
    return ScalaScale(rows[0], tuple(_interval(row.split()[0]) for row in rows[2:]), sha256(data).hexdigest())


@dataclass(frozen=True, slots=True)
class KeyboardMap:
    """Fully mapped repeating keyboard, optionally narrower than MIDI range.

    A map size of zero means one successive scale degree per MIDI key.
    Sparse 'x' entries are rejected: a cents table cannot silence a key.
    Keys outside first/last are not extrapolated without explicit consent.
    """
    first_key: int
    last_key: int
    middle_key: int
    reference_key: int
    reference_hz: float
    formal_period: int
    degrees: tuple[int, ...] = ()
    source_sha256: str | None = None

    def __post_init__(self):
        _integer(self.first_key, "first mapped key", 0, 127)
        _integer(self.last_key, "last mapped key", self.first_key, 127)
        _integer(self.middle_key, "middle key", 0, 127)
        _integer(self.reference_key, "reference key", self.first_key, self.last_key)
        _number(self.reference_hz, "reference frequency", 1., 30000.)
        _integer(self.formal_period, "formal period degree", 0, MAX_SCALE_DEGREES)
        if type(self.degrees) is not tuple or len(self.degrees) > MAX_SCALE_DEGREES:
            raise SequenceError("invalid keyboard map degree tuple")
        if self.degrees and self.formal_period == 0:
            raise SequenceError("nonempty keyboard map requires positive formal period")
        for degree in self.degrees:
            _integer(degree, "mapped degree", -128, 128)
        if self.source_sha256 is not None:
            _sha(self.source_sha256)

    def degree(self, key: int) -> int:
        _integer(key, "MIDI key", 0, 127)
        if not self.degrees:
            return key - self.middle_key
        period, index = divmod(key - self.middle_key, len(self.degrees))
        return period * self.formal_period + self.degrees[index]


def parse_keyboard_map(data: bytes) -> KeyboardMap:
    rows = _lines(data)
    if len(rows) < 7:
        raise SequenceError("incomplete Scala keyboard map")
    count = _int(rows[0], "keyboard map size", 0, MAX_SCALE_DEGREES)
    if len(rows) != 7 + count:
        raise SequenceError("keyboard map size does not match file")
    # Reject arbitrary float syntax and nonfinite inputs.
    if not re.fullmatch(r"[0-9]{1,8}(?:\.[0-9]{1,10})?", rows[5]):
        raise SequenceError("invalid keyboard reference frequency")
    if any(row.lower() == 'x' for row in rows[7:]):
        raise SequenceError("sparse keyboard maps are not supported")
    return KeyboardMap(_int(rows[1], "first mapped key", 0, 127), _int(rows[2], "last mapped key", 0, 127),
                       _int(rows[3], "middle key", 0, 127), _int(rows[4], "reference key", 0, 127),
                       float(rows[5]), _int(rows[6], "formal period", 0, MAX_SCALE_DEGREES),
                       tuple(_int(row, "mapped degree", -128, 128) for row in rows[7:]), sha256(data).hexdigest())


@dataclass(frozen=True, slots=True)
class TuningTable:
    offsets: tuple[float, ...]
    scale_sha256: str
    mapping_sha256: str | None
    reference_key: int
    reference_hz: float
    extrapolated_keys: int

    def __post_init__(self):
        validate_tuning(self.offsets)
        if len(self.offsets) != 128:
            raise SequenceError("tuning report needs a complete key table")
        _sha(self.scale_sha256)
        if self.mapping_sha256 is not None:
            _sha(self.mapping_sha256)
        _integer(self.reference_key, "reference key", 0, 127)
        _number(self.reference_hz, "reference frequency", 1., 30000.)
        _integer(self.extrapolated_keys, "extrapolated keys", 0, 127)

    def frequency(self, key: int) -> float:
        _integer(key, "MIDI key", 0, 127)
        return 440 * 2 ** ((100 * (key - 69) + self.offsets[key]) / 1200)

    def summary(self) -> dict:
        return {"protocol": "sonumio-instrument-tuning-v1", "scale_sha256": self.scale_sha256,
                "mapping_sha256": self.mapping_sha256, "reference_key": self.reference_key,
                "reference_hz": self.reference_hz, "extrapolated_keys": self.extrapolated_keys,
                "minimum_offset_cents": min(self.offsets), "maximum_offset_cents": max(self.offsets),
                "keys": [{"key": k, "offset_cents": value, "frequency_hz": self.frequency(k)}
                         for k, value in enumerate(self.offsets)], "pcm_modified": False}


def build_tuning(scale: ScalaScale, mapping: KeyboardMap | None = None, *,
                 extrapolate: bool = False) -> TuningTable:
    if type(scale) is not ScalaScale or (mapping is not None and type(mapping) is not KeyboardMap):
        raise SequenceError("expected Scala scale and optional keyboard map")
    if type(extrapolate) is not bool:
        raise SequenceError("extrapolation must be explicit Boolean")
    mapping = mapping or KeyboardMap(0, 127, 60, 69, 440., len(scale.intervals))
    outside = mapping.first_key + 127 - mapping.last_key
    if outside and not extrapolate:
        raise SequenceError("partial keyboard map requires explicit extrapolation")
    anchor = scale.degree_cents(mapping.degree(mapping.reference_key))
    reference_cents = 1200 * math.log2(mapping.reference_hz / 440.)
    offsets = []
    for key in range(128):
        cents = reference_cents + scale.degree_cents(mapping.degree(key)) - anchor - 100 * (key - 69)
        # Canonicalize numerical noise close to an exact equal-tempered key.
        offsets.append(0. if abs(cents) < 1e-10 else cents)
    return TuningTable(tuple(offsets), scale.source_sha256, mapping.source_sha256,
                       mapping.reference_key, mapping.reference_hz, outside)


def apply_program_tuning(project, program_name: str, tuning: TuningTable, *, expected_project_sha256: str):
    """Retune one program atomically; the full note compiler checks ratios."""
    from .sample_instrument_io import InstrumentProject
    from .sample_instrument_model import InstrumentBank
    from .sample_sequence import _label
    if type(project) is not InstrumentProject or type(tuning) is not TuningTable:
        raise SequenceError("expected instrument project and tuning table")
    _sha(expected_project_sha256)
    if project.sha256 != expected_project_sha256:
        raise AudioIntegrityError("stale tuning project checksum")
    _label(program_name, "tuned program")
    if program_name not in {p.name for p in project.bank.programs}:
        raise SequenceError("unknown tuned program")
    bank = InstrumentBank(project.bank.assets, tuple(replace(p, key_tuning_cents=tuning.offsets)
                          if p.name == program_name else p for p in project.bank.programs))
    return InstrumentProject(bank, project.score, project.options)
