"""Versioned explicit source-capture plans for portable instrument authoring."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping

from .contracts import AudioBuffer
from .errors import AudioLimitError
from .sample_instrument_authoring import MultisamplePlan, SampleCapture, author_multisample, bind_authored_programs
from .sample_instrument_io import InstrumentProject, parse_zone
from .sample_instrument_model import MAX_INSTRUMENTS, MAX_INSTRUMENT_ZONES, InstrumentRenderOptions, InstrumentScore
from .sample_sequence import SequenceError, _tuple
from .sample_sequence_io import _array, _object
from .sample_sequence_project import _decode, _json

FORMAT = "sonumio-multisample-authoring-v1"
MAX_AUTHORING_BYTES = 1024 * 1024


def parse_capture(raw: object) -> SampleCapture:
    row = _object(raw, {"name", "source", "root_note", "velocity", "start", "stop"},
        {"tuning_cents", "gain", "pan", "envelope", "loop", "reverse", "interpolation", "trigger", "choke_group", "choke_fade"}, "sample capture")
    zone = parse_zone({key: value for key, value in row.items() if key != "velocity"})
    return SampleCapture(zone.name, zone.source, zone.root_note, row["velocity"], zone.start, zone.stop,
                         zone.tuning_cents, zone.gain, zone.pan, zone.envelope, zone.loop, zone.reverse, zone.interpolation, zone.trigger, zone.choke_group, zone.choke_fade)


def parse_multisample_plan(raw: object) -> MultisamplePlan:
    row = _object(raw, {"name", "captures"}, {"key_low", "key_high", "velocity_low", "velocity_high", "gain",
        "velocity_exponent", "bend_range_cents"}, "multisample program")
    captures = tuple(parse_capture(capture) for capture in _array(row["captures"], MAX_INSTRUMENT_ZONES, "captures"))
    return MultisamplePlan(**{**row, "captures": captures})


@dataclass(frozen=True, slots=True)
class InstrumentAuthoringPlan:
    programs: tuple[MultisamplePlan, ...]

    def __post_init__(self) -> None:
        _tuple(self.programs, MultisamplePlan, "authored programs", 1, MAX_INSTRUMENTS)
        if len({program.name for program in self.programs}) != len(self.programs):
            raise SequenceError("duplicate authored program")

    @property
    def source_names(self) -> tuple[str, ...]:
        return tuple(sorted({capture.source for program in self.programs for capture in program.captures}))

    def encode(self) -> bytes:
        data = _json({"format": FORMAT, "programs": [asdict(program) for program in self.programs]})
        if len(data) > MAX_AUTHORING_BYTES:
            raise AudioLimitError("instrument authoring plan exceeds byte budget")
        return data

    def project(self, score: InstrumentScore, sources: Mapping[str, AudioBuffer],
                options: InstrumentRenderOptions) -> InstrumentProject:
        bound = bind_authored_programs(tuple(author_multisample(program) for program in self.programs), sources)
        return InstrumentProject(bound.bank, score, options)


def parse_instrument_authoring(data: bytes) -> InstrumentAuthoringPlan:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_AUTHORING_BYTES:
        raise AudioLimitError("invalid bounded instrument authoring JSON")
    row = _object(_decode(data), {"format", "programs"}, set(), "instrument authoring plan")
    if row["format"] != FORMAT:
        raise SequenceError("unsupported instrument authoring format")
    return InstrumentAuthoringPlan(tuple(parse_multisample_plan(program)
        for program in _array(row["programs"], MAX_INSTRUMENTS, "authored programs")))
