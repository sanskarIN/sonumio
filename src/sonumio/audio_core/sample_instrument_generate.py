"""Build playable multisample banks from original procedural timbre recipes.

The bank generator plans every source before allocating PCM. Harmonic and
resonant partial frequencies are bounded both by the source clock and the
highest mapped note at the declared target output clock, including bend.
Broadband noise still needs an appropriate playback filter; no alias-free
or neural-model quality claim is made.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Mapping

from .contracts import AudioBuffer, check_rate
from .errors import AudioLimitError
from .sample_instrument_authoring import MultisamplePlan, SampleCapture, author_multisample, bind_authored_programs, partition_anchors
from .sample_instrument_compile import MAX_PLAYBACK_RATIO, MIN_PLAYBACK_RATIO
from .sample_instrument_io import InstrumentProject
from .sample_instrument_model import (MAX_INSTRUMENT_ASSET_BYTES, MAX_INSTRUMENT_ASSETS, InstrumentBank,
    InstrumentRenderOptions, InstrumentScore, VoiceEnvelope)
from .sample_instrument_periodic import (HarmonicPartial, PeriodSearch, PeriodicTimbre, choose_period,
    note_frequency, periodic_preflight, render_periodic_source)
from .sample_instrument_sinc import MAX_SINC_RATIO, SINC_MODES
from .sample_instrument_transient import (NoiseBurst, ResonantPartial, TransientTimbre,
    render_transient_source, transient_preflight)
from .sample_sequence import SequenceError, _integer, _label, _number, _tuple
from .sample_sequence_io import _array, _object
from .sample_sequence_project import _decode, _json

FORMAT = "sonumio-generated-instrument-plan-v1"
MAX_GENERATION_JSON = 1024 * 1024
MAX_GENERATION_WORK = 60_000_000
MAX_PERIOD_SEARCH_WORK = 2_000_000


@dataclass(frozen=True, slots=True)
class GeneratedCapture:
    name: str
    root_note: int
    velocity: int
    timbre: PeriodicTimbre | TransientTimbre
    envelope: VoiceEnvelope = VoiceEnvelope()
    gain: float = 1.
    pan: float = 0.
    interpolation: str = "sinc16"

    def __post_init__(self) -> None:
        _label(self.name, "generated capture name")
        _integer(self.root_note, "generated root note", 0, 127)
        _integer(self.velocity, "generated capture velocity", 1, 127)
        if type(self.timbre) not in (PeriodicTimbre, TransientTimbre):
            raise SequenceError("expected periodic or transient timbre")
        if type(self.envelope) is not VoiceEnvelope:
            raise SequenceError("expected generated capture envelope")
        _number(self.gain, "generated capture gain", 0, 2)
        _number(self.pan, "generated capture pan", -1, 1)
        if self.interpolation not in ("nearest", "linear", *SINC_MODES):
            raise SequenceError("unsupported generated capture interpolation")


@dataclass(frozen=True, slots=True)
class GeneratedProgramPlan:
    name: str
    captures: tuple[GeneratedCapture, ...]
    source_rate: int = 24000
    target_rate: int = 24000
    key_low: int = 36
    key_high: int = 84
    velocity_low: int = 1
    velocity_high: int = 127
    concert_a: float = 440.
    gain: float = 1.
    velocity_exponent: float = 1.
    bend_range_cents: float = 200.
    search: PeriodSearch = PeriodSearch()

    def __post_init__(self) -> None:
        _label(self.name, "generated program name")
        _tuple(self.captures, GeneratedCapture, "generated captures", 1, MAX_INSTRUMENT_ASSETS)
        if len({capture.name for capture in self.captures}) != len(self.captures):
            raise SequenceError("duplicate generated capture identity")
        check_rate(self.source_rate)
        check_rate(self.target_rate)
        _integer(self.key_low, "generated low key", 0, 127)
        _integer(self.key_high, "generated high key", self.key_low, 127)
        _integer(self.velocity_low, "generated low velocity", 1, 127)
        _integer(self.velocity_high, "generated high velocity", self.velocity_low, 127)
        if any(not self.key_low <= capture.root_note <= self.key_high
               or not self.velocity_low <= capture.velocity <= self.velocity_high for capture in self.captures):
            raise SequenceError("generated capture anchor lies outside mapping")
        _number(self.concert_a, "concert A", 400, 480)
        _number(self.gain, "program gain", 0, 2)
        _number(self.velocity_exponent, "velocity exponent", 0, 4)
        _number(self.bend_range_cents, "bend range", 0, 2400)
        if type(self.search) is not PeriodSearch:
            raise SequenceError("expected period search")
        search_work = sum(type(capture.timbre) is PeriodicTimbre for capture in self.captures) * (
            self.search.maximum_frames - self.search.minimum_frames + 1)
        if search_work > MAX_PERIOD_SEARCH_WORK:
            raise AudioLimitError("combined generated period searches exceed budget")

    def encode(self) -> bytes:
        obj = {"format": FORMAT, **asdict(self)}
        for row, capture in zip(obj["captures"], self.captures):
            row["kind"] = "periodic" if type(capture.timbre) is PeriodicTimbre else "transient"
        data = _json(obj)
        if len(data) > MAX_GENERATION_JSON:
            raise AudioLimitError("generated instrument JSON exceeds budget")
        return data


@dataclass(frozen=True, slots=True)
class CaptureGeometry:
    name: str
    kind: str
    key_low: int
    key_high: int
    frames: int
    channels: int
    bytes_needed: int
    work: int
    tuning_cents: float
    maximum_partial_hz: float
    minimum_ratio: float
    maximum_ratio: float
    included_partials: int
    omitted_partials: int


@dataclass(frozen=True, slots=True)
class GeneratedBankResult:
    plan: GeneratedProgramPlan
    bank: InstrumentBank
    sources: Mapping[str, AudioBuffer]
    geometries: tuple[CaptureGeometry, ...]
    source_reports: tuple[dict, ...]

    def project(self, score: InstrumentScore, *, channels: int = 2, master_gain: float = .5,
                allow_unmapped: bool = False) -> InstrumentProject:
        return InstrumentProject(self.bank, score, InstrumentRenderOptions(
            self.plan.target_rate, channels, master_gain, allow_unmapped))

    def summary(self) -> dict:
        return {"protocol": "sonumio-generated-instrument-bank-v1", "program": self.plan.name,
                "source_rate": self.plan.source_rate, "target_rate": self.plan.target_rate,
                "captures": [asdict(row) for row in self.geometries], "sources": list(self.source_reports),
                "pcm_bytes": sum(row.bytes_needed for row in self.geometries),
                "original_procedural_pcm": True, "model_inference": False,
                "all_bandwidth_limits_refer_to_declared_target_clock": True}


def inspect_generated_program(plan: GeneratedProgramPlan) -> tuple[CaptureGeometry, ...]:
    if type(plan) is not GeneratedProgramPlan:
        raise SequenceError("expected generated program plan")
    anchors = tuple(sorted({capture.root_note for capture in plan.captures}))
    spans = {root: (lo, hi) for root, lo, hi in partition_anchors(anchors, plan.key_low, plan.key_high)}
    rows = []
    total_bytes = total_work = 0
    for capture in sorted(plan.captures, key=lambda item: item.name):
        lo, hi = spans[capture.root_note]
        timbre = capture.timbre
        periodic = type(timbre) is PeriodicTimbre
        tuning = 0.
        if periodic:
            period = choose_period(note_frequency(capture.root_note, plan.concert_a), plan.source_rate, plan.search)
            tuning = period.tuning_cents
        pitch_low = 2. ** ((100 * (lo - capture.root_note) + tuning - plan.bend_range_cents) / 1200.)
        pitch_high = 2. ** ((100 * (hi - capture.root_note) + tuning + plan.bend_range_cents) / 1200.)
        low_ratio, high_ratio = plan.source_rate / plan.target_rate * pitch_low, plan.source_rate / plan.target_rate * pitch_high
        max_ratio = MAX_SINC_RATIO if capture.interpolation in SINC_MODES else MAX_PLAYBACK_RATIO
        if low_ratio < MIN_PLAYBACK_RATIO or high_ratio > max_ratio:
            raise SequenceError(f"generated capture mapping exceeds playback ratio: {capture.name}")
        cap = min(plan.source_rate * .475, plan.target_rate * .475 / pitch_high)
        if periodic:
            _, included, omitted, frames = periodic_preflight(timbre, plan.source_rate, capture.root_note,
                capture.velocity, plan.search, concert_a=plan.concert_a, maximum_harmonic_hz=cap)
            work = frames * timbre.channels * len(included)
        else:
            _, included, omitted = transient_preflight(timbre, plan.source_rate, capture.root_note,
                capture.velocity, concert_a=plan.concert_a, maximum_partial_hz=cap)
            frames = timbre.frames
            work = frames * timbre.channels * len(included)
            if timbre.noise is not None:
                work += timbre.noise.frames * timbre.channels * (2 + int(timbre.noise.lowpass_hz is not None) + int(timbre.noise.highpass_hz is not None))
        size = frames * timbre.channels * 4
        total_bytes += size
        total_work += work
        if total_bytes > MAX_INSTRUMENT_ASSET_BYTES or total_work > MAX_GENERATION_WORK:
            raise AudioLimitError("generated bank exceeds combined synthesis budget")
        rows.append(CaptureGeometry(capture.name, "periodic" if periodic else "transient", lo, hi,
                                    frames, timbre.channels, size, work, tuning, cap, low_ratio, high_ratio,
                                    len(included), len(omitted)))
    return tuple(rows)


def generate_program(plan: GeneratedProgramPlan) -> GeneratedBankResult:
    geometries = inspect_generated_program(plan)
    mapping = {capture.name: capture for capture in plan.captures}
    sources = {}
    authored = []
    reports = []
    for geometry in geometries:
        capture = mapping[geometry.name]
        if geometry.kind == "periodic":
            result = render_periodic_source(capture.timbre, plan.source_rate, capture.root_note, capture.velocity,
                plan.search, concert_a=plan.concert_a, maximum_harmonic_hz=geometry.maximum_partial_hz)
            loop = result.loop
        else:
            result = render_transient_source(capture.timbre, plan.source_rate, capture.root_note, capture.velocity,
                concert_a=plan.concert_a, maximum_partial_hz=geometry.maximum_partial_hz)
            loop = None
        if result.audio.frames != geometry.frames or result.audio.channels != geometry.channels:
            raise SequenceError("generated capture differs from preflight geometry")
        sources[capture.name] = result.audio
        authored.append(SampleCapture(capture.name, capture.name, capture.root_note, capture.velocity, 0,
            result.audio.frames, geometry.tuning_cents, capture.gain, capture.pan, capture.envelope,
            loop, False, capture.interpolation))
        reports.append({"name": capture.name, **result.summary()})
    program = author_multisample(MultisamplePlan(plan.name, tuple(authored), plan.key_low, plan.key_high,
        plan.velocity_low, plan.velocity_high, plan.gain, plan.velocity_exponent, plan.bend_range_cents))
    bank = bind_authored_programs((program,), sources)
    return GeneratedBankResult(plan, bank.bank, MappingProxyType(dict(bank.sources)), geometries, tuple(reports))


def _parse_periodic(raw: object) -> PeriodicTimbre:
    obj = _object(raw, {"partials"}, {"attack_frames", "decay_frames", "channels", "gain", "peak_target"}, "periodic timbre")
    partials = tuple(HarmonicPartial(**_object(row, {"harmonic", "amplitude"},
        {"sustain", "velocity_exponent", "phase_cycles", "stereo_phase_cycles"}, "harmonic partial"))
        for row in _array(obj["partials"], 128, "harmonic partials"))
    return PeriodicTimbre(**{**obj, "partials": partials})


def _parse_transient(raw: object) -> TransientTimbre:
    obj = _object(raw, {"frames", "partials"}, {"noise", "channels", "gain", "end_fade_frames", "peak_target"}, "transient timbre")
    partials = tuple(ResonantPartial(**_object(row, {"ratio", "amplitude", "decay_frames"},
        {"rise_frames", "velocity_exponent", "phase_cycles", "stereo_phase_cycles"}, "resonant partial"))
        for row in _array(obj["partials"], 64, "resonant partials"))
    noise = obj.get("noise")
    if noise is not None:
        noise = NoiseBurst(**_object(noise, {"seed", "frames", "amplitude", "decay_frames"},
            {"rise_frames", "lowpass_hz", "highpass_hz", "velocity_exponent", "stereo"}, "noise burst"))
    return TransientTimbre(**{**obj, "partials": partials, "noise": noise})


def parse_generation_plan(data: bytes) -> GeneratedProgramPlan:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_GENERATION_JSON:
        raise AudioLimitError("generated instrument plan exceeds byte budget")
    obj = _object(_decode(data), {"format", "name", "captures"}, {"source_rate", "target_rate", "key_low", "key_high",
        "velocity_low", "velocity_high", "concert_a", "gain", "velocity_exponent", "bend_range_cents", "search"}, "generated program")
    if obj["format"] != FORMAT:
        raise SequenceError("unsupported generated program format")
    captures = []
    for raw in _array(obj["captures"], MAX_INSTRUMENT_ASSETS, "generated captures"):
        row = _object(raw, {"name", "root_note", "velocity", "kind", "timbre"}, {"envelope", "gain", "pan", "interpolation"}, "generated capture")
        if row["kind"] == "periodic":
            timbre = _parse_periodic(row["timbre"])
        elif row["kind"] == "transient":
            timbre = _parse_transient(row["timbre"])
        else:
            raise SequenceError("unsupported generated capture kind")
        envelope = VoiceEnvelope(**_object(row.get("envelope", {}), set(), {"attack", "hold", "decay", "sustain", "release"}, "capture envelope"))
        captures.append(GeneratedCapture(**{**{key: value for key, value in row.items() if key not in ("kind", "timbre", "envelope")},
                                            "timbre": timbre, "envelope": envelope}))
    search = PeriodSearch(**_object(obj.get("search", {}), set(), {"minimum_frames", "maximum_frames", "tolerance_cents"}, "period search"))
    return GeneratedProgramPlan(**{**{key: value for key, value in obj.items() if key not in ("format", "captures", "search")},
                                   "captures": tuple(captures), "search": search})
