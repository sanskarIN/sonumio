"""Local, SHA-pinned WAV projects for the offline sample bank.

Project documents contain identifiers and digests, never filesystem paths.
The caller explicitly binds each ID to a trusted local WAV path. All source
bytes are verified by the existing packet reader before rendering.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path

from .contracts import check_rate
from .dither import QuantizationSettings
from .errors import AudioContractError
from .hashing import digest_audio, digest_file
from .sample_bank import (
    BankRenderPins, BankSource, BankSlice, SampleBank,
    MAX_BANK_SOURCES, MAX_BANK_SOURCE_BYTES, MAX_BANK_OUTPUT_BYTES,
    bind_bank, compile_bank, render_bank,
)
from .sample_slicer import SampleSlice
from .sample_bank_sequence import (
    Arrangement, MAX_SLICES, SequenceError, SequenceLimitError,
    bounded_tuple, identifier, integer, number,
)
from .sample_bank_sequence_cli import read_plan_bytes
from .sample_bank_sequence_io import (
    MAX_JSON_BYTES, _array, _bad_constant, _check_nesting,
    _object, _pairs, _parse_int, _parse_float, arrangement_record, arrangement_sha256,
    canonical_bytes, parse_arrangement, validate_digest,
)
from .wave_snapshot import read_verified_pcm
from .waveio import encode_wav_bytes, decode_wav_bytes
from ..atomic_cli_wav import publish_generated_wav

SCHEMA = "sonumio-sample-bank-project-v1"
MAX_OUTPUT_WAV_BYTES = MAX_BANK_OUTPUT_BYTES + 44


@dataclass(frozen=True, slots=True)
class FileSource:
    id: str
    wav_sha256: str
    gain: float = 1.0
    pcm_sha256: str | None = None

    def __post_init__(self):
        identifier(self.id, "source ID")
        validate_digest(self.wav_sha256)
        if self.pcm_sha256 is not None:
            validate_digest(self.pcm_sha256)
        object.__setattr__(self, "gain", number(self.gain, "source gain", 0, 1))


@dataclass(frozen=True, slots=True)
class ExportFormat:
    bits: int = 16
    dither_seed: int | None = None

    def __post_init__(self):
        self.settings()

    def settings(self):
        return QuantizationSettings(bits=self.bits, dither=self.dither_seed is not None,
                                    seed=self.dither_seed)

    def record(self):
        return {"bits": self.bits, "dither_seed": self.dither_seed}


@dataclass(frozen=True, slots=True)
class BankProject:
    sample_rate: int
    sources: tuple[FileSource, ...]
    slices: tuple[BankSlice, ...]
    arrangement: Arrangement
    format: ExportFormat = ExportFormat()

    def __post_init__(self):
        check_rate(self.sample_rate)
        bounded_tuple(self.sources, FileSource, "file sources", 1, MAX_BANK_SOURCES)
        bounded_tuple(self.slices, BankSlice, "bank slices", 1, MAX_SLICES)
        if type(self.arrangement) is not Arrangement or type(self.format) is not ExportFormat:
            raise SequenceError("Expected arrangement and export format")
        ids = {source.id for source in self.sources}
        if len(ids) != len(self.sources):
            raise SequenceError("Duplicate project source ID")
        if {slot.source_id for slot in self.slices} != ids:
            raise SequenceError("Every project source must be referenced by a slice")
        if any(step.slice_index >= len(self.slices)
               for pattern in self.arrangement.patterns for step in pattern.steps):
            raise SequenceError("Arrangement references unknown project slot")


def project_record(project: BankProject) -> dict:
    if type(project) is not BankProject:
        raise SequenceError("Expected BankProject")
    return {
        "schema": SCHEMA,
        "sample_rate": project.sample_rate,
        "sources": [
            {"id": item.id, "wav_sha256": item.wav_sha256,
             "gain": item.gain, "pcm_sha256": item.pcm_sha256}
            for item in sorted(project.sources, key=lambda item: item.id)
        ],
        "slices": [
            {"source_id": slot.source_id, "start_frame": slot.span.start_frame,
             "stop_frame": slot.span.stop_frame, "label": slot.span.label}
            for slot in project.slices
        ],
        "arrangement": arrangement_record(project.arrangement),
        "format": project.format.record(),
    }


def encode_project(project: BankProject) -> bytes:
    data = canonical_bytes(project_record(project))
    if len(data) > MAX_JSON_BYTES:
        raise SequenceLimitError("Canonical project exceeds JSON budget")
    return data


def project_sha256(project: BankProject) -> str:
    return sha256(encode_project(project)).hexdigest()


def parse_project(data: bytes) -> BankProject:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_JSON_BYTES:
        raise SequenceLimitError("Expected bounded nonempty project bytes")
    _check_nesting(data)
    try:
        raw = json.loads(data.decode("utf-8"), object_pairs_hook=_pairs,
                         parse_constant=_bad_constant, parse_int=_parse_int,
                          parse_float=_parse_float)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise SequenceError("Malformed project JSON") from exc
    root = _object(raw, ("schema", "sample_rate", "sources", "slices", "arrangement"),
                   ("format",))
    if root["schema"] != SCHEMA:
        raise SequenceError("Unsupported sample bank project schema")
    sources = tuple(FileSource(**_object(item, ("id", "wav_sha256"), ("gain", "pcm_sha256")))
                    for item in _array(root["sources"], 1, MAX_BANK_SOURCES))
    slots = []
    for item in _array(root["slices"], 1, MAX_SLICES):
        fields = dict(_object(item, ("source_id", "start_frame", "stop_frame"), ("label",)))
        source_id = fields.pop("source_id")
        slots.append(BankSlice(source_id, SampleSlice(**fields)))
    try:
        arrangement_bytes = canonical_bytes(root["arrangement"])
    except (TypeError, ValueError, OverflowError) as exc:
        raise SequenceError("Invalid nested arrangement JSON") from exc
    arrangement = parse_arrangement(arrangement_bytes)
    options = ExportFormat(**_object(root.get("format", {}), (), ("bits", "dither_seed")))
    return BankProject(root["sample_rate"], sources, tuple(slots), arrangement, options)


@dataclass(frozen=True, slots=True)
class LoadedProject:
    project: BankProject
    bank: SampleBank
    input_sha256: str
    source_records: tuple[dict, ...]


def source_paths(project: BankProject, bindings: dict) -> dict[str, Path]:
    if type(bindings) is not dict or any(type(key) is not str for key in bindings):
        raise SequenceError("Expected exact source ID to local path mapping")
    if set(bindings) != {source.id for source in project.sources}:
        raise SequenceError("Source bindings must match project IDs exactly")
    result = {}
    for key, value in bindings.items():
        if not isinstance(value, (str, Path)) or not str(value):
            raise SequenceError("Invalid source path")
        if isinstance(value, str) and "\x00" in value:
            raise SequenceError("Invalid source path")
        result[key] = Path(value)
    return result


def load_project(path, *, bindings: dict, expected_sha256: str | None = None,
                 packet_frames: int = 8192) -> LoadedProject:
    integer(packet_frames, "packet frames", 1, 65536)
    data, raw_digest = read_plan_bytes(Path(path), expected_sha256=expected_sha256)
    project = parse_project(data)
    paths = source_paths(project, bindings)
    sources = []
    records = []
    remaining = MAX_BANK_SOURCE_BYTES
    for item in sorted(project.sources, key=lambda item: item.id):
        if remaining < 4:
            raise SequenceLimitError("Project exceeds total source PCM budget")
        snapshot = read_verified_pcm(paths[item.id], expected_sha256=item.wav_sha256,
                                     packet_frames=packet_frames, maximum_pcm_bytes=remaining)
        audio = snapshot.audio
        remaining -= audio.spec.byte_count
        if audio.sample_rate != project.sample_rate:
            raise SequenceError("Source sample rate differs from project clock")
        digest = digest_audio(audio)
        if item.pcm_sha256 is not None and digest != item.pcm_sha256:
            raise SequenceError("Decoded source PCM SHA-256 mismatch")
        sources.append(BankSource(item.id, audio, item.gain, digest))
        records.append({"id": item.id, **snapshot.as_dict(), "pcm_sha256": digest})
    return LoadedProject(project, SampleBank(tuple(sources), project.slices),
                         raw_digest, tuple(records))


def _expect(actual: str, expected: str | None, name: str):
    if expected is not None and actual != validate_digest(expected):
        raise SequenceError(f"{name} SHA-256 mismatch")


def inspect_project(loaded: LoadedProject, *, pins: BankRenderPins | None = None) -> dict:
    if type(loaded) is not LoadedProject:
        raise SequenceError("Expected LoadedProject")
    if pins is None:
        pins = BankRenderPins()
    if type(pins) is not BankRenderPins or pins.output_pcm is not None:
        raise SequenceError("Inspection cannot verify output PCM")
    project = loaded.project
    binding = bind_bank(loaded.bank)
    schedule = compile_bank(loaded.bank, project.arrangement)
    arrangement_digest = arrangement_sha256(project.arrangement)
    _expect(binding.digest, pins.bank, "Bank")
    _expect(schedule.digest, pins.schedule, "Schedule")
    _expect(arrangement_digest, pins.arrangement, "Arrangement")
    return {
        "schema": "sonumio-sample-bank-inspection-v1",
        "project_bytes_sha256": loaded.input_sha256,
        "project_sha256": project_sha256(project),
        "arrangement_sha256": arrangement_digest,
        "bank_sha256": binding.digest,
        "schedule_sha256": schedule.digest,
        "sources": list(loaded.source_records),
        "format": project.format.record(),
        "schedule": schedule.as_dict(),
        "source_audio_verified": True,
        "audio_rendered": False,
    }


@dataclass(frozen=True, slots=True)
class ProjectRender:
    wav: bytes
    receipt: dict


def render_project(loaded: LoadedProject, *, pins: BankRenderPins | None = None,
                   expected_wav_sha256: str | None = None) -> ProjectRender:
    if type(loaded) is not LoadedProject:
        raise SequenceError("Expected LoadedProject")
    if expected_wav_sha256 is not None:
        validate_digest(expected_wav_sha256)
    result = render_bank(loaded.bank, loaded.project.arrangement, pins=pins)
    # Quantization must not silently clip an overrange floating mix.
    if result.output_peak > 1:
        raise SequenceError("Mix exceeds normalized PCM range; reduce project gain")
    encoded = encode_wav_bytes(result.audio, settings=loaded.project.format.settings())
    if len(encoded) > MAX_OUTPUT_WAV_BYTES:
        raise SequenceLimitError("Project WAV exceeds output byte budget")
    output_digest = sha256(encoded).hexdigest()
    _expect(output_digest, expected_wav_sha256, "Output WAV")
    decoded = decode_wav_bytes(encoded)
    receipt = {
        "schema": "sonumio-sample-bank-project-render-v1",
        "project_bytes_sha256": loaded.input_sha256,
        "project_sha256": project_sha256(loaded.project),
        "sources": list(loaded.source_records),
        "format": loaded.project.format.record(),
        "render": result.receipt(),
        "wav_sha256": output_digest,
        "wav_bytes": len(encoded),
        "decoded_output_pcm_sha256": digest_audio(decoded),
        "source_audio_verified": True,
        "audio_rendered": True,
    }
    receipt["receipt_sha256"] = sha256(canonical_bytes(receipt)).hexdigest()
    return ProjectRender(encoded, receipt)


def _distinct(destination: Path, inputs: tuple[Path, ...]):
    for source in inputs:
        if destination.resolve() == source.resolve():
            raise SequenceError("Output must differ from all input files")
        try:
            if os.path.samefile(destination, source):
                raise SequenceError("Output aliases an input file")
        except FileNotFoundError:
            pass


def export_project(path, destination, *, bindings: dict, expected_sha256: str | None = None,
                   pins: BankRenderPins | None = None, expected_wav_sha256: str | None = None,
                   overwrite: bool = False, create_parent: bool = False,
                   packet_frames: int = 8192) -> dict:
    if type(overwrite) is not bool or type(create_parent) is not bool:
        raise SequenceError("Invalid export flags")
    target = Path(destination)
    if target.suffix.lower() != ".wav":
        raise SequenceError("Project output must end in .wav")
    loaded = load_project(path, bindings=bindings, expected_sha256=expected_sha256,
                          packet_frames=packet_frames)
    paths = (Path(path), *source_paths(loaded.project, bindings).values())
    _distinct(target, paths)
    result = render_project(loaded, pins=pins, expected_wav_sha256=expected_wav_sha256)
    _distinct(target, paths)
    published = publish_generated_wav(target, result.wav, overwrite=overwrite,
                                     create_parent=create_parent,
                                     expected_sha256=result.receipt["wav_sha256"])
    if published.wav_sha256 != result.receipt["wav_sha256"]:
        raise RuntimeError("Published WAV digest disagrees with rendered bytes")
    return result.receipt


def verify_project_wav(path, output, *, bindings: dict, expected_sha256: str | None = None,
                       expected_wav_sha256: str | None = None,
                       pins: BankRenderPins | None = None, packet_frames: int = 8192) -> dict:
    """Re-render from independently supplied source files and compare output bytes."""
    loaded = load_project(path, bindings=bindings, expected_sha256=expected_sha256,
                          packet_frames=packet_frames)
    result = render_project(loaded, pins=pins, expected_wav_sha256=expected_wav_sha256)
    actual = digest_file(output, max_bytes=MAX_OUTPUT_WAV_BYTES)
    _expect(actual, result.receipt["wav_sha256"], "Existing WAV")
    return result.receipt
