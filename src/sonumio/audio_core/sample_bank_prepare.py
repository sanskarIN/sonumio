"""Build a path-free, source-pinned sample project from local WAV snapshots.

A prepared document binds the exact bytes that were decoded, not a
separate pathname hash. Preparation compiles the real source topology
and schedule without rendering or modifying audio files. The caller
remains responsible for choosing authorized local source material.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re

from .hashing import digest_audio
from .sample_bank import (
    BankSlice, BankSource, SampleBank, MAX_BANK_SOURCES, MAX_BANK_SOURCE_BYTES,
)
from .sample_bank_project import (
    BankProject, ExportFormat, FileSource, LoadedProject, encode_project, inspect_project,
)
from .sample_bank_sequence import (
    Arrangement, MAX_SLICES, SequenceError, SequenceLimitError,
    bounded_tuple, identifier, integer, number,
)
from .sample_bank_sequence_cli import read_plan_bytes
from .sample_bank_sequence_io import canonical_bytes, parse_arrangement, validate_digest
from .sample_slicer import SampleSlice
from .wave_snapshot import read_verified_pcm


@dataclass(frozen=True, slots=True)
class SourceCapture:
    id: str
    path: Path
    gain: float = 1.0
    expected_wav_sha256: str | None = None

    def __post_init__(self):
        identifier(self.id, "capture source ID")
        if not isinstance(self.path, Path):
            raise SequenceError("Capture source requires a local Path")
        if "\x00" in str(self.path):
            raise SequenceError("Invalid capture source path")
        object.__setattr__(self, "gain", number(self.gain, "capture source gain", 0, 1))
        if self.expected_wav_sha256 is not None:
            validate_digest(self.expected_wav_sha256)


@dataclass(frozen=True, slots=True)
class PreparedBank:
    project: BankProject
    inspection: dict
    arrangement_bytes_sha256: str

    @property
    def document(self):
        return encode_project(self.project)

    def receipt(self):
        body = {
            "schema": "sonumio-sample-bank-preparation-v1",
            "arrangement_bytes_sha256": self.arrangement_bytes_sha256,
            "project_bytes_sha256": sha256(self.document).hexdigest(),
            "inspection": self.inspection,
            "audio_rendered": False,
            "files_modified": False,
        }
        return dict(body, receipt_sha256=sha256(canonical_bytes(body)).hexdigest())


def prepare_bank(arrangement: Arrangement, sources: tuple[SourceCapture, ...],
                 slots: tuple[BankSlice, ...], *,
                 arrangement_bytes_sha256: str,
                 format: ExportFormat = ExportFormat(),
                 packet_frames: int = 8192) -> PreparedBank:
    """Capture all inputs, bind both WAV and PCM digests, and preflight."""
    if type(arrangement) is not Arrangement or type(format) is not ExportFormat:
        raise SequenceError("Expected arrangement and export format")
    validate_digest(arrangement_bytes_sha256)
    integer(packet_frames, "packet frames", 1, 65536)
    bounded_tuple(sources, SourceCapture, "capture sources", 1, MAX_BANK_SOURCES)
    bounded_tuple(slots, BankSlice, "capture slices", 1, MAX_SLICES)
    ids = {item.id for item in sources}
    if len(ids) != len(sources):
        raise SequenceError("Duplicate capture source ID")
    if ids != {slot.source_id for slot in slots}:
        raise SequenceError("Capture bindings must match all slice source IDs")
    if any(step.slice_index >= len(slots) for pattern in arrangement.patterns
           for step in pattern.steps):
        raise SequenceError("Arrangement references an undeclared capture slot")
    remaining = MAX_BANK_SOURCE_BYTES
    specs = []
    bank_sources = []
    records = []
    rate = None
    for source in sorted(sources, key=lambda item: item.id):
        if remaining < 4:
            raise SequenceLimitError("Capture exceeds aggregate source PCM budget")
        captured = read_verified_pcm(source.path, expected_sha256=source.expected_wav_sha256,
                                    packet_frames=packet_frames, maximum_pcm_bytes=remaining)
        audio = captured.audio
        if rate is None:
            rate = audio.sample_rate
        if audio.sample_rate != rate:
            raise SequenceError("Capture sources must share one sample rate")
        remaining -= audio.spec.byte_count
        pcm_digest = digest_audio(audio)
        specs.append(FileSource(source.id, captured.sha256, source.gain, pcm_digest))
        bank_sources.append(BankSource(source.id, audio, source.gain, pcm_digest))
        records.append({"id": source.id, **captured.as_dict(), "pcm_sha256": pcm_digest})
    bank = SampleBank(tuple(bank_sources), slots)
    project = BankProject(rate, tuple(specs), slots, arrangement, format)
    data = encode_project(project)
    loaded = LoadedProject(project, bank, sha256(data).hexdigest(), tuple(records))
    return PreparedBank(project, inspect_project(loaded), arrangement_bytes_sha256)


def prepare_bank_file(path, sources, slots, *,
                      expected_arrangement_sha256=None, format=ExportFormat(),
                      packet_frames=8192):
    raw, digest = read_plan_bytes(Path(path), expected_sha256=expected_arrangement_sha256)
    return prepare_bank(parse_arrangement(raw), sources, slots,
                        arrangement_bytes_sha256=digest, format=format,
                        packet_frames=packet_frames)


def parse_capture_slots(values: list[str]) -> tuple[BankSlice, ...]:
    """Parse ID:START:STOP[:LABEL], preserving declaration order."""
    if type(values) is not list or not 1 <= len(values) <= MAX_SLICES:
        raise SequenceError("Expected bounded capture slice declarations")
    result = []
    for value in values:
        if type(value) is not str or len(value) > 180:
            raise SequenceError("Invalid capture slice declaration")
        parts = value.split(":", 3)
        if len(parts) not in (3, 4):
            raise SequenceError("Slice syntax is ID:START:STOP[:LABEL]")
        key, start, stop = parts[:3]
        identifier(key, "capture slice source ID")
        if any(not re.fullmatch(r"(0|[1-9][0-9]{0,7})", field) for field in (start, stop)):
            raise SequenceError("Slice frame coordinates must be unsigned decimal integers")
        result.append(BankSlice(key, SampleSlice(int(start), int(stop),
                                               parts[3] if len(parts) == 4 else "")))
    return tuple(result)


def _assignments(values, ids, *, label, convert):
    if type(values) is not list or len(values) > MAX_BANK_SOURCES:
        raise SequenceError(f"Invalid {label} assignments")
    result = {}
    for value in values:
        if type(value) is not str or len(value) > 128:
            raise SequenceError(f"Invalid {label} assignment")
        key, sep, raw = value.partition("=")
        identifier(key, "capture assignment source ID")
        if not sep or key not in ids or key in result:
            raise SequenceError(f"Unknown or duplicate {label} source")
        result[key] = convert(raw)
    return result


def capture_sources(bindings: dict[str, Path], *, gains: list[str],
                    pins: list[str]) -> tuple[SourceCapture, ...]:
    if type(bindings) is not dict or not 1 <= len(bindings) <= MAX_BANK_SOURCES:
        raise SequenceError("Expected bounded source binding map")

    def gain_value(value):
        try:
            return number(float(value), "capture source gain", 0, 1)
        except ValueError as exc:
            raise SequenceError("Invalid capture source gain") from exc

    parsed_gains = _assignments(gains, bindings, label="gain", convert=gain_value)
    parsed_pins = _assignments(pins, bindings, label="WAV pin", convert=validate_digest)
    return tuple(SourceCapture(key, path, parsed_gains.get(key, 1.0), parsed_pins.get(key))
                 for key, path in sorted(bindings.items()))
