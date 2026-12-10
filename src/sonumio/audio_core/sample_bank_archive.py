"""Deterministic, replay-verified sample-bank project ZIP bundles.

A bundle embeds the exact original project bytes, every SHA-pinned source
WAV, the rendered mix and its receipt. Verification reads members in memory
and independently re-renders; it never extracts archive paths. Only a
bounded, canonical ZIP_STORED representation is accepted. Hashes and
successful replay do not constitute a signature or recording-rights check.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import io
import os
from pathlib import Path
import struct
import tempfile
import zipfile

from .asset_archive import _member_info, _parent, _snapshot, _target
from .contracts import AudioLayout, AudioSpec
from .errors import AudioContractError
from .hashing import digest_audio
from .sample_bank import (
    BankSource, SampleBank, MAX_BANK_SOURCES, MAX_BANK_SOURCE_BYTES,
)
from .sample_bank_project import (
    LoadedProject, MAX_OUTPUT_WAV_BYTES, _distinct, parse_project,
    render_project, source_paths,
)
from .sample_bank_sequence import SequenceError, SequenceLimitError
from .sample_bank_sequence_cli import read_plan_bytes
from .sample_bank_sequence_io import MAX_JSON_BYTES, canonical_bytes, validate_digest
from .wave_reader import _decode_canonical_header
from .waveio import decode_wav_bytes
from .wave_snapshot import VerifiedPcmSnapshot

PROJECT = "project.json"
RECEIPT = "receipt.json"
MIX = "mix.wav"
MAX_SOURCE_WAV_BYTES = MAX_BANK_SOURCE_BYTES + MAX_BANK_SOURCES * 45
MAX_RECEIPT_BYTES = 2 * 1024 * 1024
MAX_ARCHIVE_BYTES = (MAX_SOURCE_WAV_BYTES + MAX_OUTPUT_WAV_BYTES
                     + MAX_JSON_BYTES + MAX_RECEIPT_BYTES + 64 * 1024)
MAX_DIRECTORY_BYTES = 16 * 1024
MAX_MEMBERS = MAX_BANK_SOURCES + 3


def _digest(raw: bytes) -> str:
    return sha256(raw).hexdigest()


def _source_name(source_id: str) -> str:
    return "sources/" + source_id + ".wav"


def _source_pcm(raw: bytes, expected_digest: str, remaining: int):
    if type(raw) is not bytes or not 44 < len(raw) <= MAX_SOURCE_WAV_BYTES:
        raise SequenceLimitError("Source WAV exceeds archive byte budget")
    digest = _digest(raw)
    if digest != expected_digest:
        raise SequenceError("Archived source WAV SHA-256 mismatch")
    info = _decode_canonical_header(raw[:44], len(raw))
    if info.data_bytes & 1 and raw[-1] != 0:
        raise SequenceError("Source WAV contains invalid padding")
    if info.channels not in (1, 2):
        raise SequenceError("Archived source must be mono or stereo")
    spec = AudioSpec(info.sample_rate, AudioLayout.for_channels(info.channels), info.frames)
    if spec.byte_count > remaining:
        raise SequenceLimitError("Archived source PCM exceeds aggregate budget")
    audio = decode_wav_bytes(raw)
    return VerifiedPcmSnapshot(audio, info, digest)


def _loaded_project(project_bytes: bytes, sources: dict[str, bytes]) -> LoadedProject:
    project = parse_project(project_bytes)
    if type(sources) is not dict or set(sources) != {source.id for source in project.sources}:
        raise SequenceError("Archive source members must match project IDs")
    if any(type(raw) is not bytes for raw in sources.values()):
        raise SequenceError("Archive sources must be immutable bytes")
    if sum(map(len, sources.values())) > MAX_SOURCE_WAV_BYTES:
        raise SequenceLimitError("Archive source WAVs exceed aggregate byte budget")
    remaining = MAX_BANK_SOURCE_BYTES
    bank_sources = []
    records = []
    for item in sorted(project.sources, key=lambda value: value.id):
        snapshot = _source_pcm(sources[item.id], item.wav_sha256, remaining)
        audio = snapshot.audio
        remaining -= audio.spec.byte_count
        if audio.sample_rate != project.sample_rate:
            raise SequenceError("Archived source sample rate differs from project")
        digest = digest_audio(audio)
        if item.pcm_sha256 is not None and digest != item.pcm_sha256:
            raise SequenceError("Archived source PCM SHA-256 mismatch")
        bank_sources.append(BankSource(item.id, audio, item.gain, digest))
        records.append({"id": item.id, **snapshot.as_dict(), "pcm_sha256": digest})
    return LoadedProject(project, SampleBank(tuple(bank_sources), project.slices),
                         _digest(project_bytes), tuple(records))


def _encode_archive(project_bytes: bytes, sources: dict[str, bytes],
                    mix: bytes, receipt_bytes: bytes) -> bytes:
    if not 1 <= len(project_bytes) <= MAX_JSON_BYTES:
        raise SequenceLimitError("Invalid archived project size")
    if not 1 <= len(receipt_bytes) <= MAX_RECEIPT_BYTES:
        raise SequenceLimitError("Invalid archived receipt size")
    if not 44 < len(mix) <= MAX_OUTPUT_WAV_BYTES:
        raise SequenceLimitError("Invalid archived output WAV size")
    if not 1 <= len(sources) <= MAX_BANK_SOURCES:
        raise SequenceLimitError("Invalid archive source count")
    if sum(map(len, sources.values())) > MAX_SOURCE_WAV_BYTES:
        raise SequenceLimitError("Archive source bytes exceed budget")
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED, allowZip64=False) as archive:
        archive.writestr(_member_info(PROJECT), project_bytes)
        for key in sorted(sources):
            archive.writestr(_member_info(_source_name(key)), sources[key])
        archive.writestr(_member_info(MIX), mix)
        archive.writestr(_member_info(RECEIPT), receipt_bytes)
    raw = output.getvalue()
    if len(raw) > MAX_ARCHIVE_BYTES:
        raise SequenceLimitError("Project archive exceeds transport budget")
    return raw


def _preflight_zip(raw: bytes, *, minimum=4, maximum=MAX_MEMBERS,
                   max_bytes=MAX_ARCHIVE_BYTES):
    # A small directory cap prevents zipfile from allocating an enormous
    # member table even when a malicious end record lies about entry count.
    if type(raw) is not bytes or not 22 <= len(raw) <= max_bytes:
        raise SequenceLimitError("Expected bounded immutable archive bytes")
    signature, disk, directory_disk, disk_entries, entries, size, offset, comment = (
        struct.unpack("<4s4H2LH", raw[-22:])
    )
    if (signature != b"PK\x05\x06" or disk or directory_disk or comment
            or disk_entries != entries or not minimum <= entries <= maximum
            or not 1 <= size <= MAX_DIRECTORY_BYTES
            or offset + size != len(raw) - 22
            or raw[:4] != b"PK\x03\x04"):
        raise SequenceError("Archive requires bounded, single-disk canonical ZIP")
    return entries


def _read_member(archive, member, limit):
    if (member.compress_type != zipfile.ZIP_STORED or member.flag_bits != 0
            or member.is_dir() or member.extra or member.comment
            or member.file_size != member.compress_size):
        raise SequenceError("Archive requires ordinary stored ZIP members")
    if not 1 <= member.file_size <= limit:
        raise SequenceLimitError("Archive member exceeds byte budget")
    with archive.open(member) as stream:
        data = stream.read(limit + 1)
        if len(data) != member.file_size or stream.read(1):
            raise SequenceError("Archive member length mismatch")
    return data


def _read_archive(raw: bytes):
    entries = _preflight_zip(raw)
    try:
        with zipfile.ZipFile(io.BytesIO(raw), "r") as archive:
            infos = archive.infolist()
            names = [info.filename for info in infos]
            if (len(infos) != entries or archive.comment
                    or len(set(names)) != len(names) or names[0] != PROJECT):
                raise SequenceError("Archive contains duplicate or unexpected members")
            project_bytes = _read_member(archive, infos[0], MAX_JSON_BYTES)
            project = parse_project(project_bytes)
            source_ids = sorted(source.id for source in project.sources)
            expected = [PROJECT, *map(_source_name, source_ids), MIX, RECEIPT]
            if names != expected:
                raise SequenceError("Archive member names/order differ from project")
            if sum(info.file_size for info in infos[1:-2]) > MAX_SOURCE_WAV_BYTES:
                raise SequenceLimitError("Archived source files exceed aggregate byte budget")
            sources = {
                key: _read_member(archive, info, MAX_SOURCE_WAV_BYTES)
                for key, info in zip(source_ids, infos[1:-2])
            }
            mix = _read_member(archive, infos[-2], MAX_OUTPUT_WAV_BYTES)
            receipt = _read_member(archive, infos[-1], MAX_RECEIPT_BYTES)
    except (zipfile.BadZipFile, zipfile.LargeZipFile, EOFError, NotImplementedError,
            RuntimeError, UnicodeError, struct.error) as exc:
        raise SequenceError("Malformed project ZIP structure") from exc
    return project_bytes, sources, mix, receipt


@dataclass(frozen=True, slots=True)
class VerifiedArchive:
    archive_sha256: str
    archive_bytes: int
    receipt_sha256: str
    receipt: dict

    def as_dict(self):
        return {
            "schema": "sonumio-sample-bank-archive-v1",
            "archive_sha256": self.archive_sha256,
            "archive_bytes": self.archive_bytes,
            "receipt_sha256": self.receipt_sha256,
            "receipt": self.receipt,
            "source_members": len(self.receipt["sources"]),
            "replay_verified": True,
            "signature_verified": False,
        }


def verify_archive_bytes(raw: bytes, *, expected_sha256: str | None = None) -> VerifiedArchive:
    _preflight_zip(raw)
    actual = _digest(raw)
    if expected_sha256 is not None and actual != validate_digest(expected_sha256):
        raise SequenceError("Project archive SHA-256 mismatch")
    project_bytes, sources, mix, receipt = _read_archive(raw)
    # Reject alternate local headers, offsets, attributes, padding and
    # trailing data even when a forgiving ZIP decoder reads the members.
    if _encode_archive(project_bytes, sources, mix, receipt) != raw:
        raise SequenceError("Archive is not canonical")
    result = render_project(_loaded_project(project_bytes, sources))
    if mix != result.wav:
        raise SequenceError("Archive WAV replay mismatch")
    if receipt != canonical_bytes(result.receipt):
        raise SequenceError("Archive receipt replay mismatch")
    return VerifiedArchive(actual, len(raw), result.receipt["receipt_sha256"], result.receipt)


def create_archive_bytes(project_bytes: bytes, sources: dict[str, bytes]) -> bytes:
    loaded = _loaded_project(project_bytes, sources)
    result = render_project(loaded)
    return _encode_archive(project_bytes, sources, result.wav, canonical_bytes(result.receipt))


def read_archive_file(path, *, expected_sha256: str | None = None) -> VerifiedArchive:
    if expected_sha256 is not None:
        validate_digest(expected_sha256)
    return verify_archive_bytes(_snapshot(path, MAX_ARCHIVE_BYTES), expected_sha256=expected_sha256)


def capture_archive_inputs(project_path, *, bindings: dict,
                           expected_project_sha256: str | None = None):
    raw, _ = read_plan_bytes(Path(project_path), expected_sha256=expected_project_sha256)
    project = parse_project(raw)
    paths = source_paths(project, bindings)
    remaining = MAX_SOURCE_WAV_BYTES
    sources = {}
    for key in sorted(paths):
        if remaining <= 44:
            raise SequenceLimitError("Archive source files exceed byte budget")
        data = _snapshot(paths[key], remaining)
        remaining -= len(data)
        sources[key] = data
    return raw, sources


def _publish(raw: bytes, target: Path, digest: str, *, overwrite: bool, create_parent: bool):
    # Reuse the existing sound-pack filesystem preflight, but not its
    # format-specific validator or receipt. The caller has verified replay.
    _parent(target, create_parent)
    _target(target, overwrite)
    staged = None
    try:
        with tempfile.NamedTemporaryFile(mode="w+b", dir=target.parent,
                                         prefix=".sonumio-bank-", suffix=".partial",
                                         delete=False) as stream:
            staged = Path(stream.name)
            if stream.write(raw) != len(raw):
                raise OSError("Short archive staging write")
            stream.flush()
            os.fsync(stream.fileno())
            stream.seek(0)
            checksum = sha256()
            size = 0
            while chunk := stream.read(1024 * 1024):
                size += len(chunk)
                checksum.update(chunk)
            if size != len(raw) or checksum.hexdigest() != digest:
                raise SequenceError("Staged project archive checksum mismatch")
        _parent(target, False)
        _target(target, overwrite)
        if overwrite:
            os.replace(staged, target)
            staged = None
        else:
            try:
                os.link(staged, target)
            except OSError as exc:
                raise SequenceError("Atomic no-clobber archive publication failed") from exc
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def export_archive(project_path, destination, *, bindings: dict,
                   expected_project_sha256: str | None = None,
                   expected_archive_sha256: str | None = None,
                   overwrite: bool = False, create_parent: bool = False) -> VerifiedArchive:
    if type(overwrite) is not bool or type(create_parent) is not bool:
        raise SequenceError("Invalid archive publication flags")
    if expected_archive_sha256 is not None:
        validate_digest(expected_archive_sha256)
    target = Path(destination)
    if target.suffix.lower() != ".zip":
        raise SequenceError("Project archive destination must end in .zip")
    project, sources = capture_archive_inputs(project_path, bindings=bindings,
                                              expected_project_sha256=expected_project_sha256)
    paths = (Path(project_path), *source_paths(parse_project(project), bindings).values())
    _distinct(target, paths)
    raw = create_archive_bytes(project, sources)
    verified = verify_archive_bytes(raw, expected_sha256=expected_archive_sha256)
    _distinct(target, paths)
    _publish(raw, target, verified.archive_sha256, overwrite=overwrite, create_parent=create_parent)
    return verified
