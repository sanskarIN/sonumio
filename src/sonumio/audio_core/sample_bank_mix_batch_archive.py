"""Single-file alternate-mix publication and independent batch replay.

The output ZIP embeds canonical batch instructions, encoded WAVs and the
render receipt. Original rendered stems remain separately supplied and
digest-pinned. Verification never extracts archive members to disk.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import io
from pathlib import Path
import struct
import zipfile

from .asset_archive import _member_info, _snapshot
from .sample_bank_archive import _preflight_zip, _publish, _read_member
from .sample_bank_mix_batch import (
    BASELINE, MAX_BATCH_JSON_BYTES, MAX_BATCH_WAV_BYTES, MAX_VARIANTS,
    MixBatch, encode_mix_batch, mix_batch_sha256, parse_mix_batch, render_mix_batch,
)
from .sample_bank_project import MAX_OUTPUT_WAV_BYTES, _distinct, _expect
from .sample_bank_stem_archive import read_stem_archive_file
from .sample_bank_sequence import SequenceError, SequenceLimitError, identifier
from .sample_bank_sequence_cli import read_plan_bytes
from .sample_bank_sequence_io import canonical_bytes, validate_digest

BATCH = "batch.json"
RECEIPT = "receipt.json"
MAX_RECEIPT_BYTES = 2 * 1024 * 1024
MAX_ARCHIVE_BYTES = MAX_BATCH_JSON_BYTES + MAX_BATCH_WAV_BYTES + MAX_RECEIPT_BYTES + 32 * 1024


def _output_name(name):
    identifier(name, "mix variant ID")
    return f"mixes/{name}.wav"


def _names(batch):
    return (BASELINE, *sorted(item.id for item in batch.variants))


def _encode(batch, outputs, receipt):
    if type(batch) is not bytes or not 1 <= len(batch) <= MAX_BATCH_JSON_BYTES:
        raise SequenceLimitError("Batch instruction bytes exceed archive budget")
    if type(receipt) is not bytes or not 1 <= len(receipt) <= MAX_RECEIPT_BYTES:
        raise SequenceLimitError("Batch receipt exceeds archive budget")
    if type(outputs) is not dict or BASELINE not in outputs or not 2 <= len(outputs) <= MAX_VARIANTS + 1:
        raise SequenceError("Invalid batch WAV member count")
    if any(type(raw) is not bytes or not 44 < len(raw) <= MAX_OUTPUT_WAV_BYTES
           for raw in outputs.values()):
        raise SequenceLimitError("Invalid batch WAV member size")
    if sum(map(len, outputs.values())) > MAX_BATCH_WAV_BYTES:
        raise SequenceLimitError("Batch WAV payload exceeds archive budget")
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED, allowZip64=False) as archive:
        archive.writestr(_member_info(BATCH), batch)
        for name in (BASELINE, *sorted(key for key in outputs if key != BASELINE)):
            archive.writestr(_member_info(_output_name(name)), outputs[name])
        archive.writestr(_member_info(RECEIPT), receipt)
    raw = output.getvalue()
    if len(raw) > MAX_ARCHIVE_BYTES:
        raise SequenceLimitError("Batch ZIP exceeds transport budget")
    return raw


def _read(raw):
    entries = _preflight_zip(raw, minimum=4, maximum=MAX_VARIANTS + 3,
                             max_bytes=MAX_ARCHIVE_BYTES)
    try:
        with zipfile.ZipFile(io.BytesIO(raw), "r") as archive:
            infos = archive.infolist()
            names = [info.filename for info in infos]
            if len(infos) != entries or archive.comment or names[0] != BATCH:
                raise SequenceError("Invalid batch ZIP directory")
            instructions = _read_member(archive, infos[0], MAX_BATCH_JSON_BYTES)
            batch = parse_mix_batch(instructions)
            if instructions != encode_mix_batch(batch):
                raise SequenceError("Archived batch instructions must be canonical")
            ids = _names(batch)
            if names != [BATCH, *map(_output_name, ids), RECEIPT]:
                raise SequenceError("Unexpected or duplicate batch ZIP members")
            if sum(info.file_size for info in infos[1:-1]) > MAX_BATCH_WAV_BYTES:
                raise SequenceLimitError("Batch ZIP WAV payload exceeds budget")
            outputs = {key: _read_member(archive, info, MAX_OUTPUT_WAV_BYTES)
                       for key, info in zip(ids, infos[1:-1])}
            receipt = _read_member(archive, infos[-1], MAX_RECEIPT_BYTES)
    except (zipfile.BadZipFile, zipfile.LargeZipFile, EOFError, NotImplementedError,
            RuntimeError, UnicodeError, struct.error) as exc:
        raise SequenceError("Malformed mix batch ZIP") from exc
    if _encode(instructions, outputs, receipt) != raw:
        raise SequenceError("Batch ZIP encoding is not canonical")
    return batch, outputs, receipt


@dataclass(frozen=True, slots=True)
class VerifiedMixBatch:
    archive_sha256: str
    archive_bytes: int
    batch: MixBatch
    receipt: dict

    def as_dict(self):
        return {
            "schema": "sonumio-sample-bank-batch-archive-verification-v1",
            "archive_sha256": self.archive_sha256,
            "archive_bytes": self.archive_bytes,
            "batch_sha256": mix_batch_sha256(self.batch),
            "receipt": self.receipt,
            "independent_mix_replay_verified": True,
            "signature_verified": False,
        }


def create_mix_batch_archive(batch, stems):
    result = render_mix_batch(batch, stems)
    return _encode(encode_mix_batch(batch),
                   {item.id: item.wav for item in result.outputs},
                   canonical_bytes(result.receipt))


def verify_mix_batch_archive(raw, stems, *, expected_sha256=None):
    if type(raw) is not bytes or not 22 <= len(raw) <= MAX_ARCHIVE_BYTES:
        raise SequenceLimitError("Expected bounded batch ZIP bytes")
    digest = sha256(raw).hexdigest()
    _expect(digest, expected_sha256, "Mix batch archive")
    batch, outputs, receipt = _read(raw)
    replay = render_mix_batch(batch, stems)
    if any(outputs[item.id] != item.wav for item in replay.outputs):
        raise SequenceError("Batch WAV independent replay mismatch")
    if receipt != canonical_bytes(replay.receipt):
        raise SequenceError("Batch receipt independent replay mismatch")
    return VerifiedMixBatch(digest, len(raw), batch, replay.receipt)


def load_mix_batch(path, *, expected_bytes_sha256=None, expected_batch_sha256=None):
    raw, _ = read_plan_bytes(Path(path), expected_sha256=expected_bytes_sha256)
    batch = parse_mix_batch(raw)
    _expect(mix_batch_sha256(batch), expected_batch_sha256, "Canonical mix batch")
    return batch


def export_mix_batch_archive(batch_path, stem_path, destination, *,
                             expected_batch_bytes_sha256=None, expected_batch_sha256=None,
                             expected_archive_sha256=None, overwrite=False, create_parent=False):
    if type(overwrite) is not bool or type(create_parent) is not bool:
        raise SequenceError("Invalid batch publication flags")
    target = Path(destination)
    if target.suffix.lower() != ".zip":
        raise SequenceError("Mix batch output must end in .zip")
    if expected_archive_sha256 is not None:
        validate_digest(expected_archive_sha256)
    inputs = (Path(batch_path), Path(stem_path))
    _distinct(target, inputs)
    batch = load_mix_batch(batch_path, expected_bytes_sha256=expected_batch_bytes_sha256,
                           expected_batch_sha256=expected_batch_sha256)
    stems = read_stem_archive_file(stem_path, expected_sha256=batch.base.archive_sha256)
    raw = create_mix_batch_archive(batch, stems)
    verified = verify_mix_batch_archive(raw, stems, expected_sha256=expected_archive_sha256)
    _distinct(target, inputs)
    _publish(raw, target, verified.archive_sha256, overwrite=overwrite,
             create_parent=create_parent)
    return verified


def read_mix_batch_archive(path, stem_path, *, expected_sha256=None):
    raw = _snapshot(Path(path), MAX_ARCHIVE_BYTES)
    if expected_sha256 is not None:
        _expect(sha256(raw).hexdigest(), expected_sha256, "Mix batch archive")
    batch, _, _ = _read(raw)
    stems = read_stem_archive_file(stem_path, expected_sha256=batch.base.archive_sha256)
    return verify_mix_batch_archive(raw, stems, expected_sha256=expected_sha256)
