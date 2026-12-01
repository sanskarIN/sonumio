"""Deterministic instrument project archive using the existing strict ZIP gate.

Each PCM member uses the same geometry-bound SHA256 protocol as sequencer
assets. No extraction, model weights or external paths are supported.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
import zipfile

from .contracts import AudioBuffer
from .errors import AudioFormatError, AudioIntegrityError, AudioLimitError
from .sample_instrument_io import InstrumentProject, MAX_INSTRUMENT_JSON, parse_instrument_project
from .sample_instrument_model import MAX_INSTRUMENT_ASSET_BYTES, MAX_INSTRUMENT_ASSETS
from .sample_instrument_render import PreparedInstrument
from .sample_sequence import SequenceError
from .sample_sequence_bundle import (_atomic_publish, _checked_zip_members, _member, _read_local_bytes,
                                     _read_member, _validate_container)
from .sample_sequence_project import _sha, pcm_bytes

MANIFEST = "instrument.json"
MAX_INSTRUMENT_BUNDLE = MAX_INSTRUMENT_ASSET_BYTES + MAX_INSTRUMENT_JSON + 64 * 1024


def _path(index: int) -> str:
    return f"pcm/{index:03d}.f32le"


def create_instrument_bundle(project: InstrumentProject, sources: Mapping[str, AudioBuffer]) -> bytes:
    if type(project) is not InstrumentProject:
        raise SequenceError("expected InstrumentProject")
    bound = project.bank.bind(sources)
    manifest = project.encode()
    stream = BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED, allowZip64=False) as archive:
        archive.writestr(_member(MANIFEST), manifest)
        for i, identity in enumerate(project.bank.assets):
            archive.writestr(_member(_path(i)), pcm_bytes(bound[identity.name]))
    data = stream.getvalue()
    if len(data) > MAX_INSTRUMENT_BUNDLE:
        raise AudioLimitError("instrument archive exceeds byte budget")
    return data


@dataclass(frozen=True, slots=True)
class VerifiedInstrumentBundle:
    project: InstrumentProject
    sources: Mapping[str, AudioBuffer]
    archive_sha256: str
    bytes_read: int

    def prepare(self) -> PreparedInstrument:
        return PreparedInstrument(self.project.bank, self.project.score, self.sources, self.project.options)

    def summary(self, *, include_voices: bool = False) -> dict:
        return {"protocol": "sonumio-verified-instrument-bundle-v1", "archive_sha256": self.archive_sha256,
                "project_sha256": self.project.sha256, "bank_sha256": self.project.bank_sha256,
                "score_sha256": self.project.score_sha256, "bytes_read": self.bytes_read,
                "assets": len(self.project.bank.assets), "programs": len(self.project.bank.programs),
                "parts": len(self.project.score.parts), "notes": len(self.project.score.notes),
                "timeline": self.prepare().compiled.summary(include_voices=include_voices),
                "source_verified": True, "rights_verified": False}


def verify_instrument_bundle(data: bytes, *, expected_sha256: str | None = None) -> VerifiedInstrumentBundle:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_INSTRUMENT_BUNDLE:
        raise AudioLimitError("instrument archive exceeds byte budget or is empty")
    digest = sha256(data).hexdigest()
    if expected_sha256 is not None:
        _sha(expected_sha256)
        if digest != expected_sha256:
            raise AudioIntegrityError("instrument archive digest mismatch")
    try:
        with zipfile.ZipFile(BytesIO(data), "r", allowZip64=False) as archive:
            entries = _checked_zip_members(archive, kind="instrument archive", index_name=MANIFEST,
                                           min_members=2, max_members=MAX_INSTRUMENT_ASSETS + 1,
                                           max_index_bytes=MAX_INSTRUMENT_JSON,
                                           max_payload_bytes=MAX_INSTRUMENT_ASSET_BYTES + MAX_INSTRUMENT_JSON)
            _validate_container(data, archive)
            manifest = _read_member(archive, entries[MANIFEST], entries[MANIFEST].file_size)
            project = parse_instrument_project(manifest)
            if project.encode() != manifest:
                raise AudioFormatError("instrument archive manifest is not canonical")
            expected_names = {MANIFEST, *(_path(i) for i in range(len(project.bank.assets)))}
            if set(entries) != expected_names:
                raise AudioFormatError("instrument archive contains missing or unknown members")
            for i, identity in enumerate(project.bank.assets):
                if entries[_path(i)].file_size != identity.spec.byte_count:
                    raise AudioIntegrityError("instrument asset geometry mismatch")
            sources = {}
            for i, identity in enumerate(project.bank.assets):
                payload = _read_member(archive, entries[_path(i)], identity.spec.byte_count)
                sources[identity.name] = identity.decode(payload)
                del payload
    except (zipfile.BadZipFile, zipfile.LargeZipFile, NotImplementedError, EOFError, RuntimeError) as exc:
        raise AudioFormatError("invalid instrument archive") from exc
    return VerifiedInstrumentBundle(project, MappingProxyType(sources), digest, len(data))


def read_instrument_bundle(path: str | Path, *, expected_sha256: str | None = None) -> VerifiedInstrumentBundle:
    return verify_instrument_bundle(_read_local_bytes(path, MAX_INSTRUMENT_BUNDLE), expected_sha256=expected_sha256)


def publish_instrument_bundle(path: str | Path, project: InstrumentProject, sources: Mapping[str, AudioBuffer],
                              *, expected_sha256: str | None = None, overwrite: bool = False) -> VerifiedInstrumentBundle:
    data = create_instrument_bundle(project, sources)
    verified = verify_instrument_bundle(data, expected_sha256=expected_sha256)
    _atomic_publish(Path(path), data, suffix=".zip", overwrite=overwrite)
    return verified
