"""Bounded local project bundles, with no extraction or executable content.

The archive contains a canonical JSON manifest and one uncompressed PCM
member per declared source. A supplied external SHA256 authenticates exact
archive bytes against a trusted digest; internal digests alone are integrity
checks, not signatures, ownership evidence, or proof of rights.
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
from .sample_sequence import SequenceError
from .sample_sequence_project import (
    MAX_PROJECT_JSON, SampleProject, _sha, encode_project, parse_project, pcm_bytes,
)
from .sample_sequence_tracks import MAX_SOURCE_BYTES, MAX_TRACKS, MultiTrackResult

from .sample_archive_transport import (
    _asset_path, _member, _validate_container, _checked_zip_members,
    _read_member, _read_local_bytes, _atomic_publish,
)

MANIFEST = "project.json"
MAX_BUNDLE_BYTES = MAX_SOURCE_BYTES + MAX_PROJECT_JSON + 64 * 1024
MAX_MEMBERS = MAX_TRACKS + 1


@dataclass(frozen=True, slots=True)
class VerifiedSampleBundle:
    project: SampleProject
    sources: Mapping[str, AudioBuffer]
    archive_sha256: str
    archive_bytes: int

    def render(self) -> MultiTrackResult:
        return self.project.render(self.sources)

    def summary(self) -> dict:
        return {"protocol": "sonumio-sample-bundle-verification-v1",
                "archive_sha256": self.archive_sha256, "archive_bytes": self.archive_bytes,
                "sample_rate": self.project.sample_rate, "channels": self.project.channels,
                "sources": len(self.project.sources), "tracks": len(self.project.tracks),
                "placements": len(self.project.routes), "source_pcm_verified": True,
                "rights_verified": False, "model_inference": False}


def create_bundle(project: SampleProject, sources: Mapping[str, AudioBuffer]) -> bytes:
    """Encode exact project and asset bytes, without implicit compression."""
    if type(project) is not SampleProject:
        raise SequenceError("expected SampleProject")
    if not isinstance(sources, Mapping):
        raise SequenceError("expected project source mapping")
    snapshot = dict(sources)
    project.bind(snapshot)
    manifest = encode_project(project)
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w", allowZip64=False) as archive:
        archive.writestr(_member(MANIFEST), manifest)
        for index, source in enumerate(project.sources):
            archive.writestr(_member(_asset_path(index)), pcm_bytes(snapshot[source.name]))
    if buffer.tell() > MAX_BUNDLE_BYTES:
        raise AudioLimitError("portable archive exceeds byte budget")
    return buffer.getvalue()


def _check_members(archive: zipfile.ZipFile) -> dict[str, zipfile.ZipInfo]:
    return _checked_zip_members(archive, kind="portable archive", index_name=MANIFEST,
                                min_members=2, max_members=MAX_MEMBERS, max_index_bytes=MAX_PROJECT_JSON,
                                max_payload_bytes=MAX_SOURCE_BYTES + MAX_PROJECT_JSON)


def verify_bundle(data: bytes, *, expected_sha256: str | None = None) -> VerifiedSampleBundle:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_BUNDLE_BYTES:
        raise AudioLimitError("portable archive exceeds byte budget or is empty")
    digest = sha256(data).hexdigest()
    if expected_sha256 is not None:
        _sha(expected_sha256)
        if digest != expected_sha256:
            raise AudioIntegrityError("portable archive digest mismatch")
    try:
        with zipfile.ZipFile(BytesIO(data), "r", allowZip64=False) as archive:
            entries = _check_members(archive)
            _validate_container(data, archive)
            manifest = _read_member(archive, entries[MANIFEST], entries[MANIFEST].file_size)
            project = parse_project(manifest)
            if manifest != encode_project(project):
                raise AudioFormatError("portable archive manifest is not canonical")
            expected_names = {MANIFEST, *(_asset_path(i) for i in range(len(project.sources)))}
            if set(entries) != expected_names:
                raise AudioFormatError("portable archive contains missing or unknown members")
            # Reject geometry mismatch for every source before allocating PCM.
            for i, source in enumerate(project.sources):
                if entries[_asset_path(i)].file_size != source.spec.byte_count:
                    raise AudioIntegrityError("portable source geometry mismatch")
            sources = {}
            for i, source in enumerate(project.sources):
                payload = _read_member(archive, entries[_asset_path(i)], source.spec.byte_count)
                sources[source.name] = source.decode(payload)
                del payload
    except (zipfile.BadZipFile, zipfile.LargeZipFile, NotImplementedError, EOFError, RuntimeError) as exc:
        raise AudioFormatError("invalid portable archive") from exc
    return VerifiedSampleBundle(project, MappingProxyType(sources), digest, len(data))


def read_bundle(path: str | Path, *, expected_sha256: str | None = None) -> VerifiedSampleBundle:
    """Read a bounded snapshot; all later verification uses those exact bytes."""
    return verify_bundle(_read_local_bytes(path, MAX_BUNDLE_BYTES), expected_sha256=expected_sha256)


@dataclass(frozen=True, slots=True)
class PublishedBundle:
    path: Path
    sha256: str
    bytes_written: int


def publish_bundle(path: str | Path, project: SampleProject, sources: Mapping[str, AudioBuffer],
                   *, expected_sha256: str | None = None, overwrite: bool = False) -> PublishedBundle:
    """Verify complete bytes before atomically publishing a trusted local path.

    No-overwrite uses a same-directory hard link, not a racy exists check.
    Unsupported filesystem publication fails rather than silently replacing.
    This is atomic visibility, not a guarantee of crash-durable directory state.
    """
    destination = Path(path)
    data = create_bundle(project, sources)
    checked = verify_bundle(data, expected_sha256=expected_sha256)
    _atomic_publish(destination, data, suffix=".zip", overwrite=overwrite)
    return PublishedBundle(destination, checked.archive_sha256, len(data))
