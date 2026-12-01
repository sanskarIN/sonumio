"""Strict, deduplicated history archive transport for local sample projects."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import zipfile

from .errors import AudioFormatError, AudioIntegrityError, AudioLimitError
from .sample_project_history import (
    MAX_HISTORY_ASSETS, MAX_HISTORY_MANIFEST_BYTES, MAX_HISTORY_PCM_BYTES, MAX_REVISIONS,
    ProjectHistory, Revision, asset_identities, validate_graph,
)
from .sample_sequence import SequenceError
from .sample_sequence_bundle import _atomic_publish, _member, _read_local_bytes, _read_member, _validate_container, _checked_zip_members
from .sample_sequence_io import _array, _object
from .sample_sequence_project import MAX_PROJECT_JSON, _decode, _json, _sha, encode_project, parse_project, pcm_bytes

FORMAT = "sonumio-project-history-v1"
INDEX = "history.json"
MAX_INDEX_BYTES = 1024 * 1024
MAX_HISTORY_BYTES = MAX_HISTORY_PCM_BYTES + MAX_HISTORY_MANIFEST_BYTES + MAX_INDEX_BYTES + 128 * 1024
MAX_MEMBERS = 1 + MAX_REVISIONS + MAX_HISTORY_ASSETS


def _manifest_path(index: int) -> str:
    return f"manifests/{index:03d}.json"


def _pcm_path(digest: str) -> str:
    _sha(digest)
    return f"pcm/{digest}.f32le"


def _index(history: ProjectHistory) -> dict:
    return {"format": FORMAT, "head": history.head,
            "revisions": [{"id": revision.id, "parent": revision.parent, "manifest_sha256": revision.manifest_sha256,
                           "note": revision.note, "path": _manifest_path(i)}
                          for i, revision in enumerate(history.revisions)]}


def create_history_archive(history: ProjectHistory) -> bytes:
    if type(history) is not ProjectHistory:
        raise SequenceError("expected ProjectHistory")
    # Revalidate externally constructed dataclasses and source references.
    history = ProjectHistory(history.revisions, history.assets, history.head)
    index = _json(_index(history))
    if len(index) > MAX_INDEX_BYTES:
        raise AudioLimitError("history index exceeds byte budget")
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w", allowZip64=False) as archive:
        archive.writestr(_member(INDEX), index)
        for i, revision in enumerate(history.revisions):
            archive.writestr(_member(_manifest_path(i)), encode_project(revision.project))
        for digest in sorted(history.assets):
            archive.writestr(_member(_pcm_path(digest)), pcm_bytes(history.assets[digest]))
    if buffer.tell() > MAX_HISTORY_BYTES:
        raise AudioLimitError("history archive exceeds byte budget")
    return buffer.getvalue()


def _members(archive: zipfile.ZipFile) -> dict[str, zipfile.ZipInfo]:
    return _checked_zip_members(archive, kind="history archive", index_name=INDEX,
                                min_members=3, max_members=MAX_MEMBERS, max_index_bytes=MAX_INDEX_BYTES,
                                max_payload_bytes=MAX_HISTORY_BYTES, max_member_bytes=MAX_HISTORY_BYTES)


@dataclass(frozen=True, slots=True)
class VerifiedHistoryArchive:
    history: ProjectHistory
    archive_sha256: str
    archive_bytes: int

    def summary(self, *, include_revisions: bool = False) -> dict:
        return {**self.history.summary(include_revisions=include_revisions),
                "archive_sha256": self.archive_sha256, "archive_bytes": self.archive_bytes,
                "all_revision_manifests_verified": True, "all_unique_pcm_assets_verified": True}


def verify_history_archive(data: bytes, *, expected_sha256: str | None = None) -> VerifiedHistoryArchive:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_HISTORY_BYTES:
        raise AudioLimitError("history archive exceeds byte budget or is empty")
    digest = sha256(data).hexdigest()
    if expected_sha256 is not None:
        _sha(expected_sha256)
        if expected_sha256 != digest:
            raise AudioIntegrityError("history archive digest mismatch")
    try:
        with zipfile.ZipFile(BytesIO(data), "r", allowZip64=False) as archive:
            members = _members(archive)
            _validate_container(data, archive)
            index = _read_member(archive, members[INDEX], members[INDEX].file_size)
            raw = _object(_decode(index), {"format", "head", "revisions"}, set(), "history index")
            if raw["format"] != FORMAT:
                raise SequenceError("unsupported history format")
            _sha(raw["head"])
            entries = _array(raw["revisions"], MAX_REVISIONS, "history revisions")
            if not entries:
                raise SequenceError("history requires a root revision")
            # Validate expected paths and total manifest geometry before reading.
            paths = []
            manifest_bytes = 0
            for i, value in enumerate(entries):
                record = _object(value, {"id", "parent", "manifest_sha256", "note", "path"}, set(), "revision record")
                path = _manifest_path(i)
                if record["path"] != path or path not in members:
                    raise AudioFormatError("history manifest path mismatch")
                _sha(record["id"])
                _sha(record["manifest_sha256"])
                if record["parent"] is not None:
                    _sha(record["parent"])
                size = members[path].file_size
                if size > MAX_PROJECT_JSON:
                    raise AudioLimitError("history revision manifest exceeds byte budget")
                manifest_bytes += size
                if manifest_bytes > MAX_HISTORY_MANIFEST_BYTES:
                    raise AudioLimitError("history manifests exceed aggregate byte budget")
                paths.append(path)
            revisions = []
            for record, path in zip(entries, paths):
                payload = _read_member(archive, members[path], members[path].file_size)
                if sha256(payload).hexdigest() != record["manifest_sha256"]:
                    raise AudioIntegrityError("history revision manifest digest mismatch")
                project = parse_project(payload)
                if payload != encode_project(project):
                    raise AudioFormatError("history revision manifest is not canonical")
                revisions.append(Revision(record["id"], record["parent"], project, record["note"]))
            revisions = tuple(revisions)
            validate_graph(revisions, raw["head"])
            identities = asset_identities(revisions)
            asset_paths = {digest: _pcm_path(digest) for digest in identities}
            if set(members) != {INDEX, *paths, *asset_paths.values()}:
                raise AudioFormatError("history archive has missing or unknown members")
            for digest, identity in identities.items():
                if members[asset_paths[digest]].file_size != identity.spec.byte_count:
                    raise AudioIntegrityError("history PCM member geometry mismatch")
            assets = {}
            for digest, identity in sorted(identities.items()):
                payload = _read_member(archive, members[asset_paths[digest]], identity.spec.byte_count)
                assets[digest] = identity.decode(payload)
                del payload
    except (zipfile.BadZipFile, zipfile.LargeZipFile, NotImplementedError, EOFError, RuntimeError) as exc:
        raise AudioFormatError("invalid project history archive") from exc
    history = ProjectHistory(revisions, assets, raw["head"])
    if index != _json(_index(history)):
        raise AudioFormatError("history index is not canonical")
    return VerifiedHistoryArchive(history, digest, len(data))


def read_history_archive(path: str | Path, *, expected_sha256: str | None = None) -> VerifiedHistoryArchive:
    return verify_history_archive(_read_local_bytes(path, MAX_HISTORY_BYTES), expected_sha256=expected_sha256)


def publish_history_archive(path: str | Path, history: ProjectHistory, *, expected_sha256: str | None = None,
                            overwrite: bool = False) -> VerifiedHistoryArchive:
    data = create_history_archive(history)
    verified = verify_history_archive(data, expected_sha256=expected_sha256)
    _atomic_publish(Path(path), data, suffix=".zip", overwrite=overwrite)
    return verified
