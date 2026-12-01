"""Content-addressed, immutable project revision history.

Each revision binds its project manifest, parent revision and an authored
note into a deterministic SHA256 identifier. A single canonical PCM buffer
is retained per source identity, even if several revisions rename or reuse
it. History is local integrity/provenance bookkeeping, not a signature,
trusted timestamp, authorship proof, or source-rights certification.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from types import MappingProxyType
from typing import Mapping

from .contracts import AudioBuffer
from .errors import AudioIntegrityError, AudioLimitError
from .sample_project_edit import project_digest
from .sample_sequence import SequenceError
from .sample_sequence_bundle import VerifiedSampleBundle, create_bundle, verify_bundle
from .sample_sequence_project import SampleProject, SourceIdentity, _json, _sha, encode_project

MAX_REVISIONS = 128
MAX_HISTORY_ASSETS = 128
MAX_HISTORY_PCM_BYTES = 96 * 1024 * 1024
MAX_HISTORY_MANIFEST_BYTES = 12 * 1024 * 1024
MAX_NOTE_CHARS = 256
REVISION_PROTOCOL = "sonumio-project-revision-v1"


def _note(note: str) -> None:
    if (type(note) is not str or len(note) > MAX_NOTE_CHARS or any(ord(c) < 32 or ord(c) == 127 for c in note)):
        raise SequenceError("revision note must be bounded printable text")
    try:
        note.encode("utf-8")
    except UnicodeError as exc:
        raise SequenceError("revision note is not valid Unicode") from exc


def revision_id(parent: str | None, manifest_sha256: str, note: str) -> str:
    if parent is not None:
        _sha(parent)
    _sha(manifest_sha256)
    _note(note)
    return sha256(_json({"protocol": REVISION_PROTOCOL, "parent": parent,
                         "manifest_sha256": manifest_sha256, "note": note})).hexdigest()


@dataclass(frozen=True, slots=True)
class Revision:
    id: str
    parent: str | None
    project: SampleProject
    note: str = ""

    def __post_init__(self) -> None:
        _sha(self.id)
        if self.parent is not None:
            _sha(self.parent)
        if type(self.project) is not SampleProject:
            raise SequenceError("expected revision project")
        if self.id != revision_id(self.parent, self.manifest_sha256, self.note):
            raise AudioIntegrityError("revision identifier does not match its content")

    @property
    def manifest_sha256(self) -> str:
        return project_digest(self.project)

    @classmethod
    def create(cls, project: SampleProject, parent: str | None, note: str = "") -> Revision:
        return cls(revision_id(parent, project_digest(project), note), parent, project, note)

    def summary(self) -> dict:
        return {"id": self.id, "parent": self.parent, "manifest_sha256": self.manifest_sha256,
                "note": self.note, "sources": len(self.project.sources),
                "tracks": len(self.project.tracks), "placements": len(self.project.routes)}


def asset_identities(revisions: tuple[Revision, ...]) -> dict[str, SourceIdentity]:
    """Derive the exact asset registry from all manifest references."""
    result: dict[str, SourceIdentity] = {}
    for revision in revisions:
        for identity in revision.project.sources:
            old = result.get(identity.sha256)
            if old is not None and old.spec != identity.spec:
                raise AudioIntegrityError("same source digest declares inconsistent geometry")
            result[identity.sha256] = identity
    if len(result) > MAX_HISTORY_ASSETS:
        raise AudioLimitError("history exceeds unique asset count budget")
    if sum(identity.spec.byte_count for identity in result.values()) > MAX_HISTORY_PCM_BYTES:
        raise AudioLimitError("history exceeds deduplicated source byte budget")
    return result


def validate_graph(revisions: tuple[Revision, ...], head: str) -> None:
    _sha(head)
    if (type(revisions) is not tuple or not 1 <= len(revisions) <= MAX_REVISIONS
            or any(type(revision) is not Revision for revision in revisions)):
        raise SequenceError("expected bounded revision table")
    seen = set()
    manifest_bytes = 0
    for index, revision in enumerate(revisions):
        if revision.id in seen:
            raise SequenceError("duplicate history revision")
        if (index == 0 and revision.parent is not None) or (index > 0 and revision.parent not in seen):
            raise SequenceError("history must have one root and topologically ordered parents")
        seen.add(revision.id)
        manifest_bytes += len(encode_project(revision.project))
        if manifest_bytes > MAX_HISTORY_MANIFEST_BYTES:
            raise AudioLimitError("history exceeds aggregate manifest byte budget")
    if head not in seen:
        raise SequenceError("history head does not name an existing revision")


@dataclass(frozen=True, slots=True, eq=False)
class ProjectHistory:
    revisions: tuple[Revision, ...]
    assets: Mapping[str, AudioBuffer]
    head: str

    def __post_init__(self) -> None:
        validate_graph(self.revisions, self.head)
        expected = asset_identities(self.revisions)
        if not isinstance(self.assets, Mapping) or set(self.assets) != set(expected):
            raise SequenceError("history asset registry must exactly match revision references")
        snapshot = dict(self.assets)
        for digest, identity in expected.items():
            identity.verify(snapshot[digest])
        object.__setattr__(self, "assets", MappingProxyType(snapshot))

    def revision(self, id: str | None = None) -> Revision:
        if id is None:
            id = self.head
        _sha(id)
        for revision in self.revisions:
            if revision.id == id:
                return revision
        raise SequenceError("unknown history revision")

    def children(self, id: str | None = None) -> tuple[Revision, ...]:
        revision = self.revision(id)
        return tuple(child for child in self.revisions if child.parent == revision.id)

    def ancestry(self, id: str | None = None) -> tuple[Revision, ...]:
        current = self.revision(id)
        by_id = {revision.id: revision for revision in self.revisions}
        path = [current]
        while current.parent is not None:
            current = by_id[current.parent]
            path.append(current)
        return tuple(reversed(path))

    def sources(self, id: str | None = None) -> Mapping[str, AudioBuffer]:
        project = self.revision(id).project
        return MappingProxyType({source.name: self.assets[source.sha256] for source in project.sources})

    def bundle(self, id: str | None = None) -> VerifiedSampleBundle:
        revision = self.revision(id)
        return verify_bundle(create_bundle(revision.project, self.sources(revision.id)))

    def summary(self, *, include_revisions: bool = False) -> dict:
        if type(include_revisions) is not bool:
            raise SequenceError("include_revisions must be boolean")
        naive_bytes = sum(source.spec.byte_count for r in self.revisions for source in r.project.sources)
        stored_bytes = sum(audio.spec.byte_count for audio in self.assets.values())
        parents = {r.parent for r in self.revisions if r.parent is not None}
        result = {"protocol": "sonumio-project-history-summary-v1", "head": self.head,
                  "revision_count": len(self.revisions), "unique_assets": len(self.assets),
                  "unique_pcm_bytes": stored_bytes, "referenced_pcm_bytes": naive_bytes,
                  "deduplicated_pcm_bytes": naive_bytes - stored_bytes,
                  "root": self.revisions[0].id, "tips": [r.id for r in self.revisions if r.id not in parents],
                  "head_ancestry": [r.id for r in self.ancestry()],
                  "head_children": [r.id for r in self.children()], "signatures_verified": False,
                  "rights_verified": False}
        if include_revisions:
            result["revisions"] = [r.summary() for r in self.revisions]
        return result


def _assets_for_bundle(bundle: VerifiedSampleBundle) -> dict[str, AudioBuffer]:
    if type(bundle) is not VerifiedSampleBundle:
        raise SequenceError("expected verified project bundle")
    bundle.project.bind(bundle.sources)
    return {source.sha256: bundle.sources[source.name] for source in bundle.project.sources}


def init_history(bundle: VerifiedSampleBundle, note: str = "") -> ProjectHistory:
    assets = _assets_for_bundle(bundle)
    root = Revision.create(bundle.project, None, note)
    return ProjectHistory((root,), assets, root.id)


def _guard_head(history: ProjectHistory, expected_head: str | None) -> None:
    if type(history) is not ProjectHistory:
        raise SequenceError("expected ProjectHistory")
    if expected_head is not None:
        _sha(expected_head)
        if expected_head != history.head:
            raise AudioIntegrityError("history head differs from expected revision")


def commit_revision(history: ProjectHistory, bundle: VerifiedSampleBundle, note: str = "", *,
                    expected_head: str | None = None) -> ProjectHistory:
    """Append at the current head without discarding existing branches."""
    _guard_head(history, expected_head)
    assets = _assets_for_bundle(bundle)
    parent = history.revision()
    if project_digest(bundle.project) == parent.manifest_sha256:
        raise SequenceError("revision would not change the project manifest")
    revision = Revision.create(bundle.project, parent.id, note)
    if any(old.id == revision.id for old in history.revisions):
        # Repeating exactly the same content-addressed operation is idempotent.
        return checkout_revision(history, revision.id)
    revisions = (*history.revisions, revision)
    merged = {**history.assets, **assets}
    return ProjectHistory(revisions, merged, revision.id)


def checkout_revision(history: ProjectHistory, id: str, *, expected_head: str | None = None) -> ProjectHistory:
    _guard_head(history, expected_head)
    revision = history.revision(id)
    if revision.id == history.head:
        return history
    return ProjectHistory(history.revisions, history.assets, revision.id)


def undo_revision(history: ProjectHistory, *, expected_head: str | None = None) -> ProjectHistory:
    _guard_head(history, expected_head)
    parent = history.revision().parent
    if parent is None:
        raise SequenceError("history head is already at the root")
    return checkout_revision(history, parent)


def redo_revision(history: ProjectHistory, child: str | None = None, *, expected_head: str | None = None) -> ProjectHistory:
    _guard_head(history, expected_head)
    children = history.children()
    if not children:
        raise SequenceError("history head has no child revision")
    if child is None:
        if len(children) != 1:
            raise SequenceError("multiple redo branches; choose an explicit child revision")
        child = children[0].id
    else:
        _sha(child)
        if child not in {r.id for r in children}:
            raise SequenceError("requested redo revision is not a direct child")
    return checkout_revision(history, child)


def revert_revision(history: ProjectHistory, id: str, note: str = "", *, expected_head: str | None = None) -> ProjectHistory:
    """Append the selected earlier project as a new child of the current head."""
    _guard_head(history, expected_head)
    return commit_revision(history, history.bundle(id), note, expected_head=history.head)
