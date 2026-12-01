"""Immutable, content-addressed instrument revision DAG with branch references.

The graph supports two-parent merges, explicit conflict resolution and exact
PCM deduplication across every retained revision. Branch names and commit
notes are local authoring metadata, not authenticated identities or timestamps.
All operations produce new values; an unsuccessful operation leaves the
previous history and its source buffers untouched.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from types import MappingProxyType
from typing import Mapping

from .contracts import AudioBuffer
from .errors import AudioIntegrityError, AudioLimitError
from .sample_instrument_bundle import VerifiedInstrumentBundle, create_instrument_bundle, verify_instrument_bundle
from .sample_instrument_io import InstrumentProject
from .sample_instrument_merge import InstrumentMergeResult, merge_instrument_projects
from .sample_project_history import _note
from .sample_sequence import SequenceError, _label
from .sample_sequence_project import SourceIdentity, _json, _sha

MAX_INSTRUMENT_REVISIONS = 128
MAX_INSTRUMENT_BRANCHES = 32
MAX_HISTORY_ASSETS = 128
MAX_HISTORY_PCM_BYTES = 96 * 1024 * 1024
MAX_HISTORY_MANIFEST_BYTES = 16 * 1024 * 1024
REVISION_PROTOCOL = 'sonumio-instrument-revision-v1'


def revision_digest(parents: tuple[str, ...], project_sha256: str, note: str) -> str:
    if type(parents) is not tuple or len(parents) > 2:
        raise SequenceError('revision requires zero, one or two parents')
    for parent in parents:
        _sha(parent)
    if len(set(parents)) != len(parents):
        raise SequenceError('revision parents must be distinct')
    _sha(project_sha256)
    _note(note)
    return sha256(_json({'protocol': REVISION_PROTOCOL, 'parents': parents,
                         'project_sha256': project_sha256, 'note': note})).hexdigest()


@dataclass(frozen=True, slots=True)
class InstrumentRevision:
    id: str
    parents: tuple[str, ...]
    project: InstrumentProject
    note: str = ''

    def __post_init__(self):
        _sha(self.id)
        if type(self.project) is not InstrumentProject:
            raise SequenceError('expected instrument revision project')
        if self.id != revision_digest(self.parents, self.project.sha256, self.note):
            raise AudioIntegrityError('instrument revision identifier mismatch')

    @classmethod
    def create(cls, project: InstrumentProject, parents: tuple[str, ...], note: str = ''):
        if type(project) is not InstrumentProject:
            raise SequenceError('expected instrument revision project')
        return cls(revision_digest(parents, project.sha256, note), parents, project, note)

    def summary(self) -> dict:
        return {'id': self.id, 'parents': self.parents, 'project_sha256': self.project.sha256,
                'bank_sha256': self.project.bank_sha256, 'score_sha256': self.project.score_sha256,
                'note': self.note, 'assets': len(self.project.bank.assets),
                'programs': len(self.project.bank.programs), 'notes': len(self.project.score.notes)}


@dataclass(frozen=True, slots=True)
class InstrumentBranch:
    name: str
    revision: str

    def __post_init__(self):
        _label(self.name, 'history branch')
        _sha(self.revision)


def history_identities(revisions: tuple[InstrumentRevision, ...]) -> dict[str, SourceIdentity]:
    identities = {}
    for revision in revisions:
        for identity in revision.project.bank.assets:
            previous = identities.get(identity.sha256)
            if previous is not None and previous.spec != identity.spec:
                raise AudioIntegrityError('history digest declares conflicting PCM geometry')
            identities[identity.sha256] = identity
    if len(identities) > MAX_HISTORY_ASSETS:
        raise AudioLimitError('instrument history exceeds unique asset count budget')
    if sum(identity.spec.byte_count for identity in identities.values()) > MAX_HISTORY_PCM_BYTES:
        raise AudioLimitError('instrument history exceeds unique PCM byte budget')
    return identities


def validate_history_graph(revisions, branches, active):
    if (type(revisions) is not tuple or not 1 <= len(revisions) <= MAX_INSTRUMENT_REVISIONS
            or any(type(r) is not InstrumentRevision for r in revisions)):
        raise SequenceError('expected bounded instrument revision table')
    seen = set()
    manifest_bytes = 0
    for index, revision in enumerate(revisions):
        if revision.id in seen:
            raise SequenceError('duplicate instrument revision')
        if index == 0 and revision.parents:
            raise SequenceError('root revision must have no parent')
        if index > 0 and (not revision.parents or any(parent not in seen for parent in revision.parents)):
            raise SequenceError('history must have one root and topologically ordered parents')
        seen.add(revision.id)
        manifest_bytes += len(revision.project.encode())
        if manifest_bytes > MAX_HISTORY_MANIFEST_BYTES:
            raise AudioLimitError('instrument history exceeds aggregate manifest budget')
    if (type(branches) is not tuple or not 1 <= len(branches) <= MAX_INSTRUMENT_BRANCHES
            or any(type(b) is not InstrumentBranch for b in branches)):
        raise SequenceError('expected bounded instrument branch table')
    names = tuple(b.name for b in branches)
    if names != tuple(sorted(set(names))) or any(b.revision not in seen for b in branches):
        raise SequenceError('branch names must be unique and ordered, with existing revision references')
    _label(active, 'active branch')
    if active not in names:
        raise SequenceError('active branch is missing')


@dataclass(frozen=True, slots=True, eq=False)
class InstrumentHistory:
    revisions: tuple[InstrumentRevision, ...]
    assets: Mapping[str, AudioBuffer]
    branches: tuple[InstrumentBranch, ...]
    active: str

    def __post_init__(self):
        validate_history_graph(self.revisions, self.branches, self.active)
        identities = history_identities(self.revisions)
        if not isinstance(self.assets, Mapping) or set(self.assets) != set(identities):
            raise SequenceError('history assets must exactly match revision references')
        assets = dict(self.assets)
        for digest, identity in identities.items():
            identity.verify(assets[digest])
        object.__setattr__(self, 'assets', MappingProxyType(assets))

    @property
    def head(self) -> str:
        return self.branch(self.active).revision

    def branch(self, name: str) -> InstrumentBranch:
        _label(name, 'history branch')
        for branch in self.branches:
            if branch.name == name:
                return branch
        raise SequenceError('unknown history branch')

    def revision(self, id: str | None = None) -> InstrumentRevision:
        id = self.head if id is None else id
        _sha(id)
        for revision in self.revisions:
            if revision.id == id:
                return revision
        raise SequenceError('unknown instrument revision')

    def ancestors(self, id: str | None = None) -> frozenset[str]:
        """All ancestors, including the selected revision, along both parents."""
        revision = self.revision(id)
        by_id = {r.id: r for r in self.revisions}
        pending = [revision.id]
        found = set()
        while pending:
            current = pending.pop()
            if current not in found:
                found.add(current)
                pending.extend(by_id[current].parents)
        return frozenset(found)

    def first_parent_chain(self, id: str | None = None) -> tuple[InstrumentRevision, ...]:
        revision = self.revision(id)
        by_id = {r.id: r for r in self.revisions}
        chain = [revision]
        while revision.parents:
            revision = by_id[revision.parents[0]]
            chain.append(revision)
        return tuple(reversed(chain))

    def common_bases(self, left: str, right: str) -> tuple[str, ...]:
        """Return maximal common ancestors; never choose arbitrarily in a criss-cross DAG."""
        common = self.ancestors(left) & self.ancestors(right)
        nonmaximal = set()
        for revision in self.revisions:
            if revision.id in common:
                nonmaximal.update(revision.parents)
        return tuple(r.id for r in self.revisions if r.id in common and r.id not in nonmaximal)

    def sources(self, id: str | None = None) -> Mapping[str, AudioBuffer]:
        return MappingProxyType({asset.name: self.assets[asset.sha256]
                                 for asset in self.revision(id).project.bank.assets})

    def bundle(self, id: str | None = None) -> VerifiedInstrumentBundle:
        revision = self.revision(id)
        return verify_instrument_bundle(create_instrument_bundle(revision.project, self.sources(revision.id)))

    def summary(self, *, include_revisions: bool = False) -> dict:
        if type(include_revisions) is not bool:
            raise SequenceError('include_revisions must be Boolean')
        retained = sum(a.spec.byte_count for a in self.assets.values())
        referenced = sum(a.spec.byte_count for r in self.revisions for a in r.project.bank.assets)
        reachable = set().union(*(self.ancestors(b.revision) for b in self.branches))
        result = {'protocol': 'sonumio-instrument-history-summary-v1', 'active': self.active,
                  'head': self.head, 'branches': {b.name: b.revision for b in self.branches},
                  'revision_count': len(self.revisions), 'merge_count': sum(len(r.parents) == 2 for r in self.revisions),
                  'unreachable_revisions': [r.id for r in self.revisions if r.id not in reachable],
                  'first_parent_chain': [r.id for r in self.first_parent_chain()],
                  'unique_assets': len(self.assets), 'unique_pcm_bytes': retained,
                  'referenced_pcm_bytes': referenced, 'deduplicated_pcm_bytes': referenced - retained,
                  'signatures_verified': False, 'rights_verified': False}
        if include_revisions:
            result['revisions'] = [r.summary() for r in self.revisions]
        return result


def _assets(bundle: VerifiedInstrumentBundle) -> dict[str, AudioBuffer]:
    if type(bundle) is not VerifiedInstrumentBundle:
        raise SequenceError('expected verified instrument bundle')
    bound = bundle.project.bank.bind(bundle.sources)
    return {identity.sha256: bound[identity.name] for identity in bundle.project.bank.assets}


def init_instrument_history(bundle: VerifiedInstrumentBundle, *, branch: str = 'main', note: str = '') -> InstrumentHistory:
    assets = _assets(bundle)
    root = InstrumentRevision.create(bundle.project, (), note)
    return InstrumentHistory((root,), assets, (InstrumentBranch(branch, root.id),), branch)


def _guard(history: InstrumentHistory, expected_head: str) -> None:
    if type(history) is not InstrumentHistory:
        raise SequenceError('expected instrument history')
    _sha(expected_head)
    if history.head != expected_head:
        raise AudioIntegrityError('instrument history head changed')


def _move(history, revision: str):
    history.revision(revision)
    branches = tuple(replace(b, revision=revision) if b.name == history.active else b for b in history.branches)
    return replace(history, branches=branches)


def create_instrument_branch(history: InstrumentHistory, name: str, *, expected_head: str,
                             start: str | None = None, checkout: bool = False) -> InstrumentHistory:
    _guard(history, expected_head)
    _label(name, 'new branch name')
    if type(checkout) is not bool:
        raise SequenceError('checkout must be Boolean')
    if name in {b.name for b in history.branches}:
        raise SequenceError('instrument branch already exists')
    revision = history.revision(start)
    branches = tuple(sorted((*history.branches, InstrumentBranch(name, revision.id)), key=lambda b: b.name))
    return replace(history, branches=branches, active=name if checkout else history.active)


def checkout_instrument_branch(history: InstrumentHistory, name: str, *, expected_head: str) -> InstrumentHistory:
    _guard(history, expected_head)
    history.branch(name)
    return replace(history, active=name)


def delete_instrument_branch(history: InstrumentHistory, name: str, *, expected_head: str,
                             expected_branch_head: str) -> InstrumentHistory:
    _guard(history, expected_head)
    _sha(expected_branch_head)
    branch = history.branch(name)
    if branch.revision != expected_branch_head:
        raise AudioIntegrityError('instrument branch head changed')
    if name == history.active:
        raise SequenceError('cannot delete active instrument branch')
    # Revisions are retained even if no branch reaches them. Garbage collection
    # is an independent, explicit operation, never a side effect of deletion.
    return replace(history, branches=tuple(b for b in history.branches if b.name != name))


def _append(history, project, assets, parents, note):
    revision = InstrumentRevision.create(project, parents, note)
    if any(old.id == revision.id for old in history.revisions):
        return _move(history, revision.id)
    branches = tuple(replace(b, revision=revision.id) if b.name == history.active else b for b in history.branches)
    return InstrumentHistory((*history.revisions, revision), {**history.assets, **assets}, branches, history.active)


def commit_instrument_revision(history: InstrumentHistory, bundle: VerifiedInstrumentBundle, *,
                               expected_head: str, note: str = '') -> InstrumentHistory:
    _guard(history, expected_head)
    assets = _assets(bundle)
    if history.revision().project.sha256 == bundle.project.sha256:
        raise SequenceError('instrument commit would not change project')
    return _append(history, bundle.project, assets, (history.head,), note)


def undo_instrument_revision(history: InstrumentHistory, *, expected_head: str) -> InstrumentHistory:
    _guard(history, expected_head)
    parents = history.revision().parents
    if not parents:
        raise SequenceError('instrument history is already at root')
    return _move(history, parents[0])


def redo_instrument_revision(history: InstrumentHistory, *, expected_head: str, child: str | None = None) -> InstrumentHistory:
    _guard(history, expected_head)
    children = tuple(r.id for r in history.revisions if r.parents and r.parents[0] == history.head)
    if child is None:
        if len(children) != 1:
            raise SequenceError('redo requires exactly one first-parent child or an explicit choice')
        child = children[0]
    _sha(child)
    if child not in children:
        raise SequenceError('redo target is not a direct first-parent child')
    return _move(history, child)


def revert_instrument_revision(history: InstrumentHistory, target: str, *, expected_head: str,
                               note: str = '') -> InstrumentHistory:
    _guard(history, expected_head)
    return commit_instrument_revision(history, history.bundle(target), expected_head=expected_head, note=note)


def prune_instrument_history(history: InstrumentHistory, *, expected_head: str,
                             expected_unreachable: tuple[str, ...]) -> InstrumentHistory:
    """Explicitly drop exactly the advertised unreachable revisions and PCM."""
    _guard(history, expected_head)
    if type(expected_unreachable) is not tuple:
        raise SequenceError('expected exact unreachable revision tuple')
    for id in expected_unreachable:
        _sha(id)
    retained = set().union(*(history.ancestors(b.revision) for b in history.branches))
    unreachable = tuple(r.id for r in history.revisions if r.id not in retained)
    if unreachable != expected_unreachable:
        raise AudioIntegrityError('unreachable revision set changed')
    revisions = tuple(r for r in history.revisions if r.id in retained)
    assets = {digest: history.assets[digest] for digest in history_identities(revisions)}
    return InstrumentHistory(revisions, assets, history.branches, history.active)


@dataclass(frozen=True, slots=True)
class HistoryMergeResult:
    status: str
    history: InstrumentHistory
    merge: InstrumentMergeResult | None
    base: str | None
    incoming: str

    def summary(self) -> dict:
        return {'protocol': 'sonumio-instrument-history-merge-v1', 'status': self.status,
                'head': self.history.head, 'base': self.base, 'incoming': self.incoming,
                'merge': self.merge.summary() if self.merge else None}


def merge_instrument_branch(history: InstrumentHistory, name: str, *, expected_head: str,
                            expected_incoming: str, note: str = '', base: str | None = None,
                            resolutions: Mapping[str, str] | None = None) -> HistoryMergeResult:
    _guard(history, expected_head)
    _sha(expected_incoming)
    _note(note)
    incoming = history.branch(name).revision
    if incoming != expected_incoming:
        raise AudioIntegrityError('incoming instrument branch changed')
    if incoming in history.ancestors():
        if resolutions or base is not None:
            raise SequenceError('merge choices do not apply to an already integrated branch')
        return HistoryMergeResult('already-integrated', history, None, incoming, incoming)
    if history.head in history.ancestors(incoming):
        if resolutions or base is not None:
            raise SequenceError('merge choices do not apply to a fast-forward')
        return HistoryMergeResult('fast-forward', _move(history, incoming), None, expected_head, incoming)
    bases = history.common_bases(history.head, incoming)
    if base is None:
        if len(bases) != 1:
            raise SequenceError('multiple maximal merge bases; choose an explicit common base')
        base = bases[0]
    else:
        _sha(base)
        if base not in bases:
            raise SequenceError('chosen merge base is not a maximal common ancestor')
    b, l, r = (history.bundle(id) for id in (base, history.head, incoming))
    result = merge_instrument_projects(b, l, r, expected_base_sha256=b.project.sha256,
                                       expected_left_sha256=l.project.sha256,
                                       expected_right_sha256=r.project.sha256, resolutions=resolutions)
    if not result.ready:
        return HistoryMergeResult('conflict', history, result, base, incoming)
    assets = {identity.sha256: result.sources[identity.name] for identity in result.project.bank.assets}
    updated = _append(history, result.project, assets, (history.head, incoming), note)
    return HistoryMergeResult('merged', updated, result, base, incoming)
