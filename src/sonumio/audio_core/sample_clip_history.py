"""Immutable, content-addressed history for frame-domain clip projects.

Revision identities cover the exact canonical session manifest and parent
identifiers. Branch names and revision notes are local metadata, not proof
of authorship. PCM is stored once per canonical source digest across the
entire retained history.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from types import MappingProxyType
from typing import Mapping

from .contracts import AudioBuffer
from .errors import AudioIntegrityError, AudioLimitError
from .sample_asset_identity import SourceIdentity, _json, _sha
from .sample_clip_assets import ClipAssetEdit
from .sample_clip_io import encode_session, session_sha256, create_clip_bundle, verify_clip_bundle
from .sample_clip_merge import merge_clip_sessions, ClipMergeConflict
from .sample_clip_model import ClipSession
from .sample_sequence import SequenceError, _label

MAX_REVISIONS=128
MAX_BRANCHES=32
MAX_UNIQUE_ASSETS=128
MAX_HISTORY_PCM=96*1024*1024
MAX_HISTORY_MANIFESTS=16*1024*1024
PROTOCOL="sonumio-clip-history-v1"


def _note(value):
    if (type(value) is not str or len(value)>512 or
            any(ord(c)<32 or ord(c)==127 for c in value)):
        raise SequenceError("invalid clip revision note")


def revision_id(session, parents, note):
    if type(session) is not ClipSession:
        raise SequenceError("expected clip session")
    if type(parents) is not tuple or len(parents)>2:
        raise SequenceError("revision requires at most two parents")
    for parent in parents:
        _sha(parent)
    if len(set(parents))!=len(parents):
        raise SequenceError("duplicate revision parent")
    _note(note)
    return sha256(_json({"protocol":PROTOCOL,"session":session_sha256(session),
                         "parents":parents,"note":note})).hexdigest()


@dataclass(frozen=True, slots=True)
class ClipRevision:
    id: str
    session: ClipSession
    parents: tuple[str,...]
    note: str=""

    def __post_init__(self):
        _sha(self.id)
        if self.id!=revision_id(self.session,self.parents,self.note):
            raise AudioIntegrityError("clip revision digest mismatch")

    @classmethod
    def create(cls,session,parents=(),note=""):
        return cls(revision_id(session,parents,note),session,parents,note)


@dataclass(frozen=True, slots=True)
class ClipBranch:
    name: str
    head: str

    def __post_init__(self):
        _label(self.name,"clip history branch")
        _sha(self.head)


def unique_identities(revisions):
    identities={}
    for revision in revisions:
        for asset in revision.session.assets:
            previous=identities.get(asset.sha256)
            if previous is not None and previous.spec!=asset.spec:
                raise AudioIntegrityError("history digest has inconsistent source geometry")
            identities[asset.sha256]=asset
    if len(identities)>MAX_UNIQUE_ASSETS:
        raise AudioLimitError("clip history exceeds unique asset count")
    if sum(a.spec.byte_count for a in identities.values())>MAX_HISTORY_PCM:
        raise AudioLimitError("clip history exceeds PCM byte budget")
    return identities


def validate_graph(revisions,branches,active):
    if (type(revisions) is not tuple or not 1<=len(revisions)<=MAX_REVISIONS
            or any(type(r) is not ClipRevision for r in revisions)):
        raise SequenceError("invalid clip revision table")
    known=set()
    total=0
    for index,revision in enumerate(revisions):
        if revision.id in known:
            raise SequenceError("duplicate clip revision")
        if (index==0 and revision.parents) or (index>0 and
                (not revision.parents or any(p not in known for p in revision.parents))):
            raise SequenceError("clip revision graph must be topologically ordered with one root")
        known.add(revision.id)
        total+=len(encode_session(revision.session))
        if total>MAX_HISTORY_MANIFESTS:
            raise AudioLimitError("clip history exceeds manifest budget")
    if (type(branches) is not tuple or not 1<=len(branches)<=MAX_BRANCHES
            or any(type(b) is not ClipBranch for b in branches)):
        raise SequenceError("invalid clip branch table")
    names=tuple(b.name for b in branches)
    if names!=tuple(sorted(set(names))) or any(b.head not in known for b in branches):
        raise SequenceError("invalid branch references or ordering")
    _label(active,"active branch")
    if active not in names:
        raise SequenceError("active branch missing")


@dataclass(frozen=True, slots=True, eq=False)
class ClipHistory:
    revisions: tuple[ClipRevision,...]
    branches: tuple[ClipBranch,...]
    active: str
    pcm: Mapping[str,AudioBuffer]

    def __post_init__(self):
        validate_graph(self.revisions,self.branches,self.active)
        identities=unique_identities(self.revisions)
        if not isinstance(self.pcm,Mapping) or set(self.pcm)!=set(identities):
            raise SequenceError("history PCM bindings must match all retained revisions")
        bound=dict(self.pcm)
        for digest,asset in identities.items():
            asset.verify(bound[digest])
        object.__setattr__(self,"pcm",MappingProxyType(bound))

    def branch(self,name):
        _label(name,"branch name")
        for branch in self.branches:
            if branch.name==name:
                return branch
        raise SequenceError("unknown clip history branch")

    @property
    def head(self):
        return self.branch(self.active).head

    def revision(self,id=None):
        id=self.head if id is None else id
        _sha(id)
        for revision in self.revisions:
            if revision.id==id:
                return revision
        raise SequenceError("unknown clip revision")

    def sources(self,id=None):
        revision=self.revision(id)
        return MappingProxyType({a.name:self.pcm[a.sha256] for a in revision.session.assets})

    def snapshot(self,id=None):
        revision=self.revision(id)
        return ClipAssetEdit(revision.session,self.sources(revision.id))

    def bundle(self,id=None):
        snapshot=self.snapshot(id)
        return verify_clip_bundle(create_clip_bundle(snapshot.session,snapshot.sources))

    def ancestors(self,id=None):
        target=self.revision(id).id
        by_id={r.id:r for r in self.revisions}
        pending=[target]
        found=set()
        while pending:
            current=pending.pop()
            if current not in found:
                found.add(current)
                pending.extend(by_id[current].parents)
        return frozenset(found)

    def common_bases(self,left,right):
        common=self.ancestors(left)&self.ancestors(right)
        nonmaximal=set()
        for revision in self.revisions:
            if revision.id in common:
                nonmaximal.update(revision.parents)
        return tuple(r.id for r in self.revisions if r.id in common-nonmaximal)

    def summary(self):
        unique=sum(audio.spec.byte_count for audio in self.pcm.values())
        referenced=sum(a.spec.byte_count for r in self.revisions for a in r.session.assets)
        reachable=set().union(*(self.ancestors(b.head) for b in self.branches))
        return {"protocol":PROTOCOL,"head":self.head,"active":self.active,
                "branches":{b.name:b.head for b in self.branches},
                "revision_count":len(self.revisions),"unique_assets":len(self.pcm),
                "unique_pcm_bytes":unique,"referenced_pcm_bytes":referenced,
                "unreachable_revisions":[r.id for r in self.revisions if r.id not in reachable],
                "source_pcm_verified":True,"signatures_verified":False}


def _pool(session,sources):
    bound=session.bind(sources)
    return {a.sha256:bound[a.name] for a in session.assets}


def init_history(session,sources,*,branch="main",note=""):
    root=ClipRevision.create(session,note=note)
    return ClipHistory((root,),(ClipBranch(branch,root.id),),branch,_pool(session,sources))


def _guard(history,expected_head):
    if type(history) is not ClipHistory:
        raise SequenceError("expected clip history")
    _sha(expected_head)
    if history.head!=expected_head:
        raise AudioIntegrityError("clip history head changed")


def _advance(history,new_head,revisions=None,pcm=None):
    return ClipHistory(history.revisions if revisions is None else revisions,
        tuple(replace(b,head=new_head) if b.name==history.active else b for b in history.branches),
        history.active,history.pcm if pcm is None else pcm)


def _append(history,session,sources,parents,note):
    revision=ClipRevision.create(session,parents,note)
    pool=dict(history.pcm)
    pool.update(_pool(session,sources))
    revisions=history.revisions
    if revision.id not in {r.id for r in revisions}:
        revisions=(*revisions,revision)
    return _advance(history,revision.id,revisions,pool)


def commit_revision(history,session,sources,*,expected_head,note=""):
    _guard(history,expected_head)
    return _append(history,session,sources,(history.head,),note)


def create_branch(history,name,*,expected_head,revision=None,checkout=False):
    _guard(history,expected_head)
    _label(name,"branch name")
    if type(checkout) is not bool:
        raise SequenceError("checkout must be Boolean")
    if name in {b.name for b in history.branches}:
        raise SequenceError("branch already exists")
    target=history.revision(revision).id
    branches=tuple(sorted((*history.branches,ClipBranch(name,target)),key=lambda b:b.name))
    return replace(history,branches=branches,active=name if checkout else history.active)


def checkout_branch(history,name,*,expected_head):
    _guard(history,expected_head)
    history.branch(name)
    return replace(history,active=name)


def move_head(history,revision,*,expected_head,allow_unrelated=False):
    """Explicitly move the active branch; ordinary undo only allows ancestors."""
    _guard(history,expected_head)
    if type(allow_unrelated) is not bool:
        raise SequenceError("allow_unrelated must be Boolean")
    target=history.revision(revision).id
    if target not in history.ancestors() and not allow_unrelated:
        raise SequenceError("target is not an ancestor; explicit branch movement required")
    return _advance(history,target)


def undo_revision(history,*,expected_head):
    _guard(history,expected_head)
    parents=history.revision().parents
    if not parents:
        raise SequenceError("root revision cannot be undone")
    return _advance(history,parents[0])


def redo_revision(history,revision,*,expected_head):
    _guard(history,expected_head)
    target=history.revision(revision)
    if not target.parents or target.parents[0]!=history.head:
        raise SequenceError("redo must select a direct first-parent child")
    return _advance(history,target.id)


def revert_revision(history,revision,*,expected_head,note=""):
    _guard(history,expected_head)
    snapshot=history.snapshot(revision)
    return _append(history,snapshot.session,snapshot.sources,(history.head,),note)


def delete_branch(history,name,*,expected_head):
    _guard(history,expected_head)
    history.branch(name)
    if name==history.active:
        raise SequenceError("cannot delete active branch")
    return replace(history,branches=tuple(b for b in history.branches if b.name!=name))


def prune_history(history,*,expected_head):
    """Remove only revisions not reachable from any retained branch."""
    _guard(history,expected_head)
    retained=set().union(*(history.ancestors(b.head) for b in history.branches))
    revisions=tuple(r for r in history.revisions if r.id in retained)
    identities=unique_identities(revisions)
    return replace(history,revisions=revisions,pcm={d:history.pcm[d] for d in identities})


@dataclass(frozen=True, slots=True)
class HistoryMerge:
    history: ClipHistory
    conflicts: tuple[ClipMergeConflict,...]
    status: str


def merge_branch(history,name,*,expected_head,note="",base=None):
    _guard(history,expected_head)
    _note(note)
    left=history.head
    right=history.branch(name).head
    if right in history.ancestors(left):
        return HistoryMerge(history,(),"already-contained")
    if left in history.ancestors(right):
        return HistoryMerge(_advance(history,right),(),"fast-forward")
    bases=history.common_bases(left,right)
    if base is None:
        if len(bases)!=1:
            return HistoryMerge(history,(ClipMergeConflict("history","ambiguous merge base"),),"conflict")
        base=bases[0]
    if base not in bases:
        raise SequenceError("explicit base must be a maximal common ancestor")
    snapshots=[history.snapshot(id) for id in (base,left,right)]
    merged=merge_clip_sessions(*(s.session for s in snapshots),*(s.sources for s in snapshots))
    if not merged.clean:
        return HistoryMerge(history,merged.conflicts,"conflict")
    result=_append(history,merged.edit.session,merged.edit.sources,(left,right),note)
    return HistoryMerge(result,(),"merged")
