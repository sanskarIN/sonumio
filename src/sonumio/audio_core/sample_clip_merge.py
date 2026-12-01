"""Conservative three-way merging of source-bound clip sessions.

Independent field changes can be combined. Conflicting identity edits,
ambiguous ordering and invalid combined geometry are reported rather than
silently resolved. PCM is selected by canonical source identity, never by
name alone. No renderer or publication is performed here.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace
from types import MappingProxyType
from typing import Mapping

from .contracts import AudioBuffer
from .errors import AudioContractError, AudioIntegrityError
from .sample_clip_assets import ClipAssetEdit
from .sample_clip_model import ClipSession
from .sample_sequence import SequenceError


@dataclass(frozen=True, slots=True)
class ClipMergeConflict:
    path: str
    reason: str


@dataclass(frozen=True, slots=True)
class ClipMergeResult:
    edit: ClipAssetEdit | None
    conflicts: tuple[ClipMergeConflict, ...]

    @property
    def clean(self):
        return self.edit is not None and not self.conflicts


_MISSING = object()


def _choose(base, left, right, path, conflicts):
    if left == right:
        return left
    if left == base:
        return right
    if right == base:
        return left
    conflicts.append(ClipMergeConflict(path, "both revisions changed the same value"))
    return left


def _row(base, left, right, path, conflicts, field_merge):
    # Equality and deletion/creation cases need no field-level interpretation.
    if left == right or left == base or right == base:
        return _choose(base, left, right, path, conflicts)
    if _MISSING in (base, left, right):
        conflicts.append(ClipMergeConflict(path, "incompatible addition, removal or edit"))
        return left
    if not field_merge:
        conflicts.append(ClipMergeConflict(path, "both revisions changed source identity"))
        return left
    chosen = {field.name:_choose(getattr(base, field.name), getattr(left, field.name),
                                getattr(right, field.name), path+"."+field.name, conflicts)
              for field in fields(base)}
    try:
        return replace(base, **chosen)
    except (SequenceError, AudioContractError, ValueError) as exc:
        conflicts.append(ClipMergeConflict(path, "combined row is invalid: "+str(exc)))
        return left


def _ordered(base, left, right, retained, path, conflicts):
    """Merge surviving preexisting order; append genuinely new rows deterministically."""
    existing = set(base) & retained
    b = tuple(n for n in base if n in existing)
    l = tuple(n for n in left if n in existing)
    r = tuple(n for n in right if n in existing)
    # Any row surviving the merge must exist on both sides unless its
    # deletion was conflicted (in which case no result is published).
    if set(l) != existing or set(r) != existing:
        return tuple(sorted(retained))
    order = _choose(b,l,r,path+".order",conflicts)
    # For new rows, keep each side's internal order; if both introduce
    # the same names in different order, report an explicit conflict.
    new = retained-existing
    ln = tuple(n for n in left if n in new)
    rn = tuple(n for n in right if n in new)
    shared = set(ln)&set(rn)
    if tuple(n for n in ln if n in shared) != tuple(n for n in rn if n in shared):
        conflicts.append(ClipMergeConflict(path+".order","incompatible new-row ordering"))
    return (*order,*ln,*(n for n in rn if n not in ln))


def _merge_table(base, left, right, path, conflicts, *, field_merge=True):
    maps = [{x.name:x for x in seq} for seq in (base,left,right)]
    names = set().union(*(set(m) for m in maps))
    rows = {}
    for name in sorted(names):
        chosen = _row(*(m.get(name,_MISSING) for m in maps),
                      path+"."+name, conflicts, field_merge)
        if chosen is not _MISSING:
            rows[name] = chosen
    order = _ordered(*(tuple(m) for m in maps), set(rows), path, conflicts)
    return tuple(rows[n] for n in order)


def merge_clip_sessions(base, left, right, base_sources, left_sources, right_sources):
    """Combine two revisions against a verified common ancestor."""
    sessions=(base,left,right)
    if any(type(s) is not ClipSession for s in sessions):
        raise SequenceError("expected three clip sessions")
    snapshots = [s.bind(bindings) for s,bindings in zip(
        sessions,(base_sources,left_sources,right_sources))]
    conflicts=[]
    values={name:_choose(*(getattr(s,name) for s in sessions), name, conflicts)
            for name in ("sample_rate","frames","channels","master_gain")}
    for name in ("assets","tracks","clips"):
        values[name]=_merge_table(*(getattr(s,name) for s in sessions),name,conflicts,
                                  field_merge=name!="assets")
    if conflicts:
        return ClipMergeResult(None,tuple(conflicts))
    try:
        combined=ClipSession(**values)
        available={}
        for session,sources in zip(sessions,snapshots):
            for asset in session.assets:
                available[(asset.sha256,asset.spec)]=sources[asset.name]
        bound={asset.name:available[(asset.sha256,asset.spec)] for asset in combined.assets}
        return ClipMergeResult(ClipAssetEdit(combined,bound),())
    except (SequenceError,AudioContractError,ValueError) as exc:
        return ClipMergeResult(None,(ClipMergeConflict("session","combined geometry is invalid: "+str(exc)),))
