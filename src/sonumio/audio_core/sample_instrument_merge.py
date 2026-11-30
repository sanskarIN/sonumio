"""Three-way, identity-aware merging of immutable instrument projects.

The merge works on canonical manifests, never on mutable PCM. Named entities
are matched by stable identifiers, independent field edits are combined, and
ambiguous changes require explicit path-specific resolution. Ordering is
preserved because round-robin zones and floating-point mixing can depend on it.
A merged manifest is reconstructed and compiled before it can be published.
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq
import json
from types import MappingProxyType
from typing import Mapping

from .contracts import AudioBuffer
from .errors import AudioContractError, AudioIntegrityError, AudioLimitError
from .sample_instrument_bundle import VerifiedInstrumentBundle
from .sample_instrument_io import InstrumentProject, parse_instrument_project
from .sample_sequence import SequenceError
from .sample_sequence_project import _json, _sha

MAX_MERGE_CONFLICTS = 512
MAX_MERGE_PATH = 1024
CHOICES = ('base', 'left', 'right')
_MISSING = object()


def _pointer(path: tuple[str, ...]) -> str:
    return '/' + '/'.join(p.replace('~', '~0').replace('/', '~1') for p in path)


def _equal(a, b) -> bool:
    if a is _MISSING or b is _MISSING:
        return a is b
    return a == b


def _value(value):
    return {'present': value is not _MISSING, 'value': None if value is _MISSING else value}


@dataclass(frozen=True, slots=True)
class MergeConflict:
    path: str
    kind: str
    base: dict
    left: dict
    right: dict
    resolution: str | None

    def as_dict(self) -> dict:
        return {'path': self.path, 'kind': self.kind, 'base': self.base,
                'left': self.left, 'right': self.right, 'resolution': self.resolution}


@dataclass(frozen=True, slots=True)
class InstrumentMergeResult:
    base_sha256: str
    left_sha256: str
    right_sha256: str
    conflicts: tuple[MergeConflict, ...]
    project: InstrumentProject | None
    sources: Mapping[str, AudioBuffer] | None
    validation_error: str | None = None

    @property
    def ready(self) -> bool:
        return self.project is not None and self.sources is not None

    def summary(self) -> dict:
        return {'protocol': 'sonumio-instrument-three-way-merge-v1',
                'base_sha256': self.base_sha256, 'left_sha256': self.left_sha256,
                'right_sha256': self.right_sha256,
                'merged_sha256': self.project.sha256 if self.project else None,
                'ready': self.ready, 'conflicts': [c.as_dict() for c in self.conflicts],
                'unresolved_conflicts': sum(c.resolution is None for c in self.conflicts),
                'validation_error': self.validation_error, 'pcm_modified': False}


# Each key is encoded as a single JSON-pointer component. Composite lane keys
# are encoded as canonical JSON instead of delimiter concatenation (which can
# collide if a user-defined name contains that delimiter).
def _collection_key(path: tuple[str, ...]):
    name = path[-1] if path else ''
    if name in ('assets', 'programs', 'zones', 'parts', 'notes'):
        return lambda item: item['name'], False
    if name == 'controls':
        return lambda item: _json([item['part'], item['control']]).decode('ascii'), False
    if name == 'curves':
        return lambda item: item['kind'], False
    if name == 'points' and 'controls' in path:
        return lambda item: str(item['tick']), True
    if name == 'points' and 'curves' in path:
        return lambda item: str(item['position_per_mille']), True
    # Tempo maps and tuning arrays are intentionally atomic. Concurrent PPQ
    # or tuning edits cannot be safely interpreted as independent key changes.
    return None


def _unique_order(*sequences):
    return tuple(dict.fromkeys(key for sequence in sequences for key in sequence))


def _topological_order(nodes, edges, priority):
    children = {key: set() for key in nodes}
    indegree = dict.fromkeys(nodes, 0)
    for a, b in edges:
        if a != b and b not in children[a]:
            children[a].add(b)
            indegree[b] += 1
    available = [(priority[key], key) for key, count in indegree.items() if count == 0]
    heapq.heapify(available)
    ordered = []
    while available:
        _, key = heapq.heappop(available)
        ordered.append(key)
        for child in children[key]:
            indegree[child] -= 1
            if not indegree[child]:
                heapq.heappush(available, (priority[child], child))
    return tuple(ordered) if len(ordered) == len(nodes) else None


class _Merger:
    def __init__(self, resolutions: Mapping[str, str] | None):
        if resolutions is None:
            resolutions = {}
        if not isinstance(resolutions, Mapping) or len(resolutions) > MAX_MERGE_CONFLICTS:
            raise SequenceError('invalid bounded merge resolutions')
        self.resolutions = dict(resolutions)
        for path, choice in self.resolutions.items():
            if (type(path) is not str or not path.startswith('/') or len(path) > MAX_MERGE_PATH
                    or type(choice) is not str or choice not in CHOICES):
                raise SequenceError('invalid merge resolution path or choice')
        self.consumed = set()
        self.conflicts = []

    def conflict(self, path, kind, base, left, right):
        pointer = _pointer(path)
        if len(pointer) > MAX_MERGE_PATH or len(self.conflicts) >= MAX_MERGE_CONFLICTS:
            raise AudioLimitError('instrument merge exceeds conflict budget')
        choice = self.resolutions.get(pointer)
        if choice is not None:
            self.consumed.add(pointer)
        self.conflicts.append(MergeConflict(pointer, kind, _value(base), _value(left), _value(right), choice))
        # Unresolved results are only placeholders to allow collecting other
        # conflicts. They are never returned as a valid project.
        return {'base': base, 'left': left, 'right': right}[choice or 'base']

    def merge(self, path, base, left, right):
        if _equal(left, right):
            return left
        if _equal(base, left):
            return right
        if _equal(base, right):
            return left
        if any(v is _MISSING for v in (base, left, right)):
            kind = 'concurrent-addition' if base is _MISSING else 'delete-versus-edit'
            return self.conflict(path, kind, base, left, right)
        if path == ('score', 'tempo'):
            return self.conflict(path, 'tempo-map', base, left, right)
        if all(type(v) is dict for v in (base, left, right)):
            result = {}
            for key in sorted(set(base) | set(left) | set(right)):
                merged = self.merge((*path, key), base.get(key, _MISSING),
                                    left.get(key, _MISSING), right.get(key, _MISSING))
                if merged is not _MISSING:
                    result[key] = merged
            return result
        collection = _collection_key(path)
        if collection is not None and all(type(v) is list for v in (base, left, right)):
            return self.merge_collection(path, base, left, right, *collection)
        return self.conflict(path, 'concurrent-edit', base, left, right)

    def merge_collection(self, path, base, left, right, key_of, chronological):
        tables = [{key_of(row): row for row in rows} for rows in (base, left, right)]
        if any(len(table) != len(rows) for table, rows in zip(tables, (base, left, right))):
            raise SequenceError('duplicate identity in instrument merge collection')
        result = {}
        for key in _unique_order(*tables):
            value = self.merge((*path, key), *(table.get(key, _MISSING) for table in tables))
            if value is not _MISSING:
                result[key] = value
        if chronological:
            order = sorted(result, key=int)
        else:
            order = self.merge_order(path, result, *tables)
        return [result[key] for key in order]

    def merge_order(self, path, result, base, left, right):
        base_keys, left_keys, right_keys = (tuple(k for k in table if k in result)
                                            for table in (base, left, right))
        nodes = _unique_order(base_keys, left_keys, right_keys)
        priority = {key: i for i, key in enumerate(nodes)}
        original = set(base_keys)
        # Detect reordering only among common surviving original items. A
        # simple deletion or insertion should not be mistaken for a reorder.
        def reordered(side):
            common = original.intersection(side)
            return tuple(k for k in side if k in common) != tuple(k for k in base_keys if k in common)
        left_changed, right_changed = reordered(left_keys), reordered(right_keys)
        edges = []
        if not left_changed and not right_changed:
            edges.extend(zip(base_keys, base_keys[1:]))
        for side, changed, other_changed in ((left_keys, left_changed, right_changed),
                                              (right_keys, right_changed, left_changed)):
            for a, b in zip(side, side[1:]):
                if changed or not other_changed or a not in original or b not in original:
                    edges.append((a, b))
        order = _topological_order(nodes, edges, priority)
        if order is not None:
            return order
        selected = self.conflict((*path, '@order'), 'incompatible-order', list(base_keys),
                                 list(left_keys), list(right_keys))
        # Resolve ordering only; retain independently merged objects which
        # were not present in the chosen version. They append deterministically.
        return _unique_order(selected, nodes)


def merge_instrument_projects(base: VerifiedInstrumentBundle, left: VerifiedInstrumentBundle,
                              right: VerifiedInstrumentBundle, *, expected_base_sha256: str,
                              expected_left_sha256: str, expected_right_sha256: str,
                              resolutions: Mapping[str, str] | None = None) -> InstrumentMergeResult:
    """Combine independent manifest changes, returning explicit conflict data.

    Checksums refer to canonical projects (not incidental ZIP metadata). Every
    source is verified before use; a merged source identity selects the exact
    immutable PCM from the three source registries. No automatic resampling,
    mixing or asset-name collision rewriting takes place.
    """
    bundles = (base, left, right)
    expected = (expected_base_sha256, expected_left_sha256, expected_right_sha256)
    registries = {}
    for bundle, digest in zip(bundles, expected):
        if type(bundle) is not VerifiedInstrumentBundle:
            raise SequenceError('expected verified instrument bundles')
        _sha(digest)
        if bundle.project.sha256 != digest:
            raise AudioIntegrityError('instrument merge project checksum mismatch')
        sources = bundle.project.bank.bind(bundle.sources)
        for identity in bundle.project.bank.assets:
            registries[identity.sha256] = sources[identity.name]
    merger = _Merger(resolutions)
    raw = merger.merge((), *(json.loads(b.project.encode()) for b in bundles))
    if set(merger.resolutions) != merger.consumed:
        raise SequenceError('merge resolution does not name an active conflict')
    conflicts = tuple(merger.conflicts)
    if any(c.resolution is None for c in conflicts):
        return InstrumentMergeResult(*expected, conflicts, None, None)
    try:
        project = parse_instrument_project(_json(raw))
        sources = {identity.name: registries[identity.sha256] for identity in project.bank.assets}
        project.bank.bind(sources)
    except (SequenceError, AudioContractError, KeyError) as exc:
        # Cross-entity constraints can fail even after independent fields
        # merge (e.g. one branch adds a note while another shortens the score).
        # The caller must repair a branch and retry; never publish partial state.
        return InstrumentMergeResult(*expected, conflicts, None, None, str(exc))
    return InstrumentMergeResult(*expected, conflicts, project, MappingProxyType(sources))
