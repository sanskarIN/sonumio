"""Atomic source-aware project editing with explicit slice remapping.

Unlike source-preserving manifest transactions, an asset edit may bind new
immutable PCM, remove orphan sources, and create or remove tracks. New
asset identities are declared up front and checked against supplied audio.
No path is accepted by the transaction format; callers bind local assets
separately. Shared patterns are forked only where a slice-index remap would
otherwise alter unaffected tracks. Placement identifiers and step indices
remain stable, so probability decisions do not change during a remap.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from types import MappingProxyType
from typing import Mapping

from .contracts import AudioBuffer
from .errors import AudioContractError, AudioIntegrityError, AudioLimitError
from .sample_project_edit import MAX_OPERATIONS, _apply, _track, project_digest
from .sample_sequence import MAX_PATTERNS, Pattern, SequenceError, _integer, _label
from .sample_sequence_bundle import VerifiedSampleBundle
from .sample_sequence_io import _array, _object, _parse_pattern
from .sample_sequence_project import (
    SampleProject, ProjectTrack, SourceIdentity, _decode, _json, _sha,
)
from .sample_sequence_tracks import MAX_TRACKS, MAX_SOURCE_BYTES
from .sample_slicer import MAX_SLICES, SampleSlice

FORMAT = "sonumio-sample-project-asset-edit-v1"
MAX_TRANSACTION_BYTES = 2 * 1024 * 1024
MAX_NEW_ASSETS = MAX_TRACKS


def _source(project: SampleProject, name: str) -> SourceIdentity:
    _label(name, "source name")
    for source in project.sources:
        if source.name == name:
            return source
    raise SequenceError("unknown source")


def _parse_slices(raw: object) -> tuple[SampleSlice, ...]:
    return tuple(SampleSlice(**_object(item, {"start_frame", "stop_frame"}, {"label"}, "slice"))
                 for item in _array(raw, MAX_SLICES, "track slices"))


def _parse_track(raw: object) -> ProjectTrack:
    obj = _object(raw, {"name", "source", "slices"}, {"gain"}, "asset track")
    return ProjectTrack(obj["name"], obj["source"], _parse_slices(obj["slices"]), obj.get("gain", 1.))


def _parse_mapping(raw: object) -> dict[int, int]:
    mapping = {}
    for item in _array(raw, MAX_SLICES, "slice remapping"):
        obj = _object(item, {"old", "new"}, set(), "slice index mapping")
        old = _integer(obj["old"], "old slice index", 0, MAX_SLICES - 1)
        new = _integer(obj["new"], "new slice index", 0, MAX_SLICES - 1)
        if old in mapping:
            raise SequenceError("duplicate old slice index")
        mapping[old] = new
    return mapping


def used_slice_indices(project: SampleProject, name: str) -> frozenset[int]:
    """Include skipped/zero-chance steps, and all authored routed patterns."""
    _track(project, name)
    placement_names = {r.placement for r in project.routes if r.track == name}
    pattern_names = {p.pattern for p in project.sequence.placements if p.name in placement_names}
    return frozenset(s.slice_index for p in project.sequence.patterns if p.name in pattern_names for s in p.steps)


def _fork_name(track: str, pattern: str, mapping: Mapping[int, int], taken: set[str]) -> str:
    material = _json({"track": track, "pattern": pattern, "map": sorted(mapping.items())})
    # Stable, bounded name independent of user-provided filename semantics.
    prefix = "slice-remap-" + sha256(material).hexdigest()[:24]
    candidate = prefix
    for attempt in range(MAX_PATTERNS + 1):
        if candidate not in taken:
            return candidate
        candidate = f"{prefix}-{attempt + 1}"
    raise AudioLimitError("cannot allocate a unique remapped pattern name")


def _remap_sequence(project: SampleProject, track: ProjectTrack,
                    slices: tuple[SampleSlice, ...], mapping: Mapping[int, int]):
    if not isinstance(mapping, Mapping) or len(mapping) > MAX_SLICES:
        raise SequenceError("expected bounded explicit slice mapping")
    if any(type(a) is not int or type(b) is not int or not 0 <= a < len(track.slices)
           or not 0 <= b < len(slices) for a, b in mapping.items()):
        raise SequenceError("slice index mapping exceeds old or new slice table")
    used = used_slice_indices(project, track.name)
    if set(mapping) != used:
        raise SequenceError("slice mapping must cover exactly all authored used indices")
    if all(a == b for a, b in mapping.items()):
        return project.sequence
    owned = {r.placement for r in project.routes if r.track == track.name}
    target_patterns = {p.pattern for p in project.sequence.placements if p.name in owned}
    other_patterns = {p.pattern for p in project.sequence.placements if p.name not in owned}
    names = {p.name for p in project.sequence.patterns}
    forks = {}
    patterns = []
    for pattern in project.sequence.patterns:
        if pattern.name not in target_patterns:
            patterns.append(pattern)
            continue
        steps = tuple(replace(step, slice_index=mapping[step.slice_index]) for step in pattern.steps)
        if steps == pattern.steps:
            patterns.append(pattern)
            continue
        if pattern.name in other_patterns:
            # Preserve the original for other tracks and keep the target
            # placement names unchanged (the compiler hashes those names).
            fork = _fork_name(track.name, pattern.name, mapping, names)
            names.add(fork)
            forks[pattern.name] = fork
            patterns.extend((pattern, replace(pattern, name=fork, steps=steps)))
        else:
            patterns.append(replace(pattern, steps=steps))
    placements = tuple(replace(p, pattern=forks[p.pattern])
                       if p.name in owned and p.pattern in forks else p
                       for p in project.sequence.placements)
    return replace(project.sequence, patterns=tuple(patterns), placements=placements)


def _replace_tracks(project: SampleProject, tracks: tuple[ProjectTrack, ...],
                    available: Mapping[str, SourceIdentity], **changes) -> SampleProject:
    names = {t.source for t in tracks}
    if names - set(available):
        raise SequenceError("track references an undeclared source")
    # Retain manifest order for surviving assets, append newly bound sources
    # in deterministic name order. Orphans are pruned only as a consequence
    # of explicit track edits; no unrelated data is changed.
    surviving = [s for s in project.sources if s.name in names]
    existing = {s.name for s in surviving}
    sources = (*surviving, *(available[n] for n in sorted(names - existing)))
    return replace(project, tracks=tracks, sources=sources, **changes)


def add_track(project: SampleProject, track: ProjectTrack,
              available: Mapping[str, SourceIdentity]) -> SampleProject:
    if type(track) is not ProjectTrack:
        raise SequenceError("expected ProjectTrack")
    return _replace_tracks(project, (*project.tracks, track), available)


def remove_track(project: SampleProject, name: str, *, cascade: bool = False) -> SampleProject:
    _track(project, name)
    if type(cascade) is not bool:
        raise SequenceError("cascade must be boolean")
    if len(project.tracks) == 1:
        raise SequenceError("cannot remove the last track")
    owned = {r.placement for r in project.routes if r.track == name}
    if owned and not cascade:
        raise SequenceError("track is routed; explicitly request cascading placement removal")
    sequence = replace(project.sequence, placements=tuple(p for p in project.sequence.placements if p.name not in owned))
    routes = tuple(r for r in project.routes if r.track != name)
    return _replace_tracks(project, tuple(t for t in project.tracks if t.name != name),
                           {s.name: s for s in project.sources}, sequence=sequence, routes=routes)


def clone_track(project: SampleProject, name: str, new_name: str) -> SampleProject:
    track = _track(project, name)
    return add_track(project, replace(track, name=new_name), {s.name: s for s in project.sources})


def replace_track_source(project: SampleProject, name: str, source: str,
                         slices: tuple[SampleSlice, ...], mapping: Mapping[int, int],
                         available: Mapping[str, SourceIdentity]) -> SampleProject:
    track = _track(project, name)
    updated = replace(track, source=source, slices=slices)
    sequence = _remap_sequence(project, track, slices, mapping)
    return _replace_tracks(project, tuple(updated if t.name == name else t for t in project.tracks),
                           available, sequence=sequence)


def rename_source(project: SampleProject, name: str, new_name: str) -> SampleProject:
    _source(project, name)
    _label(new_name, "new source name")
    if new_name == name:
        return project
    if any(s.name == new_name for s in project.sources):
        raise SequenceError("source name already exists")
    return replace(project, sources=tuple(replace(s, name=new_name) if s.name == name else s for s in project.sources),
                   tracks=tuple(replace(t, source=new_name) if t.source == name else t for t in project.tracks))


@dataclass(frozen=True, slots=True)
class AssetEditPlan:
    base_bundle_sha256: str
    base_project_sha256: str
    new_assets: tuple[SourceIdentity, ...]
    operations: tuple[dict, ...]


def parse_asset_edit(data: bytes) -> AssetEditPlan:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_TRANSACTION_BYTES:
        raise SequenceError("asset transaction exceeds byte budget or is empty")
    obj = _object(_decode(data), {"format", "base_bundle_sha256", "base_project_sha256", "new_assets", "operations"},
                  set(), "asset edit transaction")
    if obj["format"] != FORMAT:
        raise SequenceError("unsupported asset edit format")
    _sha(obj["base_bundle_sha256"])
    _sha(obj["base_project_sha256"])
    assets = tuple(SourceIdentity(**_object(item, {"name", "sample_rate", "frames", "channels", "sha256"},
                                            set(), "new source identity"))
                   for item in _array(obj["new_assets"], MAX_NEW_ASSETS, "new assets"))
    if len({asset.name for asset in assets}) != len(assets):
        raise SequenceError("duplicate new asset identity")
    if sum(a.spec.byte_count for a in assets) > MAX_SOURCE_BYTES:
        raise AudioLimitError("new assets exceed total source byte budget")
    ops = _array(obj["operations"], MAX_OPERATIONS, "asset edit operations")
    if any(type(op) is not dict or type(op.get("op")) is not str for op in ops):
        raise SequenceError("expected named asset edit operations")
    return AssetEditPlan(obj["base_bundle_sha256"], obj["base_project_sha256"], assets, tuple(ops))


@dataclass(frozen=True, slots=True)
class AssetEditResult:
    project: SampleProject
    sources: Mapping[str, AudioBuffer]
    previous_project_sha256: str
    project_sha256: str
    previous_bundle_sha256: str
    operation_count: int
    added_sources: tuple[str, ...]
    removed_sources: tuple[str, ...]
    renamed_sources: tuple[tuple[str, str], ...]

    def summary(self) -> dict:
        return {"protocol": "sonumio-asset-edit-result-v1", "previous_project_sha256": self.previous_project_sha256,
                "project_sha256": self.project_sha256, "previous_bundle_sha256": self.previous_bundle_sha256,
                "operation_count": self.operation_count, "added_sources": self.added_sources,
                "removed_sources": self.removed_sources, "renamed_sources": self.renamed_sources,
                "manifest_changed": self.project_sha256 != self.previous_project_sha256,
                "source_identities_verified": True, "rights_verified": False}


def apply_asset_edit(bundle: VerifiedSampleBundle, data: bytes,
                     new_sources: Mapping[str, AudioBuffer]) -> AssetEditResult:
    """Apply operations in memory; return only a fully source-bound result.

    New assets are matched against explicitly declared identities. Existing
    assets are never overwritten; if a replacement is needed, bind a new
    identifier to the desired track. Old source buffers are immutable.
    """
    if type(bundle) is not VerifiedSampleBundle:
        raise SequenceError("expected verified project bundle")
    plan = parse_asset_edit(data)
    project = bundle.project
    previous = project_digest(project)
    if plan.base_bundle_sha256 != bundle.archive_sha256 or plan.base_project_sha256 != previous:
        raise AudioIntegrityError("asset edit base project or bundle digest mismatch")
    if not isinstance(new_sources, Mapping) or set(new_sources) != {a.name for a in plan.new_assets}:
        raise SequenceError("new source bindings must exactly match declared assets")
    old_names = {s.name for s in project.sources}
    if old_names & set(new_sources):
        raise SequenceError("new assets must not overwrite existing source identifiers")
    if sum(a.spec.byte_count for a in (*project.sources, *plan.new_assets)) > MAX_SOURCE_BYTES:
        raise AudioLimitError("asset transaction combined input exceeds source byte budget")
    bundle.project.bind(bundle.sources)
    assets = dict(new_sources)
    for source in plan.new_assets:
        source.verify(assets[source.name])
    pool = {**bundle.sources, **assets}
    available = {s.name: s for s in (*project.sources, *plan.new_assets)}
    renames = []
    used_new = set()
    for index, raw in enumerate(plan.operations):
        op = raw["op"]
        try:
            if op == "add-track":
                obj = _object(raw, {"op", "track"}, set(), op)
                project = add_track(project, _parse_track(obj["track"]), available)
            elif op == "remove-track":
                obj = _object(raw, {"op", "track"}, {"cascade"}, op)
                project = remove_track(project, obj["track"], cascade=obj.get("cascade", False))
            elif op == "clone-track":
                obj = _object(raw, {"op", "track", "name"}, set(), op)
                project = clone_track(project, obj["track"], obj["name"])
            elif op in ("replace-track-source", "replace-track-slices"):
                required = {"op", "track", "slices", "mapping"}
                if op == "replace-track-source":
                    required.add("source")
                obj = _object(raw, required, set(), op)
                track = _track(project, obj["track"])
                project = replace_track_source(project, track.name, obj.get("source", track.source),
                                               _parse_slices(obj["slices"]), _parse_mapping(obj["mapping"]), available)
            elif op == "rename-source":
                obj = _object(raw, {"op", "source", "name"}, set(), op)
                old, new = obj["source"], obj["name"]
                _label(new, "new source name")
                if old != new and new in available:
                    raise SequenceError("source rename collides with a reserved asset identifier")
                project = rename_source(project, old, new)
                if old != new:
                    identity = available.pop(old)
                    available[new] = replace(identity, name=new)
                    pool[new] = pool.pop(old)
                    if old in assets:
                        used_new.add(old)
                    renames.append((old, new))
            elif op == "add-pattern":
                obj = _object(raw, {"op", "pattern"}, set(), op)
                pattern = _parse_pattern(obj["pattern"])
                project = replace(project, sequence=replace(project.sequence, patterns=(*project.sequence.patterns, pattern)))
            else:
                # Existing source-preserving operations remain available.
                project = _apply(project, raw)
            used_new.update({s.name for s in project.sources} & set(assets))
        except (SequenceError, AudioContractError) as exc:
            # Preserve the original exception taxonomy (e.g. AudioLimitError).
            raise type(exc)(f"asset operation {index}: {exc}") from exc
    if set(assets) != used_new:
        raise SequenceError("asset transaction declares unused new sources")
    final_sources = {s.name: pool[s.name] for s in project.sources}
    project.bind(final_sources)
    # Geometry checks are sufficient here; publication CLI may additionally
    # render. Do not publish an arrangement with impossible voice tails.
    project.inspect(final_sources)
    after_names = set(final_sources)
    return AssetEditResult(project, MappingProxyType(final_sources), previous, project_digest(project),
                           bundle.archive_sha256, len(plan.operations), tuple(sorted(after_names - old_names)),
                           tuple(sorted(old_names - after_names)), tuple(renames))
