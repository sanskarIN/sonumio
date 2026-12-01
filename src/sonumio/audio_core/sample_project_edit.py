"""Immutable, source-preserving edits for portable sample projects.

An edit returns a new fully validated project or raises an exception. All
source identities remain unchanged. No audio bytes, filesystem paths, or
arbitrary callbacks are accepted by the serialized edit protocol.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
import json

from .errors import AudioIntegrityError
from .sample_sequence import (
    MAX_TICKS, Pattern, Placement, SequenceError, TempoMap, TempoPoint,
    _integer, _label, _number,
)
from .sample_sequence_edit import (
    duplicate_pattern, move_placement, quantize_pattern, remove_pattern,
    rename_pattern, replace_pattern, scale_velocities, split_placement,
)
from .sample_sequence_io import (
    _array, _invalid_constant, _object, _parse_pattern, _parse_placement,
    _parse_tempo, _unique_object,
)
from .sample_sequence_project import SampleProject, _sha, encode_project
from .sample_sequence_tracks import PlacementRoute

EDIT_FORMAT = "sonumio-sample-project-edit-v1"
MAX_EDIT_BYTES = 1024 * 1024
MAX_OPERATIONS = 128


def project_digest(project: SampleProject) -> str:
    return sha256(encode_project(project)).hexdigest()


def _track(project: SampleProject, name: str):
    _label(name, "track name")
    for track in project.tracks:
        if track.name == name:
            return track
    raise SequenceError("unknown track")


def _placement(project: SampleProject, name: str) -> Placement:
    _label(name, "placement name")
    for placement in project.sequence.placements:
        if placement.name == name:
            return placement
    raise SequenceError("unknown placement")


def _pattern(project: SampleProject, name: str) -> Pattern:
    _label(name, "pattern name")
    for pattern in project.sequence.patterns:
        if pattern.name == name:
            return pattern
    raise SequenceError("unknown pattern")


def _route(project: SampleProject, name: str) -> PlacementRoute:
    _placement(project, name)
    return next(route for route in project.routes if route.placement == name)


def set_track_gain(project: SampleProject, name: str, gain: float) -> SampleProject:
    _track(project, name)
    gain = _number(gain, "track gain", 0, 1)
    return replace(project, tracks=tuple(replace(t, gain=gain) if t.name == name else t
                                         for t in project.tracks))


def rename_track(project: SampleProject, name: str, new_name: str) -> SampleProject:
    _track(project, name)
    _label(new_name, "new track name")
    if name == new_name:
        return project
    if any(track.name == new_name for track in project.tracks):
        raise SequenceError("new track name already exists")
    return replace(project,
                   tracks=tuple(replace(t, name=new_name) if t.name == name else t
                                for t in project.tracks),
                   routes=tuple(replace(r, track=new_name) if r.track == name else r
                                for r in project.routes))


def reroute_placement(project: SampleProject, name: str, track: str) -> SampleProject:
    _placement(project, name)
    _track(project, track)
    return replace(project, routes=tuple(replace(r, track=track) if r.placement == name else r
                                         for r in project.routes))


def add_placement(project: SampleProject, placement: Placement, track: str) -> SampleProject:
    if type(placement) is not Placement:
        raise SequenceError("expected Placement")
    _track(project, track)
    sequence = replace(project.sequence, placements=(*project.sequence.placements, placement))
    return replace(project, sequence=sequence,
                   routes=(*project.routes, PlacementRoute(placement.name, track)))


def delete_placement(project: SampleProject, name: str) -> SampleProject:
    _placement(project, name)
    sequence = replace(project.sequence,
                       placements=tuple(p for p in project.sequence.placements if p.name != name))
    return replace(project, sequence=sequence,
                   routes=tuple(r for r in project.routes if r.placement != name))


def split_project_placement(project: SampleProject, name: str, after_repeats: int,
                            new_name: str) -> SampleProject:
    route = _route(project, name)
    sequence = split_placement(project.sequence, name, after_repeats, new_name)
    return replace(project, sequence=sequence,
                   routes=(*project.routes, PlacementRoute(new_name, route.track)))


def fork_placement_pattern(project: SampleProject, name: str, new_pattern: str) -> SampleProject:
    """Make a private pattern copy without changing the placement's RNG identity."""
    placement = _placement(project, name)
    sequence = duplicate_pattern(project.sequence, placement.pattern, new_pattern)
    sequence = replace(sequence, placements=tuple(
        replace(p, pattern=new_pattern) if p.name == name else p for p in sequence.placements))
    return replace(project, sequence=sequence)


def set_placement_gain(project: SampleProject, name: str, gain: float) -> SampleProject:
    _placement(project, name)
    gain = _number(gain, "placement gain", 0, 1)
    sequence = replace(project.sequence, placements=tuple(
        replace(p, gain=gain) if p.name == name else p for p in project.sequence.placements))
    return replace(project, sequence=sequence)


def delete_project_pattern(project: SampleProject, name: str, *, cascade: bool = False) -> SampleProject:
    sequence = remove_pattern(project.sequence, name, remove_placements=cascade)
    remaining = {p.name for p in sequence.placements}
    return replace(project, sequence=sequence,
                   routes=tuple(r for r in project.routes if r.placement in remaining))


def set_tempo(project: SampleProject, tempo: TempoMap) -> SampleProject:
    if type(tempo) is not TempoMap:
        raise SequenceError("expected TempoMap")
    # Changing PPQ without converting every authored tick changes musical
    # meaning. This API accepts tempo edits but never implicit PPQ changes.
    if tempo.ppq != project.sequence.tempo.ppq:
        raise SequenceError("tempo edit cannot change PPQ")
    return replace(project, sequence=replace(project.sequence, tempo=tempo))


def set_tempo_point(project: SampleProject, tick: int, milli_bpm: int) -> SampleProject:
    point = TempoPoint(tick, milli_bpm)
    points = {p.tick: p for p in project.sequence.tempo.points}
    points[tick] = point
    return set_tempo(project, replace(project.sequence.tempo,
                                      points=tuple(points[t] for t in sorted(points))))


def delete_tempo_point(project: SampleProject, tick: int) -> SampleProject:
    _integer(tick, "tempo tick", 1, MAX_TICKS)
    points = project.sequence.tempo.points
    if not any(p.tick == tick for p in points):
        raise SequenceError("unknown tempo point")
    return set_tempo(project, replace(project.sequence.tempo,
                                      points=tuple(p for p in points if p.tick != tick)))


def _bool(value, label: str) -> bool:
    if type(value) is not bool:
        raise SequenceError(f"{label} must be boolean")
    return value


def _apply(project: SampleProject, raw: object) -> SampleProject:
    if type(raw) is not dict or type(raw.get("op")) is not str:
        raise SequenceError("expected named project edit")
    op = raw["op"]
    # Each operation has a closed schema, no unknown parameters or dynamic dispatch.
    def fields(*required: str, optional: tuple[str, ...] = ()) -> dict:
        return _object(raw, {"op", *required}, set(optional), op)

    if op == "track-gain":
        obj = fields("track", "gain")
        return set_track_gain(project, obj["track"], obj["gain"])
    if op == "rename-track":
        obj = fields("track", "name")
        return rename_track(project, obj["track"], obj["name"])
    if op == "route":
        obj = fields("placement", "track")
        return reroute_placement(project, obj["placement"], obj["track"])
    if op == "add-placement":
        obj = fields("placement", "track")
        return add_placement(project, _parse_placement(obj["placement"]), obj["track"])
    if op == "delete-placement":
        obj = fields("placement")
        return delete_placement(project, obj["placement"])
    if op == "move-placement":
        obj = fields("placement", "tick")
        return replace(project, sequence=move_placement(project.sequence, obj["placement"], obj["tick"]))
    if op == "split-placement":
        obj = fields("placement", "after_repeats", "name")
        return split_project_placement(project, obj["placement"], obj["after_repeats"], obj["name"])
    if op == "placement-gain":
        obj = fields("placement", "gain")
        return set_placement_gain(project, obj["placement"], obj["gain"])
    if op == "fork-pattern":
        obj = fields("placement", "name")
        return fork_placement_pattern(project, obj["placement"], obj["name"])
    if op == "rename-pattern":
        obj = fields("pattern", "name")
        return replace(project, sequence=rename_pattern(project.sequence, obj["pattern"], obj["name"]))
    if op == "delete-pattern":
        obj = fields("pattern", optional=("cascade",))
        return delete_project_pattern(project, obj["pattern"], cascade=_bool(obj.get("cascade", False), "cascade"))
    if op == "replace-pattern":
        obj = fields("pattern")
        return replace(project, sequence=replace_pattern(project.sequence, _parse_pattern(obj["pattern"])))
    if op == "quantize-pattern":
        obj = fields("pattern", "grid_ticks", optional=("strength_per_mille", "preserve_microtiming"))
        pattern = quantize_pattern(_pattern(project, obj["pattern"]), obj["grid_ticks"],
                                   strength_per_mille=obj.get("strength_per_mille", 1000),
                                   preserve_microtiming=_bool(obj.get("preserve_microtiming", True), "preserve_microtiming"))
        return replace(project, sequence=replace_pattern(project.sequence, pattern))
    if op == "velocity-gain":
        obj = fields("pattern", "gain", optional=("saturate",))
        pattern = scale_velocities(_pattern(project, obj["pattern"]), obj["gain"],
                                   saturate=_bool(obj.get("saturate", False), "saturate"))
        return replace(project, sequence=replace_pattern(project.sequence, pattern))
    if op == "tempo-map":
        obj = fields("tempo")
        return set_tempo(project, _parse_tempo(obj["tempo"]))
    if op == "tempo-point":
        obj = fields("tick", "milli_bpm")
        return set_tempo_point(project, obj["tick"], obj["milli_bpm"])
    if op == "delete-tempo-point":
        obj = fields("tick")
        return delete_tempo_point(project, obj["tick"])
    if op == "master-gain":
        obj = fields("gain")
        return replace(project, gain=_number(obj["gain"], "master gain", 0, 1))
    if op == "tail-frames":
        obj = fields("frames")
        return replace(project, tail_frames=obj["frames"])
    if op == "length-ticks":
        obj = fields("ticks")
        return replace(project, sequence=replace(project.sequence, length_ticks=obj["ticks"]))
    if op in ("insert-space", "remove-range", "extract-range", "duplicate-range", "relocate-range", "rescale-ppq"):
        from .sample_project_timeline import TickRange, duplicate_range, extract_range, insert_space, relocate_range, remove_range, rescale_ppq
        if op == "insert-space":
            obj = fields("tick", "ticks")
            return insert_space(project, obj["tick"], obj["ticks"])
        if op == "rescale-ppq":
            obj = fields("ppq")
            return rescale_ppq(project, obj["ppq"])
        if op == "remove-range":
            obj = fields("start", "stop", optional=("remove_contents",))
            return remove_range(project, TickRange(obj["start"], obj["stop"]), remove_contents=_bool(obj.get("remove_contents", False), "remove_contents"))
        if op == "extract-range":
            obj = fields("start", "stop", optional=("tail_frames",))
            return extract_range(project, TickRange(obj["start"], obj["stop"]), tail_frames=obj.get("tail_frames", 0))
        if op == "duplicate-range":
            obj = fields("start", "stop", "at", "prefix", optional=("copy_tempo",))
            return duplicate_range(project, TickRange(obj["start"], obj["stop"]), obj["at"], obj["prefix"], copy_tempo=_bool(obj.get("copy_tempo", True), "copy_tempo"))
        obj = fields("start", "stop", "at", optional=("copy_tempo",))
        return relocate_range(project, TickRange(obj["start"], obj["stop"]), obj["at"], copy_tempo=_bool(obj.get("copy_tempo", True), "copy_tempo"))
    raise SequenceError(f"unsupported project edit: {op}")


@dataclass(frozen=True, slots=True)
class ProjectEditResult:
    project: SampleProject
    previous_sha256: str
    project_sha256: str
    operation_count: int

    @property
    def changed(self) -> bool:
        return self.previous_sha256 != self.project_sha256


def apply_project_edits(project: SampleProject, data: bytes) -> ProjectEditResult:
    """Apply a bounded JSON transaction guarded by the authored manifest digest.

    Intermediate projects must be structurally valid. If any operation fails,
    no result is returned and the original immutable project is unchanged.
    The digest covers the manifest (including asset identities), not ZIP bytes.
    """
    if type(project) is not SampleProject:
        raise SequenceError("expected SampleProject")
    if type(data) is not bytes or not 1 <= len(data) <= MAX_EDIT_BYTES:
        raise SequenceError("edit transaction exceeds byte bounds or is empty")
    try:
        raw = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_object,
                         parse_constant=_invalid_constant)
    except SequenceError:
        raise
    except (ValueError, RecursionError) as exc:
        raise SequenceError("invalid project edit JSON") from exc
    obj = _object(raw, {"format", "base_sha256", "operations"}, set(), "edit transaction")
    if obj["format"] != EDIT_FORMAT:
        raise SequenceError("unsupported project edit format")
    expected = obj["base_sha256"]
    _sha(expected)
    before = project_digest(project)
    if expected != before:
        raise AudioIntegrityError("edit base manifest digest mismatch")
    operations = _array(obj["operations"], MAX_OPERATIONS, "edit operations")
    current = project
    for index, operation in enumerate(operations):
        try:
            current = _apply(current, operation)
        except SequenceError as exc:
            raise SequenceError(f"operation {index}: {exc}") from exc
    return ProjectEditResult(current, before, project_digest(current), len(operations))
