"""Build verified portable projects from authored drafts and local PCM.

A draft names assets but does not require the author to calculate canonical
PCM digests or frame geometry by hand. Slice recipes are resolved against
immutable buffers; optional low-energy boundary refinement is bounded and
explicit. The result is an ordinary SampleProject with exact source hashes.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping

import numpy as np

from .contracts import AudioBuffer
from .errors import AudioIntegrityError, AudioLimitError
from .sample_musical_grid import parse_score_object
from .sample_sequence import SequenceError, SequencePlan, _integer, _label, _number
from .sample_sequence_io import _array, _object, parse_sequence
from .sample_sequence_project import (
    MAX_ASSET_BYTES, SampleProject, ProjectTrack, SourceIdentity, _decode, _json, _sha,
)
from .sample_sequence_tracks import MAX_SOURCE_BYTES, MAX_TRACKS, PlacementRoute
from .sample_slicer import MAX_SLICES, SampleSlice

FORMAT = "sonumio-sample-project-draft-v1"
MAX_DRAFT_BYTES = 6 * 1024 * 1024
MAX_SNAP_RADIUS = 8192
MAX_FRAME = 120 * 192000
MAX_BOUNDARY_SEARCH = 4_000_000


@dataclass(frozen=True, slots=True)
class SliceRecipe:
    mode: str = "whole"
    count: int = 1
    markers: tuple[int, ...] = ()
    slices: tuple[SampleSlice, ...] = ()
    snap_radius: int = 0
    min_frames: int = 1

    def __post_init__(self) -> None:
        if self.mode not in ("whole", "equal", "markers", "explicit"):
            raise SequenceError("unsupported slice recipe mode")
        _integer(self.count, "slice count", 1, MAX_SLICES)
        _integer(self.snap_radius, "boundary search radius", 0, MAX_SNAP_RADIUS)
        _integer(self.min_frames, "minimum slice frames", 1, MAX_FRAME)
        if (type(self.markers) is not tuple or len(self.markers) >= MAX_SLICES
                or any(type(m) is not int or not 0 < m < MAX_FRAME for m in self.markers)):
            raise SequenceError("invalid interior marker table")
        if tuple(sorted(set(self.markers))) != self.markers:
            raise SequenceError("slice markers must increase strictly")
        if (type(self.slices) is not tuple or len(self.slices) > MAX_SLICES
                or any(type(s) is not SampleSlice for s in self.slices)):
            raise SequenceError("invalid explicit slice table")
        if self.mode == "whole" and (self.count != 1 or self.markers or self.slices or self.snap_radius):
            raise SequenceError("whole slice mode has no subdivision options")
        if self.mode == "equal" and (self.markers or self.slices):
            raise SequenceError("equal slices cannot contain markers or explicit ranges")
        if self.mode == "markers" and (self.count != 1 or self.slices):
            raise SequenceError("marker mode cannot specify count or explicit ranges")
        if self.mode == "explicit" and (not self.slices or self.count != 1 or self.markers or self.snap_radius):
            raise SequenceError("explicit slice mode requires ranges and no implicit refinement")


@dataclass(frozen=True, slots=True)
class BoundaryAdjustment:
    requested_frame: int
    chosen_frame: int
    channels_crossing: int
    local_peak: float


@dataclass(frozen=True, slots=True)
class SliceResolution:
    slices: tuple[SampleSlice, ...]
    adjustments: tuple[BoundaryAdjustment, ...]
    mode: str

    def as_dict(self) -> dict:
        return {**asdict(self), "source_modified": False, "zero_crossing_guaranteed": False,
                "perceptual_improvement_verified": False}


def _boundary_candidate(audio: AudioBuffer, target: int, low: int, high: int) -> BoundaryAdjustment:
    """Prefer sign changes, then small adjacent amplitudes, then closeness.

    For stereo, maximize the number of channels with a crossing first. A
    crossing in every channel may not exist, and the selected cut does not
    guarantee a click-free loop or phase continuity at arbitrary joins.
    """
    positions = np.arange(low, high + 1, dtype=np.int64)
    before = audio.samples[:, positions - 1]
    after = audio.samples[:, positions]
    crossing = ((before <= 0) & (after >= 0)) | ((before >= 0) & (after <= 0))
    counts = np.count_nonzero(crossing, axis=0)
    peak = np.maximum(np.max(np.abs(before), axis=0), np.max(np.abs(after), axis=0))
    displacement = np.abs(positions - target)
    # The last key is primary. Stable final tie-break is the earlier frame.
    index = int(np.lexsort((positions, displacement, peak, -counts))[0])
    return BoundaryAdjustment(target, int(positions[index]), int(counts[index]), float(peak[index]))


def resolve_slices(audio: AudioBuffer, recipe: SliceRecipe) -> SliceResolution:
    if not isinstance(audio, AudioBuffer) or audio.channels not in (1, 2):
        raise SequenceError("slice recipe requires mono or stereo AudioBuffer")
    if type(recipe) is not SliceRecipe:
        raise SequenceError("expected SliceRecipe")
    if recipe.mode == "explicit":
        if any(s.stop_frame > audio.frames or s.frames < recipe.min_frames for s in recipe.slices):
            raise SequenceError("explicit slice exceeds source or minimum length")
        return SliceResolution(recipe.slices, (), recipe.mode)
    if recipe.mode == "whole":
        boundaries = (0, audio.frames)
    elif recipe.mode == "equal":
        if audio.frames < recipe.count * recipe.min_frames:
            raise SequenceError("source is too short for requested equal slices")
        # All frames are covered exactly, including a nondivisible remainder.
        boundaries = tuple(i * audio.frames // recipe.count for i in range(recipe.count + 1))
    else:
        if recipe.markers and recipe.markers[-1] >= audio.frames:
            raise SequenceError("slice marker lies outside source")
        boundaries = (0, *recipe.markers, audio.frames)
    if any(b - a < recipe.min_frames for a, b in zip(boundaries, boundaries[1:])):
        raise SequenceError("requested slice is shorter than minimum length")
    if (len(boundaries) - 2) * (2 * recipe.snap_radius + 1) * audio.channels > MAX_BOUNDARY_SEARCH:
        raise AudioLimitError("slice boundary refinement exceeds work budget")
    adjusted = [0]
    decisions = []
    for i, target in enumerate(boundaries[1:-1], 1):
        # The prior refined boundary and next authored boundary constrain
        # each search, maintaining a valid minimum-length partition.
        low = max(adjusted[-1] + recipe.min_frames, target - recipe.snap_radius)
        high = min(boundaries[i + 1] - recipe.min_frames, target + recipe.snap_radius)
        if low > high:
            raise SequenceError("boundary refinement cannot preserve minimum slice length")
        if recipe.snap_radius:
            decision = _boundary_candidate(audio, target, low, high)
            decisions.append(decision)
            adjusted.append(decision.chosen_frame)
        else:
            adjusted.append(target)
    adjusted.append(audio.frames)
    slices = tuple(SampleSlice(a, b, f"slice-{i + 1}")
                   for i, (a, b) in enumerate(zip(adjusted, adjusted[1:])))
    return SliceResolution(slices, tuple(decisions), recipe.mode)


@dataclass(frozen=True, slots=True)
class DraftSource:
    name: str
    expected_sha256: str | None = None

    def __post_init__(self) -> None:
        _label(self.name, "draft source name")
        if self.expected_sha256 is not None:
            _sha(self.expected_sha256)


@dataclass(frozen=True, slots=True)
class DraftTrack:
    name: str
    source: str
    recipe: SliceRecipe
    gain: float = 1.

    def __post_init__(self) -> None:
        _label(self.name, "draft track name")
        _label(self.source, "draft track source")
        if type(self.recipe) is not SliceRecipe:
            raise SequenceError("expected slice recipe")
        _number(self.gain, "draft track gain", 0, 1)


@dataclass(frozen=True, slots=True)
class ProjectDraft:
    sequence: SequencePlan
    sources: tuple[DraftSource, ...]
    tracks: tuple[DraftTrack, ...]
    routes: tuple[PlacementRoute, ...]
    channels: int = 2
    gain: float = .5
    tail_frames: int = 0

    def __post_init__(self) -> None:
        if type(self.sequence) is not SequencePlan:
            raise SequenceError("expected draft sequence")
        for values, cls in ((self.sources, DraftSource), (self.tracks, DraftTrack)):
            if (type(values) is not tuple or not 1 <= len(values) <= MAX_TRACKS
                    or any(type(item) is not cls for item in values)):
                raise SequenceError(f"expected bounded {cls.__name__} table")
            if len({v.name for v in values}) != len(values):
                raise SequenceError("duplicate draft source or track name")
        if {t.source for t in self.tracks} != {s.name for s in self.sources}:
            raise SequenceError("draft has unknown or unused source")
        if (type(self.routes) is not tuple or len(self.routes) != len(self.sequence.placements)
                or any(type(r) is not PlacementRoute for r in self.routes)):
            raise SequenceError("draft requires one route per placement")
        if {r.placement for r in self.routes} != {p.name for p in self.sequence.placements}:
            raise SequenceError("draft contains duplicate or missing route")
        if {r.track for r in self.routes} - {t.name for t in self.tracks}:
            raise SequenceError("draft route references unknown track")
        _integer(self.channels, "draft channels", 1, 2)
        _number(self.gain, "draft gain", 0, 1)
        _integer(self.tail_frames, "draft tail frames", 0, MAX_FRAME)


@dataclass(frozen=True, slots=True)
class AuthoredProject:
    project: SampleProject
    slice_reports: tuple[tuple[str, SliceResolution], ...]

    def summary(self) -> dict:
        return {"protocol": "sonumio-project-authoring-v1", "sample_rate": self.project.sample_rate,
                "channels": self.project.channels, "source_count": len(self.project.sources),
                "track_count": len(self.project.tracks), "placement_count": len(self.project.routes),
                "slice_reports": {name: result.as_dict() for name, result in self.slice_reports},
                "source_identities_verified": True, "rights_verified": False}


def author_project(draft: ProjectDraft, sources: Mapping[str, AudioBuffer]) -> AuthoredProject:
    if type(draft) is not ProjectDraft or not isinstance(sources, Mapping):
        raise SequenceError("expected project draft and source mapping")
    if set(sources) != {source.name for source in draft.sources}:
        raise SequenceError("draft bindings must exactly match source names")
    snapshot = dict(sources)
    if any(not isinstance(source, AudioBuffer) for source in snapshot.values()):
        raise SequenceError("draft sources must be AudioBuffer objects")
    if any(source.spec.byte_count > MAX_ASSET_BYTES for source in snapshot.values()):
        raise AudioLimitError("draft asset exceeds portable byte budget")
    if sum(s.spec.byte_count for s in snapshot.values()) > MAX_SOURCE_BYTES:
        raise AudioLimitError("draft sources exceed total byte budget")
    if sum(snapshot[t.source].spec.byte_count for t in draft.tracks) > MAX_SOURCE_BYTES:
        raise AudioLimitError("draft routed assets exceed byte budget")
    if len({s.sample_rate for s in snapshot.values()}) != 1:
        raise SequenceError("draft source clocks must match; resample explicitly")
    identities = []
    for source in draft.sources:
        identity = SourceIdentity.from_audio(source.name, snapshot[source.name])
        if source.expected_sha256 is not None and source.expected_sha256 != identity.sha256:
            raise AudioIntegrityError("draft source digest does not match expected PCM identity")
        identities.append(identity)
    tracks = []
    reports = []
    for track in draft.tracks:
        resolved = resolve_slices(snapshot[track.source], track.recipe)
        tracks.append(ProjectTrack(track.name, track.source, resolved.slices, track.gain))
        reports.append((track.name, resolved))
    project = SampleProject(draft.sequence, tuple(identities), tuple(tracks), draft.routes,
                            draft.channels, draft.gain, draft.tail_frames)
    project.inspect(snapshot)
    return AuthoredProject(project, tuple(reports))


def _parse_recipe(raw: object) -> SliceRecipe:
    obj = _object(raw, {"mode"}, {"count", "markers", "slices", "snap_radius", "min_frames"}, "slice recipe")
    markers = tuple(_array(obj.get("markers", []), MAX_SLICES - 1, "slice markers"))
    slices = tuple(SampleSlice(**_object(item, {"start_frame", "stop_frame"}, {"label"}, "explicit slice"))
                   for item in _array(obj.get("slices", []), MAX_SLICES, "explicit slices"))
    return SliceRecipe(obj["mode"], obj.get("count", 1), markers, slices,
                       obj.get("snap_radius", 0), obj.get("min_frames", 1))


def parse_draft(data: bytes) -> ProjectDraft:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_DRAFT_BYTES:
        raise SequenceError("project draft exceeds byte budget or is empty")
    obj = _object(_decode(data), {"format", "sources", "tracks", "routes"},
                  {"sequence", "score", "channels", "gain", "tail_frames"}, "project draft")
    if obj["format"] != FORMAT:
        raise SequenceError("unsupported project draft format")
    if ("sequence" in obj) == ("score" in obj):
        raise SequenceError("draft requires exactly one tick sequence or grid score")
    sequence = parse_sequence(_json(obj["sequence"])) if "sequence" in obj else parse_score_object(obj["score"]).compile()
    sources = tuple(DraftSource(**_object(item, {"name"}, {"expected_sha256"}, "draft source"))
                    for item in _array(obj["sources"], MAX_TRACKS, "draft sources"))
    tracks = []
    for raw in _array(obj["tracks"], MAX_TRACKS, "draft tracks"):
        item = _object(raw, {"name", "source", "recipe"}, {"gain"}, "draft track")
        tracks.append(DraftTrack(item["name"], item["source"], _parse_recipe(item["recipe"]), item.get("gain", 1.)))
    routes = tuple(PlacementRoute(**_object(item, {"placement", "track"}, set(), "draft route"))
                   for item in _array(obj["routes"], len(sequence.placements), "draft routes"))
    return ProjectDraft(sequence, sources, tuple(tracks), routes, obj.get("channels", 2), obj.get("gain", .5), obj.get("tail_frames", 0))


def encode_draft(draft: ProjectDraft) -> bytes:
    """Encode compiled tick geometry; meter score syntax is an authoring input."""
    if type(draft) is not ProjectDraft:
        raise SequenceError("expected ProjectDraft")
    from .sample_sequence_io import encode_sequence
    raw = {"format": FORMAT, **asdict(draft), "sequence": _decode(encode_sequence(draft.sequence))}
    encoded = _json(raw)
    if len(encoded) > MAX_DRAFT_BYTES:
        raise AudioLimitError("project draft exceeds byte budget")
    return encoded
