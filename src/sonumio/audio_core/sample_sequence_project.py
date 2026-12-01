"""Portable, source-bound sample sequence projects.

The project records authored sequence timing and explicit source identities.
Sources are canonical little-endian float32 PCM, not arbitrary local paths.
The identity includes sample clock, layout and shape, not only sample bytes.
No filesystem or external assets are accessed by this module.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from typing import Mapping

from .contracts import AudioBuffer
from .errors import AudioLimitError
from .sample_sequence import SequenceError, SequencePlan, _integer, _label, _number
from .sample_sequence_io import (
    _array, _object, encode_sequence, parse_sequence,
)
from .sample_sequence_tracks import (
    MAX_SOURCE_BYTES, MAX_TRACKS, MultiTrackResult, PlacementRoute, SampleTrack,
    TimelineReport, inspect_multitrack, render_multitrack,
)
from .sample_slicer import MAX_SLICES, SampleSlice

from .sample_asset_identity import (
    PCM_PROTOCOL, MAX_PROJECT_JSON, MAX_ASSET_BYTES, SourceIdentity,
    _sha, _json, _decode, _pcm_identity, pcm_bytes,
)

PROJECT_FORMAT = "sonumio-sample-project-v1"
@dataclass(frozen=True, slots=True)
class ProjectTrack:
    name: str
    source: str
    slices: tuple[SampleSlice, ...]
    gain: float = 1.

    def __post_init__(self) -> None:
        _label(self.name, "project track")
        _label(self.source, "project source reference")
        if (type(self.slices) is not tuple or not 1 <= len(self.slices) <= MAX_SLICES
                or any(type(s) is not SampleSlice for s in self.slices)):
            raise SequenceError("expected bounded project slice table")
        _number(self.gain, "project track gain", 0, 1)


@dataclass(frozen=True, slots=True)
class SampleProject:
    sequence: SequencePlan
    sources: tuple[SourceIdentity, ...]
    tracks: tuple[ProjectTrack, ...]
    routes: tuple[PlacementRoute, ...]
    channels: int = 2
    gain: float = .5
    tail_frames: int = 0

    def __post_init__(self) -> None:
        if type(self.sequence) is not SequencePlan:
            raise SequenceError("expected project sequence")
        for entries, kind, limit in ((self.sources, SourceIdentity, MAX_TRACKS),
                                     (self.tracks, ProjectTrack, MAX_TRACKS)):
            if (type(entries) is not tuple or not 1 <= len(entries) <= limit
                    or any(type(entry) is not kind for entry in entries)):
                raise SequenceError(f"invalid project {kind.__name__} table")
        if (type(self.routes) is not tuple or len(self.routes) != len(self.sequence.placements)
                or any(type(route) is not PlacementRoute for route in self.routes)):
            raise SequenceError("expected exactly one route per placement")
        _integer(self.channels, "project channels", 1, 2)
        _number(self.gain, "project master gain", 0, 1)
        _integer(self.tail_frames, "project tail frames", 0, 120 * 192000)
        source_map = {source.name: source for source in self.sources}
        track_map = {track.name: track for track in self.tracks}
        route_map = {route.placement: route.track for route in self.routes}
        if len(source_map) != len(self.sources) or len(track_map) != len(self.tracks):
            raise SequenceError("duplicate source or track name")
        if len(route_map) != len(self.routes) or set(route_map) != {p.name for p in self.sequence.placements}:
            raise SequenceError("duplicate or missing placement route")
        if set(route_map.values()) - set(track_map):
            raise SequenceError("unknown project route track")
        if {track.source for track in self.tracks} != set(source_map):
            raise SequenceError("unknown or unused project source")
        if len({source.sample_rate for source in self.sources}) != 1:
            raise SequenceError("project source clocks must match")
        if sum(source.spec.byte_count for source in self.sources) > MAX_SOURCE_BYTES:
            raise AudioLimitError("project exceeds total source byte budget")
        # Count repeated bindings as in the existing renderer's work contract.
        if sum(source_map[t.source].spec.byte_count for t in self.tracks) > MAX_SOURCE_BYTES:
            raise AudioLimitError("project exceeds routed source byte budget")
        for track in self.tracks:
            source = source_map[track.source]
            if source.channels > self.channels:
                raise SequenceError("project requires explicit stereo downmix")
            if any(span.stop_frame > source.frames for span in track.slices):
                raise SequenceError("project slice extends outside its source")
        patterns = {pattern.name: pattern for pattern in self.sequence.patterns}
        # Check authored events even if deterministic probability skips them.
        for placement in self.sequence.placements:
            track = track_map[route_map[placement.name]]
            source = source_map[track.source]
            for step in patterns[placement.pattern].steps:
                if step.slice_index >= len(track.slices):
                    raise SequenceError("project step references missing track slice")
                if step.pan and (self.channels == 1 or source.channels == 2):
                    raise SequenceError("project step pan conflicts with channel topology")

    @property
    def sample_rate(self) -> int:
        return self.sources[0].sample_rate

    def bind(self, sources: Mapping[str, AudioBuffer]) -> tuple[SampleTrack, ...]:
        if not isinstance(sources, Mapping) or set(sources) != {s.name for s in self.sources}:
            raise SequenceError("source bindings must exactly match the project")
        snapshot = dict(sources)
        for identity in self.sources:
            identity.verify(snapshot[identity.name])
        return tuple(SampleTrack(track.name, snapshot[track.source], track.slices, track.gain)
                     for track in self.tracks)

    def inspect(self, sources: Mapping[str, AudioBuffer]) -> TimelineReport:
        """Verify source bindings and perform the exact render budget preflight."""
        return inspect_multitrack(self.sequence, self.bind(sources), self.routes,
                                  channels=self.channels, tail_frames=self.tail_frames)

    def render(self, sources: Mapping[str, AudioBuffer]) -> MultiTrackResult:
        return render_multitrack(self.sequence, self.bind(sources), self.routes,
                                 channels=self.channels, gain=self.gain,
                                 tail_frames=self.tail_frames)


def encode_project(project: SampleProject) -> bytes:
    if type(project) is not SampleProject:
        raise SequenceError("expected SampleProject")
    raw = {"format": PROJECT_FORMAT, "sequence": json.loads(encode_sequence(project.sequence)),
           "sources": [asdict(s) for s in project.sources],
           "tracks": [asdict(t) for t in project.tracks],
           "routes": [asdict(r) for r in project.routes], "channels": project.channels,
           "gain": project.gain, "tail_frames": project.tail_frames}
    data = _json(raw)
    if len(data) > MAX_PROJECT_JSON:
        raise AudioLimitError("encoded project exceeds manifest budget")
    return data


def parse_project(data: bytes) -> SampleProject:
    obj = _object(_decode(data), {"format", "sequence", "sources", "tracks", "routes"},
                  {"channels", "gain", "tail_frames"}, "project")
    if obj["format"] != PROJECT_FORMAT:
        raise SequenceError("unsupported project format")
    sequence = parse_sequence(_json(obj["sequence"]))
    sources = tuple(SourceIdentity(**_object(s, {"name", "sample_rate", "frames", "channels", "sha256"},
                                            set(), "source identity"))
                    for s in _array(obj["sources"], MAX_TRACKS, "sources"))
    tracks = []
    for raw in _array(obj["tracks"], MAX_TRACKS, "tracks"):
        t = _object(raw, {"name", "source", "slices"}, {"gain"}, "project track")
        slices = tuple(SampleSlice(**_object(s, {"start_frame", "stop_frame"}, {"label"}, "sample slice"))
                       for s in _array(t["slices"], MAX_SLICES, "slices"))
        tracks.append(ProjectTrack(t["name"], t["source"], slices, t.get("gain", 1.)))
    routes = tuple(PlacementRoute(**_object(r, {"placement", "track"}, set(), "route"))
                   for r in _array(obj["routes"], len(sequence.placements), "routes"))
    return SampleProject(sequence, sources, tuple(tracks), routes, obj.get("channels", 2),
                         obj.get("gain", .5), obj.get("tail_frames", 0))
