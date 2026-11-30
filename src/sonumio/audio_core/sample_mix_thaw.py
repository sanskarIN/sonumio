"""Turn explicitly selected frozen streams into a new editable sample project.

This does not reconstruct the original mixer, automation or arrangement.
Each selected stream is an independent immutable full-region asset at frame
zero. The authored destination tempo only defines future editing geometry;
no time stretching, resampling, normalization or integer encoding occurs.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import numpy as np

from .contracts import AudioBuffer
from .errors import AudioIntegrityError, AudioLimitError
from .sample_mix_freeze import VerifiedFreeze
from .sample_sequence import (MAX_TICKS, Pattern, Placement, SequenceError, SequencePlan,
                              Step, TempoMap, TempoPoint, _integer, _label, _number, compile_sequence)
from .sample_sequence_bundle import _atomic_publish, create_bundle, verify_bundle, VerifiedSampleBundle
from .sample_sequence_io import _array, _object
from .sample_sequence_project import ProjectTrack, SampleProject, SourceIdentity, _decode, _json, _sha
from .sample_sequence_tracks import MAX_TRACKS, PlacementRoute
from .sample_slicer import SampleSlice

FORMAT = "sonumio-frozen-mix-project-plan-v1"
MAX_PLAN_BYTES = 128 * 1024


@dataclass(frozen=True, slots=True)
class ThawTrack:
    asset: str
    track: str
    gain: float = 1.

    def __post_init__(self) -> None:
        _label(self.asset, "thaw asset")
        _label(self.track, "thaw track")
        _number(self.gain, "thaw track gain", 0, 1)


@dataclass(frozen=True, slots=True)
class ThawPlan:
    freeze_sha256: str
    tracks: tuple[ThawTrack, ...]
    milli_bpm: int = 120_000
    ppq: int = 9600
    master_gain: float = 1.
    allow_master_and_nodes: bool = False

    def __post_init__(self) -> None:
        _sha(self.freeze_sha256)
        if (type(self.tracks) is not tuple or not 1 <= len(self.tracks) <= MAX_TRACKS
                or any(type(track) is not ThawTrack for track in self.tracks)):
            raise SequenceError("expected bounded thaw track table")
        if len({track.track for track in self.tracks}) != len(self.tracks) or len({track.asset for track in self.tracks}) != len(self.tracks):
            raise SequenceError("thaw tracks and selected assets must be unique")
        TempoMap(self.ppq, (TempoPoint(0, self.milli_bpm),))
        _number(self.master_gain, "thaw master gain", 0, 1)
        if type(self.allow_master_and_nodes) is not bool:
            raise SequenceError("allow_master_and_nodes must be boolean")

    def encode(self) -> bytes:
        data = _json({"format": FORMAT, **asdict(self)})
        if len(data) > MAX_PLAN_BYTES:
            raise AudioLimitError("thaw plan exceeds byte budget")
        return data

    @property
    def sha256(self) -> str:
        return sha256(self.encode()).hexdigest()


def parse_thaw_plan(data: bytes) -> ThawPlan:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_PLAN_BYTES:
        raise SequenceError("invalid thaw plan size")
    obj = _object(_decode(data), {"format", "freeze_sha256", "tracks"},
                  {"milli_bpm", "ppq", "master_gain", "allow_master_and_nodes"}, "thaw plan")
    if obj["format"] != FORMAT:
        raise SequenceError("unsupported thaw plan format")
    tracks = tuple(ThawTrack(**_object(raw, {"asset", "track"}, {"gain"}, "thaw track"))
                   for raw in _array(obj["tracks"], MAX_TRACKS, "thaw tracks"))
    return ThawPlan(**{**{k: v for k, v in obj.items() if k not in ("format", "tracks")}, "tracks": tracks})


def _clock_geometry(tempo: TempoMap, rate: int, frames: int) -> tuple[int, int]:
    clock = tempo.clock(rate)
    if clock.frame(1) > frames:
        raise SequenceError("frozen region shorter than one tick; choose finer tempo/PPQ")
    # Find the longest representable musical body no longer than the exact
    # sample interval. Remaining frames are declared as a tail, never padding.
    low, high = 1, MAX_TICKS
    while low < high:
        mid = (low + high + 1) // 2
        if clock.frame(mid) <= frames:
            low = mid
        else:
            high = mid - 1
    return low, frames - clock.frame(low)


@dataclass(frozen=True, slots=True)
class ThawResult:
    freeze_sha256: str
    plan_sha256: str
    project: SampleProject
    sources: Mapping[str, AudioBuffer]
    source_region_start: int
    source_region_stop: int

    def summary(self) -> dict:
        return {"protocol": "sonumio-mix-thaw-result-v1", "freeze_sha256": self.freeze_sha256,
                "plan_sha256": self.plan_sha256, "source_region": [self.source_region_start, self.source_region_stop],
                "output_frames": self.source_region_stop - self.source_region_start,
                "sample_rate": self.project.sample_rate, "channels": self.project.channels,
                "tracks": [asdict(track) for track in self.project.tracks],
                "tempo": asdict(self.project.sequence.tempo), "body_ticks": self.project.sequence.length_ticks,
                "tail_frames": self.project.tail_frames, "master_gain": self.project.gain,
                "original_mixer_reconstructed": False, "source_samples_reencoded": False}


def thaw_mix(freeze: VerifiedFreeze, plan: ThawPlan) -> ThawResult:
    if type(freeze) is not VerifiedFreeze or type(plan) is not ThawPlan:
        raise SequenceError("expected verified freeze and thaw plan")
    if freeze.archive_sha256 != plan.freeze_sha256:
        raise AudioIntegrityError("thaw freeze digest mismatch")
    records = {stream.identity.name: stream for stream in freeze.manifest.streams}
    if any(track.asset not in records for track in plan.tracks):
        raise SequenceError("thaw plan refers to unknown frozen asset")
    selected = tuple(records[track.asset] for track in plan.tracks)
    if len(selected) > 1 and any(stream.selection.node is None for stream in selected) and not plan.allow_master_and_nodes:
        raise SequenceError("mixing master with retained nodes may double audio; explicitly allow it")
    first = selected[0].identity
    tempo = TempoMap(plan.ppq, (TempoPoint(0, plan.milli_bpm),))
    ticks, tail = _clock_geometry(tempo, first.sample_rate, first.frames)
    pattern = Pattern("frozen-region", ticks, (Step(0, 0, fade_frames=0),))
    placements = tuple(Placement(f"frozen-{index:03d}", pattern.name, 0) for index in range(len(selected)))
    sequence = SequencePlan(tempo, ticks, (pattern,), placements)
    sources = {}
    identities = []
    tracks = []
    for track in plan.tracks:
        identity, audio = freeze.source(track.asset)
        identities.append(identity)
        sources[identity.name] = audio
        tracks.append(ProjectTrack(track.track, identity.name, (SampleSlice(0, identity.frames),), track.gain))
    routes = tuple(PlacementRoute(placement.name, track.name) for placement, track in zip(placements, tracks))
    project = SampleProject(sequence, tuple(identities), tuple(tracks), routes,
                            first.channels, plan.master_gain, tail)
    geometry = project.inspect(sources)
    if geometry.frames != first.frames or compile_sequence(sequence, first.sample_rate, tail_frames=tail).frames != first.frames:
        raise AudioIntegrityError("thaw geometry failed exact frame preservation")
    region = freeze.manifest.recipe.options.region
    return ThawResult(freeze.archive_sha256, plan.sha256, project, MappingProxyType(sources), region.start, region.stop)


def verify_thaw_render(result: ThawResult) -> dict:
    """Independently sum explicit per-track float32 gains and compare playback.

    This checks the new arrangement's audio, not reconstruction of the
    original mix. IEEE negative-zero sign is not preserved by mixing sums.
    """
    if type(result) is not ThawResult:
        raise SequenceError("expected thaw result")
    project = result.project
    reference = np.zeros((project.channels, result.source_region_stop - result.source_region_start), dtype=np.float64)
    for track in sorted(project.tracks, key=lambda item: item.name):
        values = result.sources[track.source].samples.astype(np.float64)
        reference += (values * track.gain).astype(np.float32)
    reference *= project.gain
    expected = reference.astype(np.float32)
    actual = project.render(result.sources).audio.samples
    if not np.isfinite(expected).all() or not np.array_equal(actual, expected):
        raise AudioIntegrityError("thawed project playback differs from independent source sum")
    return {"frames": actual.shape[1], "channels": actual.shape[0], "sample_values_verified": True,
            "negative_zero_sign_verified": False, "original_mixer_reconstructed": False}


def publish_thaw(path: str | Path, freeze: VerifiedFreeze, plan: ThawPlan, *,
                 expected_sha256: str | None = None, overwrite: bool = False) -> VerifiedSampleBundle:
    result = thaw_mix(freeze, plan)
    verify_thaw_render(result)
    data = create_bundle(result.project, result.sources)
    verified = verify_bundle(data, expected_sha256=expected_sha256)
    _atomic_publish(Path(path), data, suffix=".zip", overwrite=overwrite)
    return verified
