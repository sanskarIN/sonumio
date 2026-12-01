"""Frame-domain, non-destructive multitrack audio editing contracts.

A clip refers to a fixed source interval at the session sample rate. It can
be trimmed, split, moved, reversed or crossfaded without changing its asset.
Unlike musical note or step sequencing, no implicit tempo conversion or
pitch/time scaling occurs. All geometry is half-open and integer-valued.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from .contracts import AudioBuffer, AudioSpec, AudioLayout, check_rate
from .errors import AudioLimitError
from .sample_asset_identity import SourceIdentity
from .sample_sequence import MAX_FRAMES, SequenceError, _integer, _label, _number, _tuple

MAX_CLIP_ASSETS = 64
MAX_CLIP_TRACKS = 32
MAX_CLIPS = 4096
MAX_CLIP_AUTOMATION = 512
MAX_CLIP_TOTAL_AUTOMATION = 8192
MAX_CLIP_SOURCE_BYTES = 96 * 1024 * 1024
MAX_CLIP_VOICES = 64
MAX_CLIP_WORK = 80_000_000
MAX_CLIP_OUTPUT_BYTES = 32 * 1024 * 1024
MAX_CLIP_BLOCK = 65536


@dataclass(frozen=True, slots=True, order=True)
class ClipRegion:
    start: int
    stop: int

    def __post_init__(self):
        _integer(self.start, "region start", 0, MAX_FRAMES - 1)
        _integer(self.stop, "region stop", self.start + 1, MAX_FRAMES)

    @property
    def frames(self) -> int:
        return self.stop - self.start

    def intersect(self, other: ClipRegion) -> ClipRegion | None:
        if type(other) is not ClipRegion:
            raise SequenceError("expected ClipRegion")
        start, stop = max(self.start, other.start), min(self.stop, other.stop)
        return ClipRegion(start, stop) if start < stop else None


@dataclass(frozen=True, slots=True)
class ClipGainPoint:
    frame: int
    value: float

    def __post_init__(self):
        _integer(self.frame, "automation frame", 0, MAX_FRAMES - 1)
        _number(self.value, "automation gain", 0, 4)


@dataclass(frozen=True, slots=True)
class ClipGainCurve:
    """Linear interpolation, constant extrapolation; local frame coordinates."""
    points: tuple[ClipGainPoint, ...]

    def __post_init__(self):
        _tuple(self.points, ClipGainPoint, "gain points", 1, MAX_CLIP_AUTOMATION)
        frames = tuple(p.frame for p in self.points)
        if frames != tuple(sorted(set(frames))):
            raise SequenceError("gain curve must be strictly ordered")


@dataclass(frozen=True, slots=True)
class ClipTrack:
    name: str
    gain: float = 1.
    pan: float = 0.
    mute: bool = False
    curve: ClipGainCurve | None = None

    def __post_init__(self):
        _label(self.name, "clip track name")
        _number(self.gain, "clip track gain", 0, 4)
        _number(self.pan, "clip track pan", -1, 1)
        if type(self.mute) is not bool:
            raise SequenceError("track mute must be Boolean")
        if self.curve is not None and type(self.curve) is not ClipGainCurve:
            raise SequenceError("invalid track automation")


@dataclass(frozen=True, slots=True)
class AudioClip:
    name: str
    track: str
    source: str
    start: int
    source_start: int
    source_stop: int
    gain: float = 1.
    pan: float = 0.
    reverse: bool = False
    fade_in: int = 0
    fade_out: int = 0
    fade_shape: str = "linear"
    curve: ClipGainCurve | None = None
    # An original clip envelope is retained when trimming/splitting, so
    # edits do not silently restart fade or automation at the new boundary.
    envelope_offset: int = 0
    envelope_frames: int | None = None

    def __post_init__(self):
        for field in ("name", "track", "source"):
            _label(getattr(self, field), "clip " + field)
        _integer(self.start, "clip start", 0, MAX_FRAMES - 1)
        _integer(self.source_start, "clip source start", 0, MAX_FRAMES - 1)
        _integer(self.source_stop, "clip source stop", self.source_start + 1, MAX_FRAMES)
        if self.stop > MAX_FRAMES:
            raise AudioLimitError("clip exceeds bounded timeline")
        _number(self.gain, "clip gain", 0, 4)
        _number(self.pan, "clip pan", -1, 1)
        if type(self.reverse) is not bool:
            raise SequenceError("clip reverse must be Boolean")
        _integer(self.envelope_offset, "envelope offset", 0, MAX_FRAMES - 1)
        if self.envelope_frames is None and self.envelope_offset:
            raise SequenceError("explicit envelope extent required for offset clips")
        if self.envelope_frames is not None:
            _integer(self.envelope_frames, "envelope extent", self.envelope_offset + self.frames, MAX_FRAMES)
        extent = self.envelope_extent
        _integer(self.fade_in, "fade in", 0, extent)
        _integer(self.fade_out, "fade out", 0, extent)
        if self.fade_in + self.fade_out > extent:
            raise SequenceError("clip fades overlap")
        if self.fade_shape not in ("linear", "equal-power", "smoothstep"):
            raise SequenceError("unsupported clip fade shape")
        if self.curve is not None:
            if type(self.curve) is not ClipGainCurve or self.curve.points[-1].frame >= extent:
                raise SequenceError("clip automation exceeds original envelope")

    @property
    def frames(self) -> int:
        return self.source_stop - self.source_start

    @property
    def stop(self) -> int:
        return self.start + self.frames

    @property
    def envelope_extent(self) -> int:
        return self.frames if self.envelope_frames is None else self.envelope_frames

    @property
    def region(self) -> ClipRegion:
        return ClipRegion(self.start, self.stop)


@dataclass(frozen=True, slots=True)
class ClipSession:
    sample_rate: int
    frames: int
    channels: int
    assets: tuple[SourceIdentity, ...]
    tracks: tuple[ClipTrack, ...]
    clips: tuple[AudioClip, ...]
    master_gain: float = 1.

    def __post_init__(self):
        check_rate(self.sample_rate)
        _integer(self.channels, "clip output channels", 1, 2)
        AudioSpec(self.sample_rate, AudioLayout.for_channels(self.channels), self.frames)
        _tuple(self.assets, SourceIdentity, "clip assets", 0, MAX_CLIP_ASSETS)
        _tuple(self.tracks, ClipTrack, "clip tracks", 1, MAX_CLIP_TRACKS)
        _tuple(self.clips, AudioClip, "audio clips", 0, MAX_CLIPS)
        _number(self.master_gain, "clip master gain", 0, 4)
        assets = {asset.name: asset for asset in self.assets}
        tracks = {track.name: track for track in self.tracks}
        clips = {clip.name: clip for clip in self.clips}
        if len(assets) != len(self.assets) or len(tracks) != len(self.tracks) or len(clips) != len(self.clips):
            raise SequenceError("duplicate clip session identity")
        if sum(asset.spec.byte_count for asset in self.assets) > MAX_CLIP_SOURCE_BYTES:
            raise AudioLimitError("clip session exceeds aggregate source bytes")
        if any(asset.sample_rate != self.sample_rate or asset.channels > self.channels for asset in self.assets):
            raise SequenceError("clip assets require matching sample rate and compatible channels")
        points = 0
        for track in self.tracks:
            if self.channels == 1 and track.pan:
                raise SequenceError("mono output cannot pan tracks")
            if track.curve is not None:
                if track.curve.points[-1].frame >= self.frames:
                    raise SequenceError("track automation exceeds session")
                points += len(track.curve.points)
        for clip in self.clips:
            if clip.track not in tracks or clip.source not in assets:
                raise SequenceError("clip references unknown track or asset")
            asset = assets[clip.source]
            if clip.stop > self.frames or clip.source_stop > asset.frames:
                raise SequenceError("clip lies outside session or source")
            if self.channels == 1 and clip.pan:
                raise SequenceError("mono output cannot pan clips")
            if asset.channels == 2 and clip.pan:
                raise SequenceError("stereo source clip pan requires explicit channel conversion")
            if clip.curve is not None:
                points += len(clip.curve.points)
        if points > MAX_CLIP_TOTAL_AUTOMATION:
            raise AudioLimitError("session automation exceeds aggregate point limit")

    def bind(self, sources: Mapping[str, AudioBuffer]) -> Mapping[str, AudioBuffer]:
        if not isinstance(sources, Mapping) or set(sources) != {asset.name for asset in self.assets}:
            raise SequenceError("clip asset bindings must exactly match the session")
        snapshot = dict(sources)
        for asset in self.assets:
            asset.verify(snapshot[asset.name])
        return MappingProxyType(snapshot)

    @property
    def region(self) -> ClipRegion:
        return ClipRegion(0, self.frames)
