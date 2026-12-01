"""Bounded deterministic rendering of source-bound audio clip sessions.

The rendering clock is always the original session clock. Every envelope
is evaluated at an absolute integer position, so regional renders and block
partitions produce the same float32 PCM. Overrange samples stay explicit.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import math
from types import MappingProxyType
from typing import Iterator, Mapping

import numpy as np

from .contracts import AudioBuffer, make_buffer
from .errors import AudioLimitError
from .sample_sequence import SequenceError, _integer
from .sample_clip_model import (AudioClip, ClipGainCurve, ClipRegion, ClipSession,
    MAX_CLIP_BLOCK, MAX_CLIP_OUTPUT_BYTES, MAX_CLIP_VOICES, MAX_CLIP_WORK)

MAX_RENDER_BLOCKS = 8192
MAX_BLOCK_WORK_BYTES = 96 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class ClipRenderOptions:
    region: ClipRegion
    block_frames: int = 4096
    retain_tracks: tuple[str, ...] = ()
    solo_tracks: tuple[str, ...] = ()

    def __post_init__(self):
        if type(self.region) is not ClipRegion:
            raise SequenceError("expected clip render region")
        _integer(self.block_frames, "clip block size", 1, MAX_CLIP_BLOCK)
        for names in (self.retain_tracks, self.solo_tracks):
            if (type(names) is not tuple or len(names) > 32
                    or any(type(n) is not str for n in names) or len(set(names)) != len(names)):
                raise SequenceError("expected unique bounded clip track selection")


@dataclass(frozen=True, slots=True)
class ClipRenderBudget:
    frames: int
    voices: int
    active_clips: int
    source_work_frames: int
    work_units: int
    block_bytes: int
    materialized_bytes: int

    def as_dict(self):
        return {**asdict(self), "source_verified": False}


def inspect_clip_render(session: ClipSession, options: ClipRenderOptions) -> ClipRenderBudget:
    if type(session) is not ClipSession or type(options) is not ClipRenderOptions:
        raise SequenceError("expected session and render options")
    if options.region.stop > session.frames:
        raise SequenceError("render region exceeds session")
    names = {track.name for track in session.tracks}
    if (set(options.retain_tracks) | set(options.solo_tracks)) - names:
        raise SequenceError("unknown clip track selection")
    if (options.region.frames + options.block_frames - 1) // options.block_frames > MAX_RENDER_BLOCKS:
        raise AudioLimitError("clip render exceeds block count budget")
    active_tracks = {track.name for track in session.tracks if not track.mute and
                     (not options.solo_tracks or track.name in options.solo_tracks)}
    edges = []
    clips = source_frames = 0
    for clip in session.clips:
        span = clip.region.intersect(options.region)
        if span is None or clip.track not in active_tracks:
            continue
        clips += 1
        source_frames += span.frames
        edges.extend(((span.start, 1), (span.stop, -1)))
    voices = count = 0
    for _, change in sorted(edges):
        count += change
        voices = max(count, voices)
    if voices > MAX_CLIP_VOICES:
        raise AudioLimitError("clip render exceeds simultaneous voice cap")
    work = (source_frames * 24 + options.region.frames * (len(session.tracks) * 4 + 2)) * session.channels
    if work > MAX_CLIP_WORK:
        raise AudioLimitError("clip render exceeds arithmetic work budget")
    block = min(options.block_frames, options.region.frames)
    block_bytes = block * session.channels * 8 * (len(session.tracks) + 12 + len(options.retain_tracks))
    if block_bytes > MAX_BLOCK_WORK_BYTES:
        raise AudioLimitError("clip block working memory exceeds limit")
    materialized = options.region.frames * session.channels * 4 * (1 + len(options.retain_tracks))
    return ClipRenderBudget(options.region.frames, voices, clips, source_frames, work, block_bytes, materialized)


def evaluate_curve(curve: ClipGainCurve | None, positions: np.ndarray) -> np.ndarray:
    if curve is None:
        return np.ones(positions.shape, dtype=np.float64)
    return np.interp(positions, [p.frame for p in curve.points], [p.value for p in curve.points])


def fade_values(shape: str, x: np.ndarray) -> np.ndarray:
    if shape == "linear":
        return x
    if shape == "equal-power":
        return np.sin(x * (math.pi / 2))
    return x * x * (3 - 2 * x)


def clip_envelope(clip: AudioClip, local_frames: np.ndarray) -> np.ndarray:
    positions = local_frames + clip.envelope_offset
    gain = evaluate_curve(clip.curve, positions) * clip.gain
    if clip.fade_in:
        ratio = np.clip(positions / max(1, clip.fade_in - 1), 0, 1)
        if clip.fade_in == 1:
            ratio = np.where(positions == 0, 0., 1.)
        gain *= fade_values(clip.fade_shape, ratio)
    if clip.fade_out:
        remaining = clip.envelope_extent - 1 - positions
        ratio = np.clip(remaining / max(1, clip.fade_out - 1), 0, 1)
        if clip.fade_out == 1:
            ratio = np.where(remaining == 0, 0., 1.)
        gain *= fade_values(clip.fade_shape, ratio)
    return gain


def _clip_pcm(clip: AudioClip, source: AudioBuffer, region: ClipRegion, channels: int) -> np.ndarray:
    local_start, local_stop = region.start - clip.start, region.stop - clip.start
    if clip.reverse:
        data = source.samples[:, clip.source_stop-local_stop:clip.source_stop-local_start][:, ::-1]
    else:
        data = source.samples[:, clip.source_start+local_start:clip.source_start+local_stop]
    values = data.astype(np.float64) * clip_envelope(clip, np.arange(local_start, local_stop))
    if source.channels == 1 and channels == 2:
        angle = (clip.pan + 1) * math.pi / 4
        return np.vstack((values[0] * math.cos(angle), values[0] * math.sin(angle)))
    return values


def _canonical(samples: np.ndarray, rate: int, note: str) -> AudioBuffer:
    if not np.isfinite(samples).all() or np.max(np.abs(samples)) > np.finfo(np.float32).max:
        raise AudioLimitError("clip mix exceeds finite float32 range")
    return make_buffer(samples.astype(np.float32), rate, source_note=note)


@dataclass(frozen=True, slots=True)
class ClipRenderBlock:
    region: ClipRegion
    audio: AudioBuffer
    tracks: Mapping[str, AudioBuffer]


@dataclass(frozen=True, slots=True)
class ClipRenderResult:
    region: ClipRegion
    audio: AudioBuffer
    tracks: Mapping[str, AudioBuffer]
    budget: ClipRenderBudget

    def summary(self):
        def stats(audio):
            pcm = audio.samples.astype(np.float64)
            return {"frames": audio.frames, "peak": float(np.max(np.abs(pcm))),
                    "rms": float(np.sqrt(np.mean(pcm**2))), "overrange_samples": int(np.count_nonzero(np.abs(pcm) > 1))}
        return {"protocol": "sonumio-frame-clip-render-v1", "region": asdict(self.region),
                "sample_rate": self.audio.sample_rate, "channels": self.audio.channels,
                "master": stats(self.audio), "tracks": {n: stats(v) for n, v in self.tracks.items()},
                "budget": asdict(self.budget), "source_verified": True,
                "clipping_applied": False, "normalization_applied": False, "model_inference": False}


class PreparedClipSession:
    def __init__(self, session: ClipSession, sources: Mapping[str, AudioBuffer], options: ClipRenderOptions):
        self.budget = inspect_clip_render(session, options)
        self.session = session
        self.sources = session.bind(sources)
        self.options = options
        self._tracks = tuple(sorted(session.tracks, key=lambda item: item.name))
        self._clips = tuple(sorted(session.clips, key=lambda item: (item.start, item.track, item.name)))

    def blocks(self) -> Iterator[ClipRenderBlock]:
        opts, session = self.options, self.session
        active = {track.name for track in self._tracks if not track.mute and
                  (not opts.solo_tracks or track.name in opts.solo_tracks)}
        # Sweep active intervals instead of inspecting every clip for every block.
        candidates = iter(c for c in self._clips if c.track in active and c.stop > opts.region.start)
        upcoming = next(candidates, None)
        playing = []
        for start in range(opts.region.start, opts.region.stop, opts.block_frames):
            stop = min(opts.region.stop, start + opts.block_frames)
            region = ClipRegion(start, stop)
            playing = [c for c in playing if c.stop > start]
            while upcoming is not None and upcoming.start < stop:
                if upcoming.stop > start:
                    playing.append(upcoming)
                upcoming = next(candidates, None)
            arrays = {track.name: np.zeros((session.channels, region.frames), dtype=np.float64) for track in self._tracks}
            for clip in playing:
                overlap = clip.region.intersect(region)
                if overlap is not None:
                    arrays[clip.track][:, overlap.start-start:overlap.stop-start] += _clip_pcm(
                        clip, self.sources[clip.source], overlap, session.channels)
            master = np.zeros((session.channels, region.frames), dtype=np.float64)
            positions = np.arange(start, stop)
            for track in self._tracks:
                signal = arrays[track.name]
                signal *= track.gain * evaluate_curve(track.curve, positions)
                if session.channels == 2:
                    # Balance, not mono pan: never silently collapse channels.
                    signal[0] *= 1 - max(0., track.pan)
                    signal[1] *= 1 + min(0., track.pan)
                master += signal
            master *= session.master_gain
            yield ClipRenderBlock(region, _canonical(master, session.sample_rate, "clip session master"),
                MappingProxyType({name: _canonical(arrays[name], session.sample_rate, "clip session track") for name in opts.retain_tracks}))

    def render(self) -> ClipRenderResult:
        if self.budget.materialized_bytes > MAX_CLIP_OUTPUT_BYTES:
            raise AudioLimitError("clip render exceeds materialized output budget; use blocks")
        session, opts = self.session, self.options
        master = np.empty((session.channels, opts.region.frames), dtype=np.float32)
        tracks = {name: np.empty_like(master) for name in opts.retain_tracks}
        position = opts.region.start
        for block in self.blocks():
            if block.region.start != position:
                raise SequenceError("clip renderer produced discontinuous output")
            sl = slice(position - opts.region.start, block.region.stop - opts.region.start)
            master[:, sl] = block.audio.samples
            for name, audio in block.tracks.items():
                tracks[name][:, sl] = audio.samples
            position = block.region.stop
        if position != opts.region.stop:
            raise SequenceError("clip renderer produced incomplete output")
        return ClipRenderResult(opts.region, make_buffer(master, session.sample_rate),
            MappingProxyType({n: make_buffer(a, session.sample_rate) for n,a in tracks.items()}), self.budget)


def render_clips(session: ClipSession, sources: Mapping[str, AudioBuffer], options: ClipRenderOptions) -> ClipRenderResult:
    return PreparedClipSession(session, sources, options).render()
