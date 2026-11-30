"""Deterministic offline playback transport for a prepared sample project.

The transport models play/pause/seek/loop behavior without opening an audio
hardware device. A pull returns immutable PCM and a mapping from emitted
stream frames back to absolute project frames. It is synchronous and not
safe to use directly in a low-latency audio callback. Loop joins are not
crossfaded or automatically normalized. Failed pulls do not advance state.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256

import numpy as np

from .contracts import AudioBuffer, make_buffer
from .errors import AudioLimitError
from .sample_sequence import SequenceError, _integer
from .sample_sequence_preview import FrameRegion, PreparedPreview, PreviewStem, signal_stats

MAX_PACKET_FRAMES = 65536
MAX_SEGMENTS_PER_PACKET = 128
MAX_PACKET_PCM_BYTES = 8 * 1024 * 1024
MAX_EMITTED_FRAMES = 2**63 - 1


@dataclass(frozen=True, slots=True)
class TransportSnapshot:
    state: str
    cursor: int
    emitted_frames: int
    epoch: int
    loop_wraps: int
    loop: FrameRegion | None
    region: FrameRegion
    sample_rate: int
    channels: int


@dataclass(frozen=True, slots=True)
class PlaybackSegment:
    stream_start: int
    stream_stop: int
    project_start: int
    project_stop: int
    loop_iteration: int

    @property
    def frames(self) -> int:
        return self.project_stop - self.project_start


@dataclass(frozen=True, slots=True)
class TransportPacket:
    audio: AudioBuffer
    stems: tuple[PreviewStem, ...]
    segments: tuple[PlaybackSegment, ...]
    before: TransportSnapshot
    after: TransportSnapshot

    def as_dict(self) -> dict:
        def record(audio):
            return {"pcm_sha256": sha256(audio.samples.astype("<f4", copy=False).tobytes()).hexdigest(),
                    "signal": asdict(signal_stats(audio))}
        return {"protocol": "sonumio-offline-transport-packet-v1", "frames": self.audio.frames,
                "master": record(self.audio), "stems": {stem.name: record(stem.audio) for stem in self.stems},
                "segments": [asdict(segment) for segment in self.segments], "before": asdict(self.before),
                "after": asdict(self.after), "loop_crossfade_applied": False, "hardware_playback": False}


class PreviewTransport:
    """Single-owner offline playback cursor over a validated prepared preview."""

    def __init__(self, preview: PreparedPreview) -> None:
        if type(preview) is not PreparedPreview:
            raise SequenceError("expected PreparedPreview")
        self._initialize(preview)

    def _initialize(self, preview) -> None:
        self._preview = preview
        self._state = "paused"
        self._cursor = preview.region.start
        self._emitted = 0
        self._epoch = 0
        self._wraps = 0
        self._loop: FrameRegion | None = None

    @property
    def snapshot(self) -> TransportSnapshot:
        return TransportSnapshot(self._state, self._cursor, self._emitted, self._epoch, self._wraps,
                                 self._loop, self._preview.region, self._preview.sample_rate, self._preview.channels)

    def play(self) -> TransportSnapshot:
        if self._cursor == self._preview.region.stop:
            raise SequenceError("transport reached end; seek or stop before playing")
        self._state = "playing"
        return self.snapshot

    def pause(self) -> TransportSnapshot:
        if self._state == "playing":
            self._state = "paused"
        return self.snapshot

    def stop(self) -> TransportSnapshot:
        self._state = "paused"
        self._cursor = self._loop.start if self._loop is not None else self._preview.region.start
        self._epoch += 1
        self._wraps = 0
        return self.snapshot

    def seek(self, frame: int) -> TransportSnapshot:
        region = self._preview.region
        _integer(frame, "transport seek frame", region.start, region.stop)
        if self._loop is not None and not self._loop.start <= frame < self._loop.stop:
            raise SequenceError("seek lies outside active loop; clear loop first")
        self._cursor = frame
        self._epoch += 1
        self._wraps = 0
        if frame == region.stop:
            self._state = "ended"
        elif self._state == "ended":
            self._state = "paused"
        return self.snapshot

    def set_loop(self, region: FrameRegion | None, *, reposition: bool = False) -> TransportSnapshot:
        if type(reposition) is not bool:
            raise SequenceError("loop reposition must be boolean")
        if region is not None:
            if type(region) is not FrameRegion or not self._preview.region.start <= region.start < region.stop <= self._preview.region.stop:
                raise SequenceError("loop lies outside prepared region")
            if not region.start <= self._cursor < region.stop:
                if not reposition:
                    raise SequenceError("cursor lies outside loop; explicitly reposition")
                self._cursor = region.start
                if self._state == "ended":
                    self._state = "paused"
        self._loop = region
        self._epoch += 1
        self._wraps = 0
        return self.snapshot

    def _segments(self, frames: int) -> tuple[tuple[PlaybackSegment, ...], int, int, str]:
        cursor = self._cursor
        wraps = self._wraps
        emitted = self._emitted
        left = frames
        segments = []
        state = self._state
        while left:
            stop = self._loop.stop if self._loop else self._preview.region.stop
            count = min(left, stop - cursor)
            if count <= 0:
                raise SequenceError("invalid transport cursor state")
            segments.append(PlaybackSegment(emitted, emitted + count, cursor, cursor + count, wraps))
            if len(segments) > MAX_SEGMENTS_PER_PACKET:
                raise AudioLimitError("transport packet crosses too many loop segments")
            left -= count
            emitted += count
            cursor += count
            if cursor == stop:
                if self._loop is not None:
                    cursor = self._loop.start
                    wraps += 1
                else:
                    state = "ended"
                    break
        return tuple(segments), cursor, wraps, state

    def pull(self, frames: int) -> TransportPacket | None:
        """Render up to frames, without padding the final non-looped packet."""
        _integer(frames, "transport packet frames", 1, MAX_PACKET_FRAMES)
        if self._state != "playing":
            return None
        before = self.snapshot
        segments, cursor, wraps, state = self._segments(frames)
        count = sum(segment.frames for segment in segments)
        if self._emitted + count > MAX_EMITTED_FRAMES:
            raise AudioLimitError("transport stream frame counter exceeds bound")
        names = self._preview.track_names if self._preview.retains_stems else ()
        channels = self._preview.channels
        if count * channels * 4 * (1 + len(names)) > MAX_PACKET_PCM_BYTES:
            raise AudioLimitError("transport packet exceeds retained PCM byte budget")
        output = np.empty((channels, count), dtype=np.float32)
        tracks = {name: np.empty_like(output) for name in names}
        for segment in segments:
            rendered = self._preview.render(FrameRegion(segment.project_start, segment.project_stop))
            target = slice(segment.stream_start - self._emitted, segment.stream_stop - self._emitted)
            output[:, target] = rendered.audio.samples
            for stem in rendered.stems:
                tracks[stem.name][:, target] = stem.audio.samples
        audio = make_buffer(output, self._preview.sample_rate, source_note="offline transport packet")
        stems = tuple(PreviewStem(name, make_buffer(tracks[name], self._preview.sample_rate,
                                                  source_note="offline transport stem")) for name in names)
        # Cursor commits only after every requested segment and buffer succeeds.
        self._cursor = cursor
        self._wraps = wraps
        self._emitted += count
        self._state = state
        return TransportPacket(audio, stems, segments, before, self.snapshot)
