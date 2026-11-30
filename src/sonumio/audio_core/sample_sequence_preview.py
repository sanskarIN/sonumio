"""Frame-exact region audition and post-track gain automation.

A preview uses the original arrangement clock, including the deterministic
probability decisions and all fade tails of voices that began before the
requested region. It never recompiles a cropped arrangement or changes the
project. The full timeline remains subject to the original renderer's limits.
Only intersecting source positions and region-sized mix buffers are allocated.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Mapping

import numpy as np

from .contracts import AudioBuffer, AudioLayout, AudioSpec, make_buffer
from .errors import AudioLimitError
from .sample_sequence import SequenceError, SequencePlan, _integer, _label, _number
from .sample_sequence_tracks import (
    MAX_MIX_WORK_BYTES, MAX_TRACKS, PlacementRoute, SampleTrack, _preflight,
)
from .sample_slicer import SampleSlice

MAX_GAIN_POINTS = 1024
MAX_REGION_SAMPLES = 8_000_000
MAX_REGION_WORK_BYTES = 192 * 1024 * 1024
MAX_FRAME = 120 * 192000


@dataclass(frozen=True, slots=True)
class FrameRegion:
    start: int
    stop: int

    def __post_init__(self) -> None:
        _integer(self.start, "region start", 0, MAX_FRAME - 1)
        _integer(self.stop, "region stop", self.start + 1, MAX_FRAME)

    @property
    def frames(self) -> int:
        return self.stop - self.start

    def intersection(self, start: int, stop: int) -> tuple[int, int] | None:
        a, b = max(self.start, start), min(self.stop, stop)
        return (a, b) if a < b else None

    @classmethod
    def from_ticks(cls, plan: SequencePlan, sample_rate: int, start: int, stop: int) -> FrameRegion:
        if type(plan) is not SequencePlan:
            raise SequenceError("expected SequencePlan")
        _integer(start, "start tick", 0, plan.length_ticks - 1)
        _integer(stop, "stop tick", start + 1, plan.length_ticks)
        clock = plan.tempo.clock(sample_rate)
        return cls(clock.frame(start), clock.frame(stop))


@dataclass(frozen=True, slots=True)
class GainPoint:
    frame: int
    gain: float

    def __post_init__(self) -> None:
        _integer(self.frame, "gain frame", 0, MAX_FRAME)
        _number(self.gain, "automation gain", 0, 2)


@dataclass(frozen=True, slots=True)
class GainCurve:
    """Piecewise linear gain on absolute output frames, with held endpoints."""
    points: tuple[GainPoint, ...]
    mode: str = "linear"

    def __post_init__(self) -> None:
        if (type(self.points) is not tuple or not 1 <= len(self.points) <= MAX_GAIN_POINTS
                or any(type(point) is not GainPoint for point in self.points)):
            raise SequenceError("expected bounded gain points")
        if any(a.frame >= b.frame for a, b in zip(self.points, self.points[1:])):
            raise SequenceError("gain points must increase strictly")
        if self.mode not in ("linear", "hold"):
            raise SequenceError("gain interpolation must be linear or hold")

    def values(self, region: FrameRegion) -> np.ndarray:
        if type(region) is not FrameRegion:
            raise SequenceError("expected FrameRegion")
        if region.frames > MAX_REGION_SAMPLES:
            raise AudioLimitError("gain envelope exceeds preview work budget")
        positions = np.arange(region.start, region.stop, dtype=np.float64)
        frames = np.array([point.frame for point in self.points], dtype=np.float64)
        gains = np.array([point.gain for point in self.points], dtype=np.float64)
        if self.mode == "linear":
            return np.interp(positions, frames, gains)
        indices = np.searchsorted(frames, positions, side="right") - 1
        return gains[np.maximum(indices, 0)]


@dataclass(frozen=True, slots=True)
class TrackControl:
    track: str
    mute: bool = False
    solo: bool = False
    gain: float = 1.
    curve: GainCurve | None = None

    def __post_init__(self) -> None:
        _label(self.track, "controlled track")
        if type(self.mute) is not bool or type(self.solo) is not bool:
            raise SequenceError("mute and solo must be booleans")
        _number(self.gain, "audition gain", 0, 2)
        if self.curve is not None and type(self.curve) is not GainCurve:
            raise SequenceError("expected track gain curve")


@dataclass(frozen=True, slots=True)
class PreviewOptions:
    region: FrameRegion
    controls: tuple[TrackControl, ...] = ()
    master_curve: GainCurve | None = None
    retain_stems: bool = False

    def __post_init__(self) -> None:
        if type(self.region) is not FrameRegion:
            raise SequenceError("expected preview region")
        if (type(self.controls) is not tuple or len(self.controls) > MAX_TRACKS
                or any(type(c) is not TrackControl for c in self.controls)):
            raise SequenceError("expected bounded track controls")
        if len({c.track for c in self.controls}) != len(self.controls):
            raise SequenceError("duplicate track control")
        if self.master_curve is not None and type(self.master_curve) is not GainCurve:
            raise SequenceError("expected master gain curve")
        if type(self.retain_stems) is not bool:
            raise SequenceError("retain_stems must be boolean")


@dataclass(frozen=True, slots=True)
class SignalStats:
    peak: float
    rms: float
    overrange_samples: int
    sample_count: int

    @property
    def overrange_fraction(self) -> float:
        return self.overrange_samples / self.sample_count


def signal_stats(audio: AudioBuffer) -> SignalStats:
    if not isinstance(audio, AudioBuffer):
        raise SequenceError("expected audio buffer")
    samples = audio.samples
    return SignalStats(float(np.max(np.abs(samples))),
                       float(np.sqrt(np.mean(samples.astype(np.float64) ** 2))),
                       int(np.count_nonzero(np.abs(samples) > 1.)), int(samples.size))


@dataclass(frozen=True, slots=True)
class PreviewTrackReport:
    track: str
    active: bool
    muted: bool
    solo: bool
    intersecting_voices: int
    rendered_voice_frames: int
    track_gain: float
    audition_gain: float
    automated: bool
    signal: SignalStats


@dataclass(frozen=True, slots=True)
class PreviewReport:
    sample_rate: int
    channels: int
    region: FrameRegion
    full_frames: int
    full_event_count: int
    skipped_count: int
    region_voice_count: int
    rendered_voice_frames: int
    master_gain: float
    master_automated: bool
    tracks: tuple[PreviewTrackReport, ...]
    output: SignalStats
    estimated_region_work_bytes: int
    protocol: str = "sonumio-sample-preview-v1"

    def as_dict(self) -> dict:
        return {**asdict(self), "clipping_applied": False,
                "normalization_applied": False, "source_mutated": False,
                "model_inference": False, "stem_stage": "post-track/pre-master"}


@dataclass(frozen=True, slots=True)
class PreviewStem:
    name: str
    audio: AudioBuffer


@dataclass(frozen=True, slots=True)
class PreviewResult:
    audio: AudioBuffer
    report: PreviewReport
    stems: tuple[PreviewStem, ...] = ()


def _render_voice_region(source: AudioBuffer, span: SampleSlice, event,
                         gain: float, begin: int, end: int,
                         duration: int) -> np.ndarray:
    """Match sampler arithmetic and fades on a half-open local voice interval."""
    step = event.step
    indices = np.arange(begin, end, dtype=np.float64)
    local = np.clip(indices * step.rate, 0, span.frames - 1)
    if step.reverse:
        local = span.frames - 1 - local
    absolute = span.start_frame + local
    first = np.floor(absolute).astype(np.intp)
    second = np.minimum(first + 1, span.stop_frame - 1)
    fraction = absolute - first
    values = (source.samples[:, first].astype(np.float64) * (1 - fraction[None, :])
              + source.samples[:, second].astype(np.float64) * fraction[None, :])
    fade = min(step.fade_frames, duration // 2)
    if fade:
        head_end = min(end, fade)
        if begin < head_end:
            ramp = (np.arange(begin, head_end, dtype=np.float64) + 1) / (fade + 1)
            values[:, :head_end - begin] *= ramp[None, :]
        tail_begin = max(begin, duration - fade)
        if tail_begin < end:
            ramp = (duration - np.arange(tail_begin, end, dtype=np.float64)) / (fade + 1)
            values[:, tail_begin - begin:] *= ramp[None, :]
    values *= event.velocity
    return values * gain


def _as_buffer(values: np.ndarray, sample_rate: int, note: str) -> AudioBuffer:
    peak = float(np.max(np.abs(values)))
    if not math.isfinite(peak) or peak > float(np.finfo(np.float32).max):
        raise AudioLimitError("preview exceeds finite float32 range")
    return make_buffer(values.astype(np.float32), sample_rate, source_note=note)


class PreparedPreview:
    """Immutable-source renderer prepared once for a bounded authored region.

    Subsequent windows reuse compiled events and verified topology. Each
    window independently reproduces the original absolute-clock arithmetic;
    no filter state or stochastic decisions are restarted at block edges.
    This is an offline helper, not a realtime audio-device callback.
    """

    __slots__ = ("_tracks", "_compiled", "_grouped", "_options", "_channels", "_gain", "_controls", "_any_solo")

    def __init__(self, plan: SequencePlan, tracks: tuple[SampleTrack, ...],
                 routes: tuple[PlacementRoute, ...], options: PreviewOptions,
                 *, channels: int = 2, gain: float = .5, tail_frames: int = 0) -> None:
        if type(options) is not PreviewOptions:
            raise SequenceError("expected PreviewOptions")
        _number(gain, "master gain", 0, 1)
        compiled, grouped, _ = _preflight(plan, tracks, routes, channels, tail_frames)
        if options.region.stop > compiled.frames:
            raise SequenceError("preview region exceeds compiled output")
        controls = {control.track: control for control in options.controls}
        if set(controls) - set(grouped):
            raise SequenceError("unknown preview track control")
        for curve in (options.master_curve, *(c.curve for c in options.controls)):
            if curve is not None and curve.points[-1].frame >= compiled.frames:
                raise SequenceError("gain point outside compiled output")
        self._tracks = tuple(sorted(tracks, key=lambda item: item.name))
        self._compiled = compiled
        self._grouped = {name: tuple(events) for name, events in grouped.items()}
        self._options = options
        self._channels = channels
        self._gain = gain
        self._controls = controls
        self._any_solo = any(c.solo for c in controls.values())

    @property
    def region(self) -> FrameRegion:
        return self._options.region

    @property
    def sample_rate(self) -> int:
        return self._compiled.sample_rate

    @property
    def channels(self) -> int:
        return self._channels

    @property
    def track_names(self) -> tuple[str, ...]:
        return tuple(track.name for track in self._tracks)

    @property
    def retains_stems(self) -> bool:
        return self._options.retain_stems

    def render(self, region: FrameRegion | None = None) -> PreviewResult:
        if region is None:
            region = self.region
        if type(region) is not FrameRegion or not self.region.start <= region.start < region.stop <= self.region.stop:
            raise SequenceError("window lies outside prepared preview region")
        tracks, compiled, grouped = self._tracks, self._compiled, self._grouped
        options, channels, gain = self._options, self._channels, self._gain
        controls, any_solo = self._controls, self._any_solo
        spec = AudioSpec(compiled.sample_rate, AudioLayout.for_channels(channels), region.frames)
        if region.frames * channels > MAX_REGION_SAMPLES:
            raise AudioLimitError("preview region exceeds output sample budget")
        # Conservative allowance for voice interpolation arrays, working mixes,
        # conversion, diagnostics, envelopes and all retained immutable stems.
        work_bytes = spec.byte_count * (32 + (len(tracks) if options.retain_stems else 0))
        if work_bytes > min(MAX_MIX_WORK_BYTES, MAX_REGION_WORK_BYTES):
            raise AudioLimitError("preview exceeds work memory budget")
        output = np.zeros((channels, region.frames), dtype=np.float64)
        reports = []
        stems = []
        for track in tracks:
            control = controls.get(track.name, TrackControl(track.name))
            active = not control.mute and (not any_solo or control.solo)
            values = np.zeros_like(output)
            count = work = 0
            if active:
                for event in grouped[track.name]:
                    step = event.step
                    span = track.slices[step.slice_index]
                    duration = math.ceil(span.frames / step.rate)
                    intersection = region.intersection(event.frame, event.frame + duration)
                    if intersection is None:
                        continue
                    start, stop = intersection
                    voice = _render_voice_region(track.source, span, event, track.gain,
                                                 start - event.frame, stop - event.frame, duration)
                    target = slice(start - region.start, stop - region.start)
                    if track.source.channels == 1 and channels == 2:
                        angle = (step.pan + 1) * math.pi / 4
                        values[0, target] += voice[0] * math.cos(angle)
                        values[1, target] += voice[0] * math.sin(angle)
                    else:
                        values[:, target] += voice
                    count += 1
                    work += stop - start
            # Original renderer rounds each track to float32 before master mixing.
            base = _as_buffer(values, compiled.sample_rate, "preview base track")
            if control.gain != 1 or control.curve is not None:
                processed = base.samples.astype(np.float64) * control.gain
                if control.curve is not None:
                    processed *= control.curve.values(region)[None, :]
                stem = _as_buffer(processed, compiled.sample_rate, "preview controlled track")
            else:
                stem = base
            output += stem.samples
            reports.append(PreviewTrackReport(track.name, active, control.mute, control.solo,
                                              count, work, track.gain, control.gain,
                                              control.curve is not None, signal_stats(stem)))
            if options.retain_stems:
                stems.append(PreviewStem(track.name, stem))
            del base, stem, values
        output *= gain
        if options.master_curve is not None:
            output *= options.master_curve.values(region)[None, :]
        audio = _as_buffer(output, compiled.sample_rate, "sample sequence region preview")
        report = PreviewReport(compiled.sample_rate, channels, region, compiled.frames,
                               len(compiled.events), compiled.skipped_count,
                               sum(r.intersecting_voices for r in reports),
                               sum(r.rendered_voice_frames for r in reports),
                               gain, options.master_curve is not None, tuple(reports),
                               signal_stats(audio), work_bytes)
        return PreviewResult(audio, report, tuple(stems))

    def blocks(self, block_frames: int = 8192):
        _integer(block_frames, "preview block frames", 1, 65536)
        count = (self.region.frames + block_frames - 1) // block_frames
        if count > 8192:
            raise AudioLimitError("preview block count exceeds work budget")
        for start in range(self.region.start, self.region.stop, block_frames):
            yield self.render(FrameRegion(start, min(self.region.stop, start + block_frames)))


def render_preview(plan: SequencePlan, tracks: tuple[SampleTrack, ...],
                   routes: tuple[PlacementRoute, ...], options: PreviewOptions,
                   *, channels: int = 2, gain: float = .5, tail_frames: int = 0) -> PreviewResult:
    """Render a frame range; default controls match the full renderer's crop."""
    return PreparedPreview(plan, tracks, routes, options, channels=channels, gain=gain,
                           tail_frames=tail_frames).render()


def prepare_project_preview(project, sources: Mapping[str, AudioBuffer], options: PreviewOptions) -> PreparedPreview:
    from .sample_sequence_project import SampleProject
    if type(project) is not SampleProject:
        raise SequenceError("expected SampleProject")
    return PreparedPreview(project.sequence, project.bind(sources), project.routes, options,
                           channels=project.channels, gain=project.gain, tail_frames=project.tail_frames)


def preview_project(project, sources: Mapping[str, AudioBuffer], options: PreviewOptions) -> PreviewResult:
    return prepare_project_preview(project, sources, options).render()
