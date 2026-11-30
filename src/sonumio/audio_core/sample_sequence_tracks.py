"""Bounded offline multi-source routing for musical sample sequences.

Each placement is explicitly routed to one immutable PCM source and its
own slice table. All tracks share one clock. Existing sampler playback
and topology contracts remain authoritative; no implicit resampling,
channel remapping, clipping, or normalization is performed.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import numpy as np

from .contracts import AudioBuffer, AudioLayout, AudioSpec, make_buffer
from .errors import AudioContractError, AudioLimitError
from .sample_sequence import (
    CompiledSequence, SequenceError, SequenceEvent, SequencePlan,
    _integer, _label, _number, compile_sequence,
)
from .sample_slicer import (
    MAX_ACTIVE_VOICES, MAX_RENDERED_SOURCE_SAMPLES, MAX_SAMPLER_WORK_BYTES,
    MAX_SLICES, SampleSlice, SamplerSettings, SamplerTrigger, render_sampler,
)

MAX_TRACKS = 16
MAX_TRACK_OUTPUT_SAMPLES = 35_000_000
MAX_MIX_WORK_BYTES = 256 * 1024 * 1024
MAX_SOURCE_BYTES = 128 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class SampleTrack:
    name: str
    source: AudioBuffer
    slices: tuple[SampleSlice, ...]
    gain: float = 1.

    def __post_init__(self) -> None:
        _label(self.name, "track name")
        if not isinstance(self.source, AudioBuffer) or self.source.channels not in (1, 2):
            raise SequenceError("track source must be mono or stereo AudioBuffer")
        if (type(self.slices) is not tuple or not 1 <= len(self.slices) <= MAX_SLICES
                or any(type(s) is not SampleSlice for s in self.slices)):
            raise SequenceError("track requires a bounded tuple of SampleSlice objects")
        if any(s.stop_frame > self.source.frames for s in self.slices):
            raise SequenceError("track slice exceeds source length")
        _number(self.gain, "track gain", 0, 1)


@dataclass(frozen=True, slots=True)
class PlacementRoute:
    placement: str
    track: str

    def __post_init__(self) -> None:
        _label(self.placement, "placement route")
        _label(self.track, "route track")


@dataclass(frozen=True, slots=True)
class TrackReport:
    track: str
    source_channels: int
    source_frames: int
    gain: float
    events: int
    peak_polyphony: int
    peak: float
    rms: float


@dataclass(frozen=True, slots=True)
class MultiTrackReport:
    sample_rate: int
    frames: int
    channels: int
    gain: float
    event_count: int
    skipped_count: int
    peak_polyphony: int
    output_peak: float
    output_rms: float
    overrange_fraction: float
    tracks: tuple[TrackReport, ...]
    protocol: str = "sonumio-sample-sequence-tracks-v1"

    def as_dict(self) -> dict:
        return {**asdict(self), "normalization_applied": False,
                "clipping_applied": False, "source_mutated": False,
                "model_inference": False}


@dataclass(frozen=True, slots=True)
class MultiTrackResult:
    audio: AudioBuffer
    compiled: CompiledSequence
    report: MultiTrackReport


@dataclass(frozen=True, slots=True)
class VoiceInterval:
    track: str
    placement: str
    pattern: str
    repeat_index: int
    step_index: int
    tick: int
    start_frame: int
    stop_frame: int
    slice_index: int
    velocity: float
    playback_rate: float
    reversed: bool


@dataclass(frozen=True, slots=True)
class TrackTimeline:
    track: str
    voice_count: int
    peak_polyphony: int
    scheduled_frames: int
    occupied_frames: int
    first_frame: int | None
    last_stop_frame: int | None


@dataclass(frozen=True, slots=True)
class TimelineReport:
    sample_rate: int
    frames: int
    channels: int
    candidate_count: int
    event_count: int
    skipped_count: int
    peak_polyphony: int
    scheduled_voice_frames: int
    occupied_frames: int
    output_pcm_bytes: int
    routed_source_bytes: int
    estimated_work_bytes: int
    tracks: tuple[TrackTimeline, ...]
    voices: tuple[VoiceInterval, ...]
    protocol: str = "sonumio-sample-timeline-v1"

    def as_dict(self, *, include_voices: bool = False) -> dict:
        if type(include_voices) is not bool:
            raise SequenceError("include_voices must be boolean")
        result = asdict(self)
        if not include_voices:
            del result["voices"]
        result["pcm_rendered"] = False
        result["waveform_peak_measured"] = False
        return result


def _occupied_frames(intervals: list[tuple[int, int]]) -> int:
    """Measure the union of half-open voice intervals, not audible energy."""
    total = 0
    stop = 0
    for start, end in sorted(intervals):
        total += max(0, end - max(start, stop))
        stop = max(stop, end)
    return total


def _peak_polyphony(intervals: list[tuple[int, int]]) -> int:
    boundaries = sorted((position, change) for start, stop in intervals
                        for position, change in ((start, 1), (stop, -1)))
    peak = active = 0
    for _, change in boundaries:
        active += change
        peak = max(peak, active)
        if peak > MAX_ACTIVE_VOICES:
            raise AudioLimitError("multi-track sequence exceeds global active voice limit")
    return peak


def _preflight(plan: SequencePlan, tracks: tuple[SampleTrack, ...],
               routes: tuple[PlacementRoute, ...], channels: int,
               tail_frames: int) -> tuple[CompiledSequence, dict[str, list[SequenceEvent]], TimelineReport]:
    if type(plan) is not SequencePlan:
        raise SequenceError("expected SequencePlan")
    if (type(tracks) is not tuple or not 1 <= len(tracks) <= MAX_TRACKS
            or any(type(t) is not SampleTrack for t in tracks)):
        raise SequenceError("expected bounded tuple of SampleTrack objects")
    if (type(routes) is not tuple or len(routes) != len(plan.placements)
            or any(type(r) is not PlacementRoute for r in routes)):
        raise SequenceError("each placement requires one explicit track route")
    _integer(channels, "output channels", 1, 2)
    track_map = {track.name: track for track in tracks}
    route_map = {route.placement: route.track for route in routes}
    if len(track_map) != len(tracks):
        raise SequenceError("duplicate track name")
    if len(route_map) != len(routes) or set(route_map) != {p.name for p in plan.placements}:
        raise SequenceError("duplicate or unknown placement route")
    if any(name not in track_map for name in route_map.values()):
        raise SequenceError("route references unknown track")
    sample_rate = tracks[0].source.sample_rate
    output_layout = AudioLayout.for_channels(channels)
    for track in tracks:
        if track.source.sample_rate != sample_rate:
            raise SequenceError("track sample rates must match; resample explicitly")
        if track.source.channels > channels:
            raise SequenceError("stereo-to-mono routing requires explicit downmix")
        # Match standard output layout rather than silently treating custom
        # channel labels as conventional left/right speaker positions.
        if track.source.channels == channels and track.source.spec.layout != output_layout:
            raise SequenceError("track channel layout differs from standard output layout")
    source_bytes = sum(track.source.spec.byte_count for track in tracks)
    if source_bytes > MAX_SOURCE_BYTES:
        raise AudioLimitError("multi-track sequence exceeds source byte budget")
    compiled = compile_sequence(plan, sample_rate, tail_frames=tail_frames)
    spec = AudioSpec(sample_rate, output_layout, compiled.frames)
    grouped: dict[str, list[SequenceEvent]] = {track.name: [] for track in tracks}
    intervals = []
    voices = []
    track_intervals: dict[str, list[tuple[int, int]]] = {track.name: [] for track in tracks}
    track_work = {track.name: 0 for track in tracks}
    total_work = 0
    for event in compiled.events:
        track = track_map[route_map[event.placement]]
        step = event.step
        if step.slice_index >= len(track.slices):
            raise AudioContractError("sequence event references missing track slice")
        if step.pan != 0 and (track.source.channels == 2 or channels == 1):
            raise AudioContractError("sequence event pan is incompatible with track topology")
        duration = math.ceil(track.slices[step.slice_index].frames / step.rate)
        stop = event.frame + duration
        if stop > compiled.frames:
            raise AudioContractError("track voice extends past declared output")
        intervals.append((event.frame, stop))
        track_intervals[track.name].append((event.frame, stop))
        voices.append(VoiceInterval(track.name, event.placement, event.pattern,
                                    event.repeat_index, event.step_index, event.tick,
                                    event.frame, stop, step.slice_index, event.velocity,
                                    step.rate, step.reverse))
        total_work += duration
        track_work[track.name] += duration
        if total_work * channels > MAX_RENDERED_SOURCE_SAMPLES:
            raise AudioLimitError("multi-track sequence exceeds total event work")
        grouped[track.name].append(event)
    active_tracks = sum(bool(events) for events in grouped.values())
    if spec.frames * channels * max(1, active_tracks) > MAX_TRACK_OUTPUT_SAMPLES:
        raise AudioLimitError("multi-track sequence exceeds total output sample work")
    # One float64 accumulator plus the largest actual single-track working
    # estimate; allow additional mix/conversion and diagnostic scratch.
    # Match the existing sampler estimate before any track is rendered.
    mixer_bytes = spec.byte_count * 6
    sampler_bytes = max((spec.byte_count * 4 + work * 24
                         for work in track_work.values() if work), default=0)
    if sampler_bytes > MAX_SAMPLER_WORK_BYTES:
        raise AudioLimitError("track exceeds existing sampler work memory budget")
    if mixer_bytes + sampler_bytes > MAX_MIX_WORK_BYTES:
        raise AudioLimitError("multi-track sequence exceeds mix memory budget")
    peak = _peak_polyphony(intervals)
    track_reports = []
    for name in sorted(track_intervals):
        spans = track_intervals[name]
        track_reports.append(TrackTimeline(
            name, len(spans), _peak_polyphony(spans), track_work[name],
            _occupied_frames(spans), min((a for a, _ in spans), default=None),
            max((b for _, b in spans), default=None)))
    timeline = TimelineReport(sample_rate, compiled.frames, channels,
                              compiled.candidate_count, len(compiled.events),
                              compiled.skipped_count, peak, total_work,
                              _occupied_frames(intervals), spec.byte_count, source_bytes,
                              mixer_bytes + sampler_bytes, tuple(track_reports), tuple(voices))
    return compiled, grouped, timeline


def inspect_multitrack(plan: SequencePlan, tracks: tuple[SampleTrack, ...],
                       routes: tuple[PlacementRoute, ...], *, channels: int = 2,
                       tail_frames: int = 0) -> TimelineReport:
    """Validate the renderer's exact event geometry and budgets without PCM synthesis.

    Work estimates are the same conservative checks used by rendering, not
    measured process RSS. Occupancy includes silent or zero-gain voices.
    Actual waveform amplitude and clipping require the renderer.
    """
    return _preflight(plan, tracks, routes, channels, tail_frames)[2]


def render_multitrack(plan: SequencePlan, tracks: tuple[SampleTrack, ...],
                      routes: tuple[PlacementRoute, ...], *, channels: int = 2,
                      gain: float = .5, tail_frames: int = 0) -> MultiTrackResult:
    """Render tracks in stable name order and retain only aggregate PCM.

    The report contains track measurements before master gain. A track's
    gain is applied by the existing sampler. No stem files are written.
    Overrange samples remain explicit in the final AudioBuffer.
    """
    _number(gain, "master gain", 0, 1)
    compiled, grouped, timeline = _preflight(plan, tracks, routes, channels, tail_frames)
    output = np.zeros((channels, compiled.frames), dtype=np.float64)
    reports = []
    for track in sorted(tracks, key=lambda item: item.name):
        events = grouped[track.name]
        if not events:
            reports.append(TrackReport(track.name, track.source.channels, track.source.frames,
                                       track.gain, 0, 0, 0., 0.))
            continue
        triggers = tuple(SamplerTrigger(start_frame=event.frame,
                                        slice_index=event.step.slice_index,
                                        velocity=event.velocity, rate=event.step.rate,
                                        reverse=event.step.reverse, pan=event.step.pan,
                                        fade_frames=event.step.fade_frames)
                         for event in events)
        rendered = render_sampler(track.source, track.slices, triggers,
                                  SamplerSettings(compiled.frames, channels, track.gain))
        output += rendered.audio.samples
        report = rendered.report
        reports.append(TrackReport(track.name, track.source.channels, track.source.frames,
                                   track.gain, len(events), report.peak_polyphony,
                                   report.output_peak, report.output_rms))
        # Do not keep old stems or sampler event reports during subsequent renders.
        del rendered, report
    output *= gain
    peak = float(np.max(np.abs(output)))
    if not math.isfinite(peak) or peak > float(np.finfo(np.float32).max):
        raise AudioLimitError("mixed output exceeds finite float32 range")
    audio = make_buffer(output.astype(np.float32), compiled.sample_rate,
                        source_note="multi-source sample sequence")
    # Measure the actual published float32 representation, not a float64 proxy.
    samples = audio.samples
    peak = float(np.max(np.abs(samples)))
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
    overrange = float(np.count_nonzero(np.abs(samples) > 1.) / samples.size)
    report = MultiTrackReport(compiled.sample_rate, compiled.frames, channels, gain,
                              len(compiled.events), compiled.skipped_count, timeline.peak_polyphony,
                              peak, rms, overrange, tuple(reports))
    return MultiTrackResult(audio, compiled, report)
