"""Partition-invariant waveform envelope and channel metering for editors.

Fixed absolute frame bins and fixed internal analysis packets make the
numerical results independent of caller packet boundaries. Only a bounded
micro-packet is buffered, and no original PCM or full arrangement is
retained by the meter. These are sample-domain measurements, not LUFS,
true peak, perceived loudness, or audio quality certification.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import numpy as np

from .contracts import AudioBuffer, AudioLayout, check_rate
from .errors import AudioContractError, AudioLimitError
from .sample_sequence import SequenceError, _integer
from .sample_sequence_preview import FrameRegion, PreviewOptions, prepare_project_preview
from .sample_sequence_bundle import VerifiedSampleBundle

MAX_BINS = 2048
MAX_TOTAL_BIN_CHANNELS = 32768
ANALYSIS_PACKET_FRAMES = 4096


@dataclass(frozen=True, slots=True)
class WaveformPlan:
    region: FrameRegion
    bins: int

    def __post_init__(self) -> None:
        if type(self.region) is not FrameRegion:
            raise SequenceError("expected waveform frame region")
        _integer(self.bins, "waveform bins", 1, min(MAX_BINS, self.region.frames))

    @property
    def boundaries(self) -> tuple[int, ...]:
        return tuple(self.region.start + i * self.region.frames // self.bins for i in range(self.bins + 1))


@dataclass(frozen=True, slots=True)
class ChannelEnvelope:
    channel: int
    minimum: float
    maximum: float
    peak: float
    peak_frame: int
    dc_mean: float
    rms: float
    overrange_samples: int
    rail_samples: int
    sign_changes: int
    first_sample: float
    last_sample: float


@dataclass(frozen=True, slots=True)
class StereoEnvelope:
    correlation: float | None
    mid_rms: float
    side_rms: float
    difference_rms: float


@dataclass(frozen=True, slots=True)
class EnvelopeBin:
    start_frame: int
    stop_frame: int
    channels: tuple[ChannelEnvelope, ...]
    stereo: StereoEnvelope | None

    @property
    def frames(self) -> int:
        return self.stop_frame - self.start_frame


@dataclass(frozen=True, slots=True)
class ChannelSummary:
    channel: int
    minimum: float
    maximum: float
    peak: float
    peak_frame: int
    dc_mean: float
    rms: float
    overrange_samples: int
    rail_samples: int
    sign_changes: int


@dataclass(frozen=True, slots=True)
class WaveformReport:
    sample_rate: int
    region: FrameRegion
    bin_count: int
    channels: tuple[ChannelSummary, ...]
    bins: tuple[EnvelopeBin, ...]

    def as_dict(self, *, include_bins: bool = True) -> dict:
        if type(include_bins) is not bool:
            raise SequenceError("include_bins must be boolean")
        result = asdict(self)
        if not include_bins:
            del result["bins"]
        return {**result, "protocol": "sonumio-waveform-envelope-v1", "complete": True,
                "true_peak_measured": False, "loudness_lufs_measured": False,
                "source_mutated": False}


def _crossing(a: float, b: float) -> int:
    return int((a < 0 < b) or (b < 0 < a))


class _BinState:
    """Statistics on deterministic micro-packets inside one exact frame bin."""

    def __init__(self, start: int, stop: int, channels: int) -> None:
        self.start, self.stop, self.channels = start, stop, channels
        self.count = 0
        self.minimum = np.full(channels, np.inf)
        self.maximum = np.full(channels, -np.inf)
        self.peak = np.full(channels, -1.)
        self.peak_frame = np.full(channels, start, dtype=np.int64)
        self.overrange = np.zeros(channels, dtype=np.int64)
        self.rail = np.zeros(channels, dtype=np.int64)
        self.crossings = np.zeros(channels, dtype=np.int64)
        self.first: np.ndarray | None = None
        self.last: np.ndarray | None = None
        self.sums = [[] for _ in range(channels)]
        self.squares = [[] for _ in range(channels)]
        self.mean = np.zeros(channels, dtype=np.float64)
        self.m2 = np.zeros(channels, dtype=np.float64)
        self.covariance = 0.
        self.mid_squares: list[float] = []
        self.side_squares: list[float] = []

    def push(self, data: np.ndarray) -> None:
        n = data.shape[1]
        if n < 1 or self.count + n > self.stop - self.start:
            raise AudioContractError("invalid waveform analysis packet")
        values = data.astype(np.float64)
        absolute = np.abs(values)
        self.minimum = np.minimum(self.minimum, values.min(axis=1))
        self.maximum = np.maximum(self.maximum, values.max(axis=1))
        for channel in range(self.channels):
            index = int(np.argmax(absolute[channel]))
            peak = absolute[channel, index]
            if peak > self.peak[channel]:
                self.peak[channel] = peak
                self.peak_frame[channel] = self.start + self.count + index
            self.sums[channel].append(float(np.sum(values[channel], dtype=np.float64)))
            self.squares[channel].append(float(np.sum(values[channel] ** 2, dtype=np.float64)))
        self.overrange += np.count_nonzero(absolute > 1., axis=1)
        self.rail += np.count_nonzero(absolute == 1., axis=1)
        left, right = values[:, :-1], values[:, 1:]
        self.crossings += np.count_nonzero(((left < 0) & (right > 0)) | ((left > 0) & (right < 0)), axis=1)
        if self.last is not None:
            self.crossings += np.array([_crossing(a, b) for a, b in zip(self.last, values[:, 0])], dtype=np.int64)
        if self.first is None:
            self.first = values[:, 0].copy()
        self.last = values[:, -1].copy()
        # Stable centered moments avoid subtracting two nearly equal large
        # raw sums when checking correlation of DC-heavy channels.
        mean = values.mean(axis=1)
        centered = values - mean[:, None]
        delta = mean - self.mean
        combined = self.count + n
        correction = self.count * n / combined
        self.m2 += np.sum(centered ** 2, axis=1) + delta ** 2 * correction
        if self.channels == 2:
            self.covariance += float(np.sum(centered[0] * centered[1]) + delta[0] * delta[1] * correction)
            self.mid_squares.append(float(np.sum(((values[0] + values[1]) * .5) ** 2)))
            self.side_squares.append(float(np.sum(((values[0] - values[1]) * .5) ** 2)))
        self.mean += delta * (n / combined)
        self.count = combined

    def finish(self) -> EnvelopeBin:
        if self.count != self.stop - self.start or self.first is None or self.last is None:
            raise AudioContractError("incomplete waveform analysis bin")
        reports = tuple(ChannelEnvelope(i, float(self.minimum[i]), float(self.maximum[i]), float(self.peak[i]),
                         int(self.peak_frame[i]), math.fsum(self.sums[i]) / self.count,
                         math.sqrt(math.fsum(self.squares[i]) / self.count), int(self.overrange[i]), int(self.rail[i]),
                         int(self.crossings[i]), float(self.first[i]), float(self.last[i])) for i in range(self.channels))
        stereo = None
        if self.channels == 2:
            correlation = None
            if self.m2[0] > 0 and self.m2[1] > 0:
                value = self.covariance / (math.sqrt(self.m2[0]) * math.sqrt(self.m2[1]))
                correlation = max(-1., min(1., float(value)))
            mid = math.sqrt(math.fsum(self.mid_squares) / self.count)
            side = math.sqrt(math.fsum(self.side_squares) / self.count)
            stereo = StereoEnvelope(correlation, mid, side, 2 * side)
        return EnvelopeBin(self.start, self.stop, reports, stereo)


class WaveformAccumulator:
    """Sequential absolute-frame meter with deterministic internal packetization."""

    def __init__(self, sample_rate: int, channels: int, plan: WaveformPlan) -> None:
        self.sample_rate = check_rate(sample_rate)
        self.channels = _integer(channels, "waveform channels", 1, 2)
        if type(plan) is not WaveformPlan:
            raise SequenceError("expected WaveformPlan")
        if plan.region.frames > sample_rate * 120:
            raise AudioLimitError("waveform region exceeds offline duration budget")
        self.plan = plan
        self.position = plan.region.start
        self._bounds = plan.boundaries
        self._bin_index = 0
        self._state = _BinState(self._bounds[0], self._bounds[1], channels)
        self._packet = np.empty((channels, ANALYSIS_PACKET_FRAMES), dtype=np.float32)
        self._filled = 0
        self._bins: list[EnvelopeBin] = []
        self._result: WaveformReport | None = None

    def push(self, start_frame: int, audio: AudioBuffer) -> None:
        if self._result is not None or self.position == self.plan.region.stop:
            raise AudioContractError("waveform stream already complete")
        if type(start_frame) is not int or start_frame != self.position:
            raise AudioContractError("waveform packets must be contiguous and ordered")
        if (not isinstance(audio, AudioBuffer) or audio.sample_rate != self.sample_rate
                or audio.spec.layout != AudioLayout.for_channels(self.channels)):
            raise AudioContractError("waveform packet geometry mismatch")
        if self.position + audio.frames > self.plan.region.stop:
            raise AudioContractError("waveform packet exceeds declared region")
        consumed = 0
        while consumed < audio.frames:
            bin_stop = self._bounds[self._bin_index + 1]
            remaining_bin = bin_stop - self.position
            count = min(audio.frames - consumed, ANALYSIS_PACKET_FRAMES - self._filled, remaining_bin)
            self._packet[:, self._filled:self._filled + count] = audio.samples[:, consumed:consumed + count]
            self._filled += count
            self.position += count
            consumed += count
            if self._filled == ANALYSIS_PACKET_FRAMES or self.position == bin_stop:
                self._state.push(self._packet[:, :self._filled])
                self._filled = 0
            if self.position == bin_stop:
                self._bins.append(self._state.finish())
                self._bin_index += 1
                if self._bin_index < self.plan.bins:
                    self._state = _BinState(bin_stop, self._bounds[self._bin_index + 1], self.channels)

    def finish(self) -> WaveformReport:
        if self._result is not None:
            return self._result
        if self.position != self.plan.region.stop or len(self._bins) != self.plan.bins or self._filled:
            raise AudioContractError("waveform stream incomplete")
        summaries = []
        for i in range(self.channels):
            bins = [item.channels[i] for item in self._bins]
            peak = max(bins, key=lambda b: b.peak)
            n = self.plan.region.frames
            mean = math.fsum(item.frames * item.channels[i].dc_mean for item in self._bins) / n
            rms = math.sqrt(math.fsum(item.frames * item.channels[i].rms ** 2 for item in self._bins) / n)
            crossings = sum(b.sign_changes for b in bins) + sum(_crossing(a.last_sample,b.first_sample) for a,b in zip(bins,bins[1:]))
            summaries.append(ChannelSummary(i, min(b.minimum for b in bins), max(b.maximum for b in bins), peak.peak,
                                             peak.peak_frame, mean, rms, sum(b.overrange_samples for b in bins),
                                             sum(b.rail_samples for b in bins), crossings))
        self._result = WaveformReport(self.sample_rate, self.plan.region, self.plan.bins, tuple(summaries), tuple(self._bins))
        return self._result


def inspect_waveform(audio: AudioBuffer, bins: int, *, start_frame: int = 0) -> WaveformReport:
    if not isinstance(audio, AudioBuffer):
        raise SequenceError("expected audio buffer")
    _integer(start_frame, "waveform frame origin", 0, 120 * 192000 - 1)
    region = FrameRegion(start_frame, start_frame + audio.frames)
    meter = WaveformAccumulator(audio.sample_rate, audio.channels, WaveformPlan(region, bins))
    meter.push(start_frame, audio)
    return meter.finish()


@dataclass(frozen=True, slots=True)
class ProjectWaveforms:
    bundle_sha256: str
    master: WaveformReport
    stems: tuple[tuple[str, WaveformReport], ...]

    def as_dict(self, *, include_bins: bool = True) -> dict:
        return {"protocol": "sonumio-project-waveforms-v1", "bundle_sha256": self.bundle_sha256,
                "master": self.master.as_dict(include_bins=include_bins),
                "stems": {name: report.as_dict(include_bins=include_bins) for name, report in self.stems},
                "stem_stage": "post-track/pre-master", "model_inference": False}


def inspect_project_waveforms(bundle: VerifiedSampleBundle, options: PreviewOptions, bins: int,
                              *, block_frames: int = 8192) -> ProjectWaveforms:
    if type(bundle) is not VerifiedSampleBundle or type(options) is not PreviewOptions:
        raise SequenceError("expected verified project bundle and preview options")
    plan = WaveformPlan(options.region, bins)
    project = bundle.project
    stream_count = 1 + (len(project.tracks) if options.retain_stems else 0)
    if bins * stream_count * project.channels > MAX_TOTAL_BIN_CHANNELS:
        raise AudioLimitError("project waveform bin-channel budget exceeded")
    prepared = prepare_project_preview(project, bundle.sources, options)
    master = WaveformAccumulator(prepared.sample_rate, prepared.channels, plan)
    stems = {name: WaveformAccumulator(prepared.sample_rate, prepared.channels, plan)
             for name in prepared.track_names} if prepared.retains_stems else {}
    for block in prepared.blocks(block_frames):
        position = block.report.region.start
        master.push(position, block.audio)
        for stem in block.stems:
            stems[stem.name].push(position, stem.audio)
    return ProjectWaveforms(bundle.archive_sha256, master.finish(), tuple((name, meter.finish()) for name, meter in stems.items()))
