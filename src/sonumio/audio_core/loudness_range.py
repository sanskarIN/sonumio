"""Bounded 48 kHz mono/stereo short-term loudness range (EBU Tech 3342).

This independent analysis measures K-weighted, channel-summed 3-second
powers at one-second hops. EBU's two-stage LRA gate differs from BS.1770's
integrated programme loudness gate: the relative LRA gate is -20 LU.

The implementation is intentionally bounded to 120 seconds and exactly
48 kHz. It is a numeric reference, NOT a certified EBU-mode meter, does
not resample, and does not measure intersample true peak or LFE channels.
"""
from __future__ import annotations

from array import array
from dataclasses import asdict, dataclass
import math

from .contracts import AudioBuffer
from .errors import AudioContractError, AudioIntegrityError, AudioLimitError
from .k_weighted_loudness import (
    LOUDNESS_OFFSET, MAX_DURATION_SECONDS, MAX_FRAMES, MAX_PACKET_FRAMES,
    PRE_A, PRE_B, REFERENCE_RATE, RLB_A, RLB_B, lkfs_to_power, power_to_lkfs,
)
from .streaming import FramePacket

SHORT_TERM_FRAMES = 3 * REFERENCE_RATE
SHORT_TERM_HOP_FRAMES = REFERENCE_RATE
ABSOLUTE_GATE_LKFS = -70.0
RELATIVE_GATE_LU = -20.0
MAX_SHORT_TERM_WINDOWS = 1 + (MAX_FRAMES - SHORT_TERM_FRAMES) // SHORT_TERM_HOP_FRAMES


@dataclass(frozen=True, slots=True)
class ShortTermLoudness:
    start_frame: int
    stop_frame: int
    power: float
    lkfs: float | None

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class LoudnessRangeGate:
    range_lu: float | None
    percentile_10_lkfs: float | None
    percentile_95_lkfs: float | None
    relative_threshold_lkfs: float | None
    absolute_threshold_lkfs: float
    total_windows: int
    absolute_pass_windows: int
    relative_pass_windows: int
    percentile_method: str = "EBU-3342-nearest-half-up"

    def as_dict(self) -> dict:
        return asdict(self)


def _nearest_percentile(values: list[float], percentile: int) -> float:
    """EBU 3342's sort + round((n-1)*p/100+1), 0-based and ties upward."""
    if not values or not 0 <= percentile <= 100:
        raise AudioContractError("Invalid percentile input")
    # Numerator is nonnegative: integer half-up avoids Python's bankers' rounding.
    numerator = (len(values) - 1) * percentile
    index = (2 * numerator + 100) // 200
    return sorted(values)[index]


def gate_loudness_range(powers: tuple[float, ...] | list[float]) -> LoudnessRangeGate:
    """Apply EBU Tech 3342's absolute/relative gates and nearest percentiles.

    Input values are K-weighted three-second channel-summed mean powers,
    not unweighted PCM powers or integrated programme loudness blocks.
    """
    if type(powers) not in (tuple, list) or len(powers) > MAX_SHORT_TERM_WINDOWS:
        raise AudioContractError("Expected a bounded 3-second power series")
    if any(type(p) not in (int, float) or not math.isfinite(p) or p < 0 for p in powers):
        raise AudioContractError("Invalid nonnegative short-term power")
    absolute = [p for p in powers if p >= lkfs_to_power(ABSOLUTE_GATE_LKFS)]
    if not absolute:
        return LoudnessRangeGate(None, None, None, None, ABSOLUTE_GATE_LKFS,
                                 len(powers), 0, 0)
    avg_abs = math.fsum(absolute) / len(absolute)
    relative_gate = power_to_lkfs(avg_abs) + RELATIVE_GATE_LU
    relative = [p for p in absolute if p >= lkfs_to_power(relative_gate)]
    if not relative:
        return LoudnessRangeGate(None, None, None, relative_gate, ABSOLUTE_GATE_LKFS,
                                 len(powers), len(absolute), 0)
    levels = [power_to_lkfs(p) for p in relative]
    p10 = _nearest_percentile(levels, 10)
    p95 = _nearest_percentile(levels, 95)
    return LoudnessRangeGate(p95 - p10, p10, p95, relative_gate,
                             ABSOLUTE_GATE_LKFS, len(powers), len(absolute),
                             len(relative))


@dataclass(frozen=True, slots=True)
class LoudnessRangeReport:
    sample_rate: int
    channels: int
    frames: int
    short_term_frames: int
    hop_frames: int
    windows: tuple[ShortTermLoudness, ...]
    gate: LoudnessRangeGate
    insufficient_duration: bool
    omitted_tail_frames: int
    protocol: str = "sonumio-ebu3342-48khz-short-term-lra-reference-v1"

    @property
    def range_lu(self) -> float | None:
        return self.gate.range_lu

    def as_dict(self, *, include_windows: bool = True) -> dict:
        if type(include_windows) is not bool:
            raise AudioContractError("include_windows must be boolean")
        result = {
            "protocol": self.protocol,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "frames": self.frames,
            "short_term_frames": self.short_term_frames,
            "hop_frames": self.hop_frames,
            "window_count": len(self.windows),
            "gate": self.gate.as_dict(),
            "range_lu": self.range_lu,
            "insufficient_duration": self.insufficient_duration,
            "omitted_tail_frames": self.omitted_tail_frames,
            "k_weighting_applied": True,
            "broadcast_meter_certified": False,
            "true_peak_measured": False,
            "loudness_normalized": False,
            "model_inference": False,
        }
        if include_windows:
            result["windows"] = [record.as_dict() for record in self.windows]
        return result


class StreamingLoudnessRangeAccumulator:
    """Packet-invariant K-weighted 3-second windows, 1-second increments.

    Only two transposed biquad filter states per channel, a 144,000-value
    power ring, and at most 118 short-term windows are retained. No source
    audio is stored and no external backend is invoked.
    """

    def __init__(self, sample_rate: int, channels: int, *,
                 expected_frames: int | None = None) -> None:
        if type(sample_rate) is not int or sample_rate != REFERENCE_RATE:
            raise AudioContractError("48 kHz input required for tabulated K filters")
        if type(channels) is not int or channels not in (1, 2):
            raise AudioContractError("LRA reference supports mono or stereo only")
        if expected_frames is not None and (
            type(expected_frames) is not int or not 1 <= expected_frames <= MAX_FRAMES
        ):
            raise AudioLimitError("Invalid expected LRA duration")
        self.sample_rate = sample_rate
        self.channels = channels
        self.expected_frames = expected_frames
        self.frames_seen = 0
        self._finished = False
        self._pre_s1 = [0.0] * channels
        self._pre_s2 = [0.0] * channels
        self._rlb_s1 = [0.0] * channels
        self._rlb_s2 = [0.0] * channels
        self._ring = array('d', [0.0]) * SHORT_TERM_FRAMES
        self._ring_index = 0
        self._ring_sum = 0.0
        self._windows: list[ShortTermLoudness] = []

    @property
    def retained_power_frames(self) -> int:
        return len(self._ring)

    def update(self, packet: FramePacket) -> None:
        if self._finished:
            raise AudioContractError("LRA accumulator is finalized")
        if not isinstance(packet, FramePacket):
            raise AudioContractError("Expected immutable FramePacket")
        if (packet.sample_rate != self.sample_rate or packet.channels != self.channels
                or packet.start_frame != self.frames_seen):
            raise AudioContractError("LRA packets must be clock-aligned and consecutive")
        if packet.frames > MAX_PACKET_FRAMES:
            raise AudioLimitError("LRA packet exceeds bounded frames")
        next_frame = self.frames_seen + packet.frames
        if next_frame > MAX_FRAMES or (
            self.expected_frames is not None and next_frame > self.expected_frames
        ):
            raise AudioLimitError("LRA stream exceeds declared duration")
        future = 0 if next_frame < SHORT_TERM_FRAMES else (
            1 + (next_frame - SHORT_TERM_FRAMES) // SHORT_TERM_HOP_FRAMES
        )
        if future > MAX_SHORT_TERM_WINDOWS:
            raise AudioLimitError("Too many three-second loudness windows")

        pb0, pb1, pb2 = PRE_B
        _, pa1, pa2 = PRE_A
        rb0, rb1, rb2 = RLB_B
        _, ra1, ra2 = RLB_A
        pre1, pre2 = self._pre_s1, self._pre_s2
        rlb1, rlb2 = self._rlb_s1, self._rlb_s2
        samples = packet.samples
        ring = self._ring
        ring_index = self._ring_index
        ring_sum = self._ring_sum
        initial_frame = self.frames_seen
        for index in range(packet.frames):
            energy = 0.0
            for channel in range(self.channels):
                x = float(samples[channel, index])
                shelf = pb0*x + pre1[channel]
                pre1[channel] = pb1*x - pa1*shelf + pre2[channel]
                pre2[channel] = pb2*x - pa2*shelf
                high = rb0*shelf + rlb1[channel]
                rlb1[channel] = rb1*shelf - ra1*high + rlb2[channel]
                rlb2[channel] = rb2*shelf - ra2*high
                energy += high*high
            if not math.isfinite(energy):
                raise AudioContractError("Nonfinite K-weighted LRA energy")
            previous = ring[ring_index]
            ring[ring_index] = energy
            ring_sum += energy - previous
            ring_index += 1
            if ring_index == SHORT_TERM_FRAMES:
                ring_index = 0
            stop = initial_frame + index + 1
            if stop >= SHORT_TERM_FRAMES and (
                stop - SHORT_TERM_FRAMES
            ) % SHORT_TERM_HOP_FRAMES == 0:
                start = stop - SHORT_TERM_FRAMES
                power = max(0.0, ring_sum) / SHORT_TERM_FRAMES
                self._windows.append(ShortTermLoudness(
                    start, stop, power, power_to_lkfs(power)
                ))
        self._ring_index = ring_index
        self._ring_sum = ring_sum
        self.frames_seen = next_frame

    def finish(self) -> LoudnessRangeReport:
        if self._finished:
            raise AudioContractError("LRA accumulator cannot be finalized twice")
        if not self.frames_seen or (
            self.expected_frames is not None and self.frames_seen != self.expected_frames
        ):
            raise AudioIntegrityError("Incomplete LRA frame stream")
        gate = gate_loudness_range([record.power for record in self._windows])
        assert gate.total_windows == len(self._windows)
        last_end = self._windows[-1].stop_frame if self._windows else 0
        self._finished = True
        self._ring = array('d')
        report = LoudnessRangeReport(
            self.sample_rate, self.channels, self.frames_seen,
            SHORT_TERM_FRAMES, SHORT_TERM_HOP_FRAMES,
            tuple(self._windows), gate,
            self.frames_seen < SHORT_TERM_FRAMES, self.frames_seen - last_end,
        )
        self._windows = []
        return report


def measure_loudness_range(audio: AudioBuffer, *, packet_frames: int = 8192
                           ) -> LoudnessRangeReport:
    if not isinstance(audio, AudioBuffer):
        raise AudioContractError("Expected canonical AudioBuffer")
    if type(packet_frames) is not int or not 1 <= packet_frames <= MAX_PACKET_FRAMES:
        raise AudioContractError("Invalid LRA packet size")
    meter = StreamingLoudnessRangeAccumulator(
        audio.sample_rate, audio.channels, expected_frames=audio.frames
    )
    for start in range(0, audio.frames, packet_frames):
        meter.update(FramePacket(
            audio.sample_rate, start, audio.samples[:, start:start+packet_frames]
        ))
    return meter.finish()
