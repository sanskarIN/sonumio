"""Bounded packet-invariant mono/stereo 48 kHz K-weighted programme loudness.

Uses the 48 kHz biquad coefficients of ITU-R BS.1770-5, its 400 ms blocks,
75% overlap, -70 LKFS absolute gate, and -10 LU relative gate. It refuses
other rates rather than silently using incorrect coefficients. This is
a numerical reference, NOT a certified EBU meter or a true-peak meter.
Shorter-than-400 ms clips cannot yield integrated loudness.
"""
from __future__ import annotations

from array import array
from dataclasses import asdict, dataclass
import math

from .contracts import AudioBuffer
from .errors import AudioContractError, AudioIntegrityError, AudioLimitError
from .streaming import FramePacket

REFERENCE_RATE = 48_000
GATE_WINDOW_FRAMES = 19_200
GATE_HOP_FRAMES = 4_800
MAX_DURATION_SECONDS = 120
MAX_FRAMES = REFERENCE_RATE * MAX_DURATION_SECONDS
MAX_WINDOWS = 1_197
MAX_PACKET_FRAMES = 65_536
LOUDNESS_OFFSET = -0.691
ABSOLUTE_GATE_LKFS = -70.0
RELATIVE_GATE_LU = -10.0

# BS.1770-5 Tables 1 and 2. Supported sample rate: 48 kHz only.
PRE_B = (1.53512485958697, -2.69169618940638, 1.19839281085285)
PRE_A = (1.0, -1.69065929318241, 0.73248077421585)
RLB_B = (1.0, -2.0, 1.0)
RLB_A = (1.0, -1.99004745483398, 0.99007225036621)


def power_to_lkfs(power: float) -> float | None:
    """Convert summed K-filtered channel power to LKFS."""
    if not math.isfinite(power) or power < 0:
        raise AudioContractError("Loudness power must be finite and nonnegative")
    return LOUDNESS_OFFSET + 10.0 * math.log10(power) if power > 0 else None


def lkfs_to_power(lkfs: float) -> float:
    if type(lkfs) not in (int, float) or not math.isfinite(lkfs):
        raise AudioContractError("LKFS threshold must be finite")
    return 10.0 ** ((float(lkfs) - LOUDNESS_OFFSET) / 10.0)


@dataclass(frozen=True, slots=True)
class LoudnessGateResult:
    integrated_lkfs: float | None
    absolute_gate_lkfs: float
    relative_gate_lkfs: float | None
    full_blocks: int
    absolute_pass_blocks: int
    relative_pass_blocks: int
    highest_block_lkfs: float | None

    @property
    def has_measurement(self) -> bool:
        return self.integrated_lkfs is not None

    def as_dict(self) -> dict:
        return asdict(self)


def gate_weighted_blocks(powers: tuple[float, ...] | list[float]) -> LoudnessGateResult:
    """Apply two-stage gating in linear power with strict threshold comparisons."""
    if type(powers) not in (tuple, list) or len(powers) > MAX_WINDOWS:
        raise AudioContractError("Expected a bounded sequence of loudness blocks")
    if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0
           for v in powers):
        raise AudioContractError("Invalid nonnegative finite block power")
    high = power_to_lkfs(max(powers)) if powers else None
    abs_floor = lkfs_to_power(ABSOLUTE_GATE_LKFS)
    abs_kept = [v for v in powers if v > abs_floor]
    if not abs_kept:
        return LoudnessGateResult(None, ABSOLUTE_GATE_LKFS, None,
                                  len(powers), 0, 0, high)
    mean_absolute = math.fsum(abs_kept) / len(abs_kept)
    relative_lkfs = power_to_lkfs(mean_absolute) + RELATIVE_GATE_LU
    relative_floor = lkfs_to_power(relative_lkfs)
    kept = [v for v in abs_kept if v > relative_floor]
    if not kept:
        return LoudnessGateResult(None, ABSOLUTE_GATE_LKFS, relative_lkfs,
                                  len(powers), len(abs_kept), 0, high)
    integrated = power_to_lkfs(math.fsum(kept) / len(kept))
    return LoudnessGateResult(integrated, ABSOLUTE_GATE_LKFS, relative_lkfs,
                              len(powers), len(abs_kept), len(kept), high)


@dataclass(frozen=True, slots=True)
class WeightedLoudnessReport:
    sample_rate: int
    channels: int
    frames: int
    integrated_lkfs: float | None
    unweighted_rms_dbfs: float | None
    ungated_weighted_lkfs: float | None
    maximum_momentary_lkfs: float | None
    absolute_gate_lkfs: float
    relative_gate_lkfs: float | None
    complete_blocks: int
    absolute_pass_blocks: int
    relative_pass_blocks: int
    omitted_tail_frames: int
    insufficient_duration: bool
    protocol: str = "sonumio-bs1770-48khz-stereo-reference-v1"

    def as_dict(self) -> dict:
        return {
            **asdict(self),
            "k_weighting_applied": True,
            "measurement_kind": "48khz-mono-stereo-integrated-lkfs-reference",
            "true_peak_measured": False,
            "loudness_range_measured": False,
            "surround_or_lfe_supported": False,
            "broadcast_meter_certified": False,
            "model_inference": False,
        }


class WeightedLoudnessAccumulator:
    """Frame-wise deterministic K filters and fixed-size rolling analysis window.

    Filter recurrences and 400-ms rolling powers process each frame once
    regardless of incoming packet size. Only four filter state values per
    channel, a 19,200-value power ring and bounded block summaries are retained.
    """

    def __init__(self, sample_rate: int, channels: int, *,
                 expected_frames: int | None = None) -> None:
        if type(sample_rate) is not int or sample_rate != REFERENCE_RATE:
            raise AudioContractError("48 kHz PCM is required for the tabulated K filter")
        if type(channels) is not int or channels not in (1, 2):
            raise AudioContractError("Loudness reference supports mono or stereo only")
        if expected_frames is not None and (
            type(expected_frames) is not int or not 1 <= expected_frames <= MAX_FRAMES
        ):
            raise AudioLimitError("Expected loudness frames exceed bounded duration")
        self.sample_rate = sample_rate
        self.channels = channels
        self.expected_frames = expected_frames
        self.frames_seen = 0
        self._finished = False
        self._pre_s1 = [0.0] * channels
        self._pre_s2 = [0.0] * channels
        self._rlb_s1 = [0.0] * channels
        self._rlb_s2 = [0.0] * channels
        self._ring = array('d', [0.0]) * GATE_WINDOW_FRAMES
        self._ring_index = 0
        self._ring_sum = 0.0
        self._sample_squared_sum = 0.0
        self._weighted_sum = 0.0
        self._blocks: list[float] = []

    @property
    def retained_power_frames(self) -> int:
        return GATE_WINDOW_FRAMES

    def update(self, packet: FramePacket) -> None:
        if self._finished:
            raise AudioContractError("Loudness accumulator already finalized")
        if not isinstance(packet, FramePacket):
            raise AudioContractError("Expected an immutable FramePacket")
        if (packet.sample_rate != self.sample_rate
                or packet.channels != self.channels
                or packet.start_frame != self.frames_seen):
            raise AudioContractError("Loudness packets must be consecutive and clock-aligned")
        if packet.frames > MAX_PACKET_FRAMES:
            raise AudioLimitError("Loudness packet exceeds bounded size")
        next_frame = self.frames_seen + packet.frames
        if next_frame > MAX_FRAMES or (
            self.expected_frames is not None and next_frame > self.expected_frames
        ):
            raise AudioLimitError("Loudness stream exceeds declared duration")
        possible = max(0, 1 + (next_frame - GATE_WINDOW_FRAMES) // GATE_HOP_FRAMES)
        if possible > MAX_WINDOWS:
            raise AudioLimitError("Loudness gate block count exceeds cap")

        pb0, pb1, pb2 = PRE_B
        _, pa1, pa2 = PRE_A
        rb0, rb1, rb2 = RLB_B
        _, ra1, ra2 = RLB_A
        pre1, pre2 = self._pre_s1, self._pre_s2
        rlb1, rlb2 = self._rlb_s1, self._rlb_s2
        samples = packet.samples
        old = self._ring
        ring_index = self._ring_index
        ring_sum = self._ring_sum
        raw_sum, weighted_sum = self._sample_squared_sum, self._weighted_sum
        offset = self.frames_seen
        for frame in range(packet.frames):
            energy = 0.0
            for channel in range(self.channels):
                x = float(samples[channel, frame])
                raw_sum += x*x
                shelf = pb0*x + pre1[channel]
                pre1[channel] = pb1*x - pa1*shelf + pre2[channel]
                pre2[channel] = pb2*x - pa2*shelf
                high = rb0*shelf + rlb1[channel]
                rlb1[channel] = rb1*shelf - ra1*high + rlb2[channel]
                rlb2[channel] = rb2*shelf - ra2*high
                energy += high*high
            if not math.isfinite(energy):
                raise AudioContractError("Nonfinite K-weighted filter output")
            weighted_sum += energy
            previous = old[ring_index]
            old[ring_index] = energy
            ring_sum += energy - previous
            ring_index += 1
            if ring_index == GATE_WINDOW_FRAMES:
                ring_index = 0
            absolute_position = offset + frame + 1
            if (absolute_position >= GATE_WINDOW_FRAMES and
                (absolute_position - GATE_WINDOW_FRAMES) % GATE_HOP_FRAMES == 0):
                self._blocks.append(max(0.0, ring_sum) / GATE_WINDOW_FRAMES)
        self._ring_index = ring_index
        self._ring_sum = ring_sum
        self._sample_squared_sum = raw_sum
        self._weighted_sum = weighted_sum
        self.frames_seen = next_frame

    def finish(self) -> WeightedLoudnessReport:
        if self._finished:
            raise AudioContractError("Loudness accumulator cannot be finalized twice")
        if not self.frames_seen or (
            self.expected_frames is not None and self.expected_frames != self.frames_seen
        ):
            raise AudioIntegrityError("Incomplete loudness frame stream")
        gate = gate_weighted_blocks(self._blocks)
        n = self.frames_seen
        raw = self._sample_squared_sum / (n*self.channels)
        raw_dbfs = 10.0*math.log10(raw) if raw > 0 else None
        ungated = power_to_lkfs(self._weighted_sum/n)
        last_block_stop = (GATE_WINDOW_FRAMES +
                           (gate.full_blocks - 1)*GATE_HOP_FRAMES) if gate.full_blocks else 0
        self._finished = True
        self._blocks = []
        self._ring = array('d')
        return WeightedLoudnessReport(
            sample_rate=self.sample_rate, channels=self.channels, frames=n,
            integrated_lkfs=gate.integrated_lkfs,
            unweighted_rms_dbfs=raw_dbfs,
            ungated_weighted_lkfs=ungated,
            maximum_momentary_lkfs=gate.highest_block_lkfs,
            absolute_gate_lkfs=gate.absolute_gate_lkfs,
            relative_gate_lkfs=gate.relative_gate_lkfs,
            complete_blocks=gate.full_blocks,
            absolute_pass_blocks=gate.absolute_pass_blocks,
            relative_pass_blocks=gate.relative_pass_blocks,
            omitted_tail_frames=n-last_block_stop if gate.full_blocks else n,
            insufficient_duration=n < GATE_WINDOW_FRAMES,
        )


def measure_weighted_loudness(audio: AudioBuffer, *,
                              packet_frames: int = 8192) -> WeightedLoudnessReport:
    if not isinstance(audio, AudioBuffer):
        raise AudioContractError("Expected canonical AudioBuffer")
    if type(packet_frames) is not int or not 1 <= packet_frames <= MAX_PACKET_FRAMES:
        raise AudioContractError("Invalid loudness packet length")
    meter = WeightedLoudnessAccumulator(audio.sample_rate, audio.channels,
                                        expected_frames=audio.frames)
    for start in range(0, audio.frames, packet_frames):
        meter.update(FramePacket(audio.sample_rate, start,
                                 audio.samples[:, start:start+packet_frames]))
    return meter.finish()
