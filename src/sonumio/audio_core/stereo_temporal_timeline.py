"""Bounded, packet-invariant whole-programme stereo fold-down timeline.

Only the canonical, completed WavPacketReader is allowed to attach the
full-file SHA-256 digest. This measures neither physical phase nor
perceptual quality, and does not perform neural inference.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
from pathlib import Path

import numpy as np

from .errors import AudioContractError, AudioIntegrityError, AudioLimitError
from .streaming import FramePacket
from .stereo_band_spectrum import REFERENCE_RATE, MAX_PACKET_FRAMES
from .wave_reader import WavPacketReader

FORMAT = "sonumio-verified-stereo-temporal-timeline-v1"
MAX_WINDOWS = 4096
MIN_WINDOW_FRAMES = 64
MAX_WINDOW_FRAMES = 8192
MAX_TIMELINE_FRAMES = MAX_WINDOWS * MAX_WINDOW_FRAMES


@dataclass(frozen=True, slots=True)
class StereoTimelinePlan:
    window_frames: int = 2048
    minimum_mono_retention: float | None = None
    minimum_reference_rms: float = 0.001

    def __post_init__(self):
        if (type(self.window_frames) is not int or
                not MIN_WINDOW_FRAMES <= self.window_frames <= MAX_WINDOW_FRAMES):
            raise AudioContractError("Timeline window must be 64..8192 PCM frames")
        limit = self.minimum_mono_retention
        if (limit is not None and
                (type(limit) not in (int, float) or not math.isfinite(limit)
                 or not 0 <= limit <= 1)):
            raise AudioContractError("Timeline minimum mono retention must be 0..1")
        floor = self.minimum_reference_rms
        if (type(floor) not in (int, float) or not math.isfinite(floor)
                or not 0 <= floor <= 10):
            raise AudioContractError("Timeline reference RMS must be 0..10")


@dataclass(frozen=True, slots=True)
class StereoTimelineWindow:
    start_frame: int
    stop_frame: int
    reference_rms: float
    left_rms: float
    right_rms: float
    mid_rms: float
    side_rms: float
    mono_retention: float | None
    usable: bool

    def as_dict(self):
        return asdict(self)


@dataclass(frozen=True, slots=True)
class StereoTimelineFinding:
    start_frame: int
    stop_frame: int
    code: str
    measured: float
    limit: float

    def as_dict(self):
        return asdict(self)


@dataclass(frozen=True, slots=True)
class StereoTimelineReport:
    frames: int
    plan: StereoTimelinePlan
    windows: tuple[StereoTimelineWindow, ...]
    findings: tuple[StereoTimelineFinding, ...]
    source_sha256: str | None = None

    @property
    def passed(self):
        return not self.findings

    def as_dict(self):
        usable = [w for w in self.windows if w.usable and w.mono_retention is not None]
        worst = min(usable, key=lambda w: (w.mono_retention, w.start_frame), default=None)
        return {
            "protocol": FORMAT, "sample_rate": REFERENCE_RATE, "channels": 2,
            "frames": self.frames, "window_frames": self.plan.window_frames,
            "minimum_mono_retention": self.plan.minimum_mono_retention,
            "minimum_reference_rms": self.plan.minimum_reference_rms,
            "window_count": len(self.windows),
            "windows": [w.as_dict() for w in self.windows],
            "findings": [f.as_dict() for f in self.findings],
            "worst_usable_window_start_frame": None if worst is None else worst.start_frame,
            "worst_usable_mono_retention": None if worst is None else worst.mono_retention,
            "passed": self.passed,
            "source_sha256": self.source_sha256,
            "source_verified": self.source_sha256 is not None,
            "physical_phase_measured": False,
            "listening_quality_assessed": False,
            "certified_true_peak_measured": False,
            "model_inference": False,
        }


class StereoTimelineAccumulator:
    """Reduce absolute PCM-aligned windows once, independent of packet sizes.

    O(window_frames + <=4096 report records) memory. All per-window
    numerical reductions use float64 and the same samples in the same
    order, independently of incoming FramePacket boundaries.
    """

    def __init__(self, sample_rate: int, channels: int, *,
                 plan: StereoTimelinePlan = StereoTimelinePlan(),
                 expected_frames: int | None = None):
        if (type(sample_rate) is not int or sample_rate != REFERENCE_RATE
                or type(channels) is not int or channels != 2):
            raise AudioContractError("Stereo timeline requires 48 kHz stereo")
        if type(plan) is not StereoTimelinePlan:
            raise AudioContractError("Expected exact StereoTimelinePlan")
        if expected_frames is not None and (
                type(expected_frames) is not int
                or not 1 <= expected_frames <= MAX_TIMELINE_FRAMES):
            raise AudioContractError("Invalid timeline expected PCM frame count")
        if (expected_frames is not None and
                (expected_frames + plan.window_frames - 1) // plan.window_frames > MAX_WINDOWS):
            raise AudioLimitError("Stereo timeline window capacity exceeded")
        self.plan = plan
        self.expected_frames = expected_frames
        self.frames_seen = 0
        self._buffer = np.empty((2, plan.window_frames), dtype=np.float32)
        self._filled = 0
        self._start = 0
        self._windows: list[StereoTimelineWindow] = []
        self._findings: list[StereoTimelineFinding] = []
        self._finished = False

    @property
    def retained_frames(self):
        return self._filled

    def _seal(self):
        if not self._filled:
            return
        if len(self._windows) >= MAX_WINDOWS:
            raise AudioLimitError("Too many temporal stereo windows")
        left, right = self._buffer[:, :self._filled].astype(np.float64)
        left_power = float(np.mean(left * left))
        right_power = float(np.mean(right * right))
        reference_power = (left_power + right_power) * .5
        mid = (left + right) * .5
        side = (left - right) * .5
        mid_power = float(np.mean(mid * mid))
        side_power = float(np.mean(side * side))
        reference_rms = math.sqrt(reference_power)
        retention = (min(1., math.sqrt(mid_power / reference_power))
                     if reference_power > 0 else None)
        usable = (reference_power > 0 and
                  reference_rms >= self.plan.minimum_reference_rms)
        stop = self._start + self._filled
        self._windows.append(StereoTimelineWindow(
            self._start, stop, reference_rms, math.sqrt(left_power),
            math.sqrt(right_power), math.sqrt(mid_power),
            math.sqrt(side_power), retention, usable,
        ))
        limit = self.plan.minimum_mono_retention
        if usable and limit is not None and retention is not None and retention < limit:
            self._findings.append(StereoTimelineFinding(
                self._start, stop, "temporal-mono-retention-low",
                retention, float(limit),
            ))
        self._start = stop
        self._filled = 0

    def update(self, packet: FramePacket):
        if self._finished:
            raise AudioContractError("Stereo timeline is finalized")
        if (not isinstance(packet, FramePacket)
                or packet.sample_rate != REFERENCE_RATE or packet.channels != 2
                or packet.start_frame != self.frames_seen):
            raise AudioContractError("Stereo timeline requires contiguous matching packets")
        if not 1 <= packet.frames <= MAX_PACKET_FRAMES:
            raise AudioLimitError("Stereo timeline packet length exceeded")
        total = self.frames_seen + packet.frames
        if (total > MAX_TIMELINE_FRAMES
                or self.expected_frames is not None and total > self.expected_frames):
            raise AudioLimitError("Stereo timeline exceeds frame budget")
        if (total + self.plan.window_frames - 1) // self.plan.window_frames > MAX_WINDOWS:
            raise AudioLimitError("Stereo timeline would exceed report capacity")
        pos = 0
        while pos < packet.frames:
            count = min(self.plan.window_frames - self._filled, packet.frames - pos)
            self._buffer[:, self._filled:self._filled + count] = packet.samples[:, pos:pos + count]
            pos += count
            self._filled += count
            if self._filled == self.plan.window_frames:
                self._seal()
        self.frames_seen = total

    def finish(self):
        if self._finished or self.frames_seen == 0:
            raise AudioIntegrityError("Cannot finalize empty or finalized stereo timeline")
        if self.expected_frames is not None and self.frames_seen != self.expected_frames:
            raise AudioIntegrityError("Incomplete stereo timeline source")
        self._seal()
        if (not self._windows or self._windows[0].start_frame != 0
                or self._windows[-1].stop_frame != self.frames_seen):
            raise AudioIntegrityError("Stereo timeline interval coverage mismatch")
        self._finished = True
        self._buffer = np.empty((2, 0), dtype=np.float32)
        return StereoTimelineReport(
            self.frames_seen, self.plan, tuple(self._windows), tuple(self._findings),
        )


def inspect_verified_stereo_timeline(
        path: str | Path, *, expected_sha256: str | None = None,
        plan: StereoTimelinePlan = StereoTimelinePlan(),
        packet_frames: int = 8192,
        adaptive_window: bool = False) -> StereoTimelineReport:
    """Verify the *entire* canonical WAV before returning numerical evidence.

    With adaptive_window, widen the plan only as much as needed to report
    the source in at most MAX_WINDOWS fixed, nonoverlapping windows.
    """
    if type(plan) is not StereoTimelinePlan:
        raise AudioContractError("Expected exact StereoTimelinePlan")
    if type(packet_frames) is not int or not 1 <= packet_frames <= MAX_PACKET_FRAMES:
        raise AudioContractError("Invalid timeline packet size")
    if type(adaptive_window) is not bool:
        raise AudioContractError("adaptive_window must be a boolean")
    with WavPacketReader(
        path, expected_sha256=expected_sha256, packet_frames=packet_frames,
    ) as reader:
        if adaptive_window:
            required = (reader.info.frames + MAX_WINDOWS - 1) // MAX_WINDOWS
            if required > MAX_WINDOW_FRAMES:
                raise AudioLimitError("Stereo timeline window capacity exceeded")
            if required > plan.window_frames:
                plan = replace(plan, window_frames=required)
        meter = StereoTimelineAccumulator(
            reader.info.sample_rate, reader.info.channels,
            plan=plan, expected_frames=reader.info.frames,
        )
        for packet in reader:
            meter.update(packet)
        if reader.state != "verified" or reader.verified_sha256 is None:
            raise AudioIntegrityError("Stereo timeline source not authenticated")
        return replace(meter.finish(), source_sha256=reader.verified_sha256)
