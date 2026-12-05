"""Bounded, packet-invariant end-of-file stereo cancellation diagnostics.

The most recent PCM frames are analyzed *locally*, rather than averaging a
short failure into the whole programme. PCM is not trusted or source-verified
until the canonical WAV reader finishes its full SHA-256 verification.

This is a diagnostic, not true-peak metering, physical phase measurement,
a perceptual score, or a claim about music provenance.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .errors import AudioContractError, AudioIntegrityError, AudioLimitError
from .streaming import FramePacket
from .wave_reader import WavPacketReader
from .stereo_band_spectrum import (
    REFERENCE_RATE, MAX_FRAME_COUNT, MAX_PACKET_FRAMES, MAX_WINDOWS, MAX_WORK,
    StereoBandAccumulator, StereoBandLimits, StereoBandPlan, StereoBandReport,
)

MAX_TAIL_FRAMES = 192_000  # Four seconds at the strictly supported 48 kHz.
TAIL_REPORT_FORMAT = "sonumio-verified-stereo-tail-v1"


@dataclass(frozen=True, slots=True)
class StereoTailPlan:
    tail_frames: int = 48_000
    spectrum: StereoBandPlan = StereoBandPlan(include_partial_tail=True)

    def __post_init__(self) -> None:
        if type(self.tail_frames) is not int or not 1 <= self.tail_frames <= MAX_TAIL_FRAMES:
            raise AudioContractError("tail_frames must be an integer in [1, 192000]")
        if type(self.spectrum) is not StereoBandPlan:
            raise AudioContractError("Expected an exact StereoBandPlan")


@dataclass(frozen=True, slots=True)
class StereoTailReport:
    source_frames: int
    tail_start_frame: int
    plan: StereoTailPlan
    spectrum: StereoBandReport
    source_sha256: str | None = None

    @property
    def passed(self) -> bool:
        return self.spectrum.passed

    def as_dict(self) -> dict:
        return {
            "protocol": TAIL_REPORT_FORMAT,
            "sample_rate": REFERENCE_RATE,
            "channels": 2,
            "source_frames": self.source_frames,
            "tail_start_frame": self.tail_start_frame,
            "tail_stop_frame": self.source_frames,
            "tail_frames": self.source_frames - self.tail_start_frame,
            "requested_tail_frames": self.plan.tail_frames,
            "spectrum": self.spectrum.as_dict(),
            "passed": self.passed,
            "source_sha256": self.source_sha256,
            "source_verified": self.source_sha256 is not None,
            "physical_phase_measured": False,
            "listening_quality_assessed": False,
            "certified_true_peak_measured": False,
        }


class StereoTailAccumulator:
    """Keep only the newest bounded PCM frames in a channel-first ring.

    Packet boundaries have no effect on the selected excerpt. Analysis occurs
    once at finish, using the existing, independently budgeted Welch analyzer.
    This avoids a separate, inconsistent spectral or gate implementation.
    """

    def __init__(
        self, sample_rate: int, channels: int, *,
        plan: StereoTailPlan = StereoTailPlan(),
        limits: StereoBandLimits = StereoBandLimits(),
        expected_frames: int | None = None,
    ) -> None:
        if type(sample_rate) is not int or sample_rate != REFERENCE_RATE:
            raise AudioContractError("Stereo tail analysis requires 48 kHz PCM")
        if type(channels) is not int or channels != 2:
            raise AudioContractError("Stereo tail analysis requires two channels")
        if type(plan) is not StereoTailPlan or type(limits) is not StereoBandLimits:
            raise AudioContractError("Expected exact tail plan and spectrum limits")
        if expected_frames is not None and (
            type(expected_frames) is not int or
            not 1 <= expected_frames <= MAX_FRAME_COUNT
        ):
            raise AudioContractError("Invalid declared source frame count")
        # Bound worst-case FFT work before allocating or reading the input.
        analysis_frames = min(expected_frames or plan.tail_frames, plan.tail_frames)
        windows = plan.spectrum.window_count(analysis_frames)
        if windows > MAX_WINDOWS or windows * plan.spectrum.fft_frames * 2 > MAX_WORK:
            raise AudioLimitError("Tail spectrum exceeds bounded FFT work budget")
        self.plan = plan
        self.limits = limits
        self.expected_frames = expected_frames
        self.frames_seen = 0
        self._retained = 0
        self._cursor = 0
        self._finished = False
        self._ring = np.empty((2, plan.tail_frames), dtype=np.float32)

    @property
    def retained_frames(self) -> int:
        return self._retained

    def update(self, packet: FramePacket) -> None:
        if self._finished:
            raise AudioContractError("Cannot update finalized stereo tail")
        if (not isinstance(packet, FramePacket) or
            packet.sample_rate != REFERENCE_RATE or packet.channels != 2 or
            packet.start_frame != self.frames_seen):
            raise AudioContractError("Stereo tail packets must be contiguous 48 kHz stereo")
        if not 1 <= packet.frames <= MAX_PACKET_FRAMES:
            raise AudioLimitError("Stereo tail packet exceeds bounded length")
        next_frame = self.frames_seen + packet.frames
        if next_frame > MAX_FRAME_COUNT or (
            self.expected_frames is not None and next_frame > self.expected_frames
        ):
            raise AudioLimitError("Stereo tail source exceeds declared frame limit")
        cap = self.plan.tail_frames
        count = packet.frames
        if count >= cap:
            # A single packet can replace the entire previous tail.
            self._ring[:, :] = packet.samples[:, -cap:]
            self._cursor = 0
            self._retained = cap
        else:
            first = min(count, cap - self._cursor)
            self._ring[:, self._cursor:self._cursor + first] = packet.samples[:, :first]
            if first < count:
                self._ring[:, :count - first] = packet.samples[:, first:]
            self._cursor = (self._cursor + count) % cap
            self._retained = min(cap, self._retained + count)
        self.frames_seen = next_frame

    def finish(self) -> StereoTailReport:
        if self._finished or self.frames_seen <= 0:
            raise AudioIntegrityError("Cannot finalize empty or finalized stereo tail")
        if self.expected_frames is not None and self.frames_seen != self.expected_frames:
            raise AudioIntegrityError("Incomplete stereo tail source")
        if self._retained < self.plan.tail_frames:
            excerpt = self._ring[:, :self._retained].copy()
        elif self._cursor == 0:
            excerpt = self._ring.copy()
        else:
            excerpt = np.concatenate(
                (self._ring[:, self._cursor:], self._ring[:, :self._cursor]), axis=1
            )
        meter = StereoBandAccumulator(
            REFERENCE_RATE, 2, plan=self.plan.spectrum,
            limits=self.limits, expected_frames=self._retained,
        )
        for start in range(0, self._retained, MAX_PACKET_FRAMES):
            meter.update(FramePacket(
                REFERENCE_RATE, start,
                excerpt[:, start:start + MAX_PACKET_FRAMES],
            ))
        spectrum = meter.finish()
        self._finished = True
        self._ring = np.empty((2, 0), dtype=np.float32)
        return StereoTailReport(
            self.frames_seen, self.frames_seen - self._retained,
            self.plan, spectrum,
        )


def inspect_verified_stereo_tail(
    path: str | Path, *,
    expected_sha256: str | None = None,
    plan: StereoTailPlan = StereoTailPlan(),
    limits: StereoBandLimits = StereoBandLimits(),
    packet_frames: int = 8192,
) -> StereoTailReport:
    """Read a canonical WAV exactly once; emit a report only after full verification."""
    if type(packet_frames) is not int or not 1 <= packet_frames <= MAX_PACKET_FRAMES:
        raise AudioContractError("Invalid stereo tail inspection packet size")
    with WavPacketReader(
        path, packet_frames=packet_frames, expected_sha256=expected_sha256
    ) as reader:
        meter = StereoTailAccumulator(
            reader.info.sample_rate, reader.info.channels,
            plan=plan, limits=limits, expected_frames=reader.info.frames,
        )
        for packet in reader:
            meter.update(packet)
        if reader.state != "verified" or reader.verified_sha256 is None:
            raise AudioIntegrityError("Stereo tail source WAV was not authenticated")
        report = meter.finish()
        # Never assert verification from a numerical-only accumulator.
        return replace(
            report,
            spectrum=replace(report.spectrum, source_sha256=reader.verified_sha256),
            source_sha256=reader.verified_sha256,
        )
