"""One-pass authenticated whole-programme and end-local stereo diagnostics.

Both numerical reports share a single canonical WAV reader and therefore
refer to exactly the same authenticated source snapshot. No derived JSON is
released before complete source verification. This is not a perceptual
listening score, physical phase analysis, or certified true-peak measurement.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from .errors import AudioContractError, AudioIntegrityError
from .stereo_band_spectrum import (
    MAX_PACKET_FRAMES, StereoBandAccumulator, StereoBandLimits,
    StereoBandPlan, StereoBandReport,
)
from .stereo_tail_diagnostics import (
    StereoTailAccumulator, StereoTailPlan, StereoTailReport,
)
from .stereo_temporal_timeline import (
    StereoTimelineAccumulator, StereoTimelinePlan, StereoTimelineReport,
)
from .wave_reader import WavPacketReader

JOINT_REPORT_FORMAT = "sonumio-verified-stereo-joint-qa-v1"


@dataclass(frozen=True, slots=True)
class StereoJointReport:
    """Two numerical diagnostics bound to one fully verified PCM file."""

    source_sha256: str
    source_frames: int
    whole: StereoBandReport
    tail: StereoTailReport
    timeline: StereoTimelineReport | None = None

    def __post_init__(self) -> None:
        if (
            type(self.source_sha256) is not str
            or len(self.source_sha256) != 64
            or any(c not in "0123456789abcdef" for c in self.source_sha256)
            or type(self.source_frames) is not int
            or self.source_frames <= 0
            or type(self.whole) is not StereoBandReport
            or type(self.tail) is not StereoTailReport
        ):
            raise AudioContractError("Invalid verified stereo joint report")
        if (
            self.whole.source_sha256 != self.source_sha256
            or self.tail.source_sha256 != self.source_sha256
            or self.tail.spectrum.source_sha256 != self.source_sha256
            or self.whole.frames != self.source_frames
            or self.tail.source_frames != self.source_frames
            or self.whole.sample_rate != self.tail.spectrum.sample_rate
        ):
            raise AudioIntegrityError("Joint stereo reports disagree on verified source")
        if self.timeline is not None:
            if type(self.timeline) is not StereoTimelineReport:
                raise AudioContractError("Expected exact stereo timeline report")
            if (self.timeline.source_sha256 != self.source_sha256 or
                    self.timeline.frames != self.source_frames):
                raise AudioIntegrityError("Stereo timeline disagrees on source identity")

    @property
    def passed(self) -> bool:
        return (
            self.whole.passed and self.tail.passed and
            (self.timeline is None or self.timeline.passed)
        )

    def as_dict(self) -> dict:
        document = {
            "protocol": JOINT_REPORT_FORMAT,
            "source_verified": True,
            "source_sha256": self.source_sha256,
            "source_frames": self.source_frames,
            "sample_rate": self.whole.sample_rate,
            "channels": 2,
            "whole": self.whole.as_dict(),
            "tail": self.tail.as_dict(),
            "passed": self.passed,
            "physical_phase_measured": False,
            "certified_true_peak_measured": False,
            "listening_quality_assessed": False,
            "model_inference": False,
        }
        if self.timeline is not None:
            document["timeline"] = self.timeline.as_dict()
        return document


def inspect_verified_stereo_qa(
    path: str | Path, *,
    expected_sha256: str | None = None,
    whole_plan: StereoBandPlan = StereoBandPlan(),
    whole_limits: StereoBandLimits = StereoBandLimits(),
    tail_plan: StereoTailPlan = StereoTailPlan(),
    tail_limits: StereoBandLimits = StereoBandLimits(),
    timeline_plan: StereoTimelinePlan | None = None,
    packet_frames: int = 8192,
) -> StereoJointReport:
    """Analyze one bounded source in one pass, then authenticate both reports.

    The existing analyzers own their own spectral and temporal contracts,
    and the canonical reader owns input identity and full-file SHA checks.
    This orchestration intentionally neither reimplements DSP nor rereads
    the same pathname after source verification.
    """
    if type(whole_plan) is not StereoBandPlan or type(tail_plan) is not StereoTailPlan:
        raise AudioContractError("Expected exact whole and tail spectrum plans")
    if type(whole_limits) is not StereoBandLimits or type(tail_limits) is not StereoBandLimits:
        raise AudioContractError("Expected exact whole and tail numerical gates")
    if timeline_plan is not None and type(timeline_plan) is not StereoTimelinePlan:
        raise AudioContractError("Expected exact optional stereo timeline plan")
    if type(packet_frames) is not int or not 1 <= packet_frames <= MAX_PACKET_FRAMES:
        raise AudioContractError("Invalid bounded joint inspection packet size")

    with WavPacketReader(
        path, packet_frames=packet_frames, expected_sha256=expected_sha256,
    ) as reader:
        whole_meter = StereoBandAccumulator(
            reader.info.sample_rate, reader.info.channels,
            plan=whole_plan, limits=whole_limits,
            expected_frames=reader.info.frames,
        )
        tail_meter = StereoTailAccumulator(
            reader.info.sample_rate, reader.info.channels,
            plan=tail_plan, limits=tail_limits,
            expected_frames=reader.info.frames,
        )
        timeline_meter = (
            StereoTimelineAccumulator(
                reader.info.sample_rate, reader.info.channels,
                plan=timeline_plan, expected_frames=reader.info.frames,
            ) if timeline_plan is not None else None
        )
        for packet in reader:
            whole_meter.update(packet)
            tail_meter.update(packet)
            if timeline_meter is not None:
                timeline_meter.update(packet)
        if reader.state != "verified" or reader.verified_sha256 is None:
            raise AudioIntegrityError("Joint stereo WAV source is not authenticated")
        digest = reader.verified_sha256
        whole = replace(whole_meter.finish(), source_sha256=digest)
        tail = tail_meter.finish()
        tail = replace(
            tail,
            source_sha256=digest,
            spectrum=replace(tail.spectrum, source_sha256=digest),
        )
        timeline = (
            replace(timeline_meter.finish(), source_sha256=digest)
            if timeline_meter is not None else None
        )
        return StereoJointReport(
            digest, reader.info.frames, whole, tail, timeline,
        )
