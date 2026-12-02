"""Verified multi-meter mono/stereo audio delivery policy evaluation.

Performs *one* sequential, fully authenticated WAVE read. Existing bounded
K-weighted, EBU loudness-range, finite-sinc peak and PCM signal-health
meters remain independent: a metric is never represented as certified
true peak, human listening quality, or recording rights verification.

A failed numerical gate produces a complete, inspectable report; malformed
or unverified input produces no report. No input WAV is ever modified.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import math

from .errors import AudioContractError, AudioIntegrityError, AudioLimitError
from .interpolated_peak import (
    InterpolatedPeakAccumulator, PeakEstimateSettings,
    MAX_PACKET_FRAMES as MAX_PEAK_PACKET_FRAMES,
    MAX_PRODUCTS as MAX_INTERPOLATION_PRODUCTS,
)
from .k_weighted_loudness import (
    WeightedLoudnessAccumulator, MAX_PACKET_FRAMES, REFERENCE_RATE,
    MAX_DURATION_SECONDS,
)
from .loudness_range import StreamingLoudnessRangeAccumulator
from .quality import QualityLimits, QualityReport
from .stream_quality import StreamingQualityAccumulator
from .streaming import FramePacket
from .wave_reader import WavPacketReader

POLICY_FORMAT = "sonumio-audio-delivery-policy-v1"
REPORT_FORMAT = "sonumio-verified-audio-delivery-report-v1"
MAX_POLICY_BYTES = 16 * 1024
MAX_COMBINED_WORK = 900_000_000


def _optional_float(value, name: str, low: float, high: float) -> float | None:
    if value is None:
        return None
    if type(value) not in (int, float) or not math.isfinite(value):
        raise AudioContractError(name + " must be a finite scalar")
    if not low <= value <= high:
        raise AudioContractError(name + " exceeds numeric bounds")
    return float(value)


def _optional_int(value, name: str, low: int, high: int) -> int | None:
    if value is None:
        return None
    if type(value) is not int or not low <= value <= high:
        raise AudioContractError(name + " must be a bounded integer")
    return value


@dataclass(frozen=True, slots=True)
class DeliveryPolicy:
    """Explicit optional gates; absent limits never silently reject a source.

    Peak amplitudes are linear float PCM (1 means nominal full scale).
    Loudness limits are integrated LKFS, LRA limits are loudness units.
    All comparisons use their declared numeric units, not an implicit dB
    conversion or a dynamically learned perceptual quality threshold.
    """

    minimum_integrated_lkfs: float | None = None
    maximum_integrated_lkfs: float | None = None
    maximum_loudness_range_lu: float | None = None
    maximum_momentary_lkfs: float | None = None
    maximum_sample_peak: float | None = None
    maximum_estimated_peak: float | None = None
    maximum_absolute_dc: float | None = None
    maximum_clipping_fraction: float | None = None
    minimum_frames: int | None = None

    def __post_init__(self) -> None:
        for name in ("minimum_integrated_lkfs", "maximum_integrated_lkfs", "maximum_momentary_lkfs"):
            _optional_float(getattr(self, name), name, -120.0, 20.0)
        for name in ("maximum_sample_peak", "maximum_estimated_peak", "maximum_absolute_dc"):
            _optional_float(getattr(self, name), name, 0.0, 10.0)
        _optional_float(self.maximum_loudness_range_lu, "maximum_loudness_range_lu", 0.0, 120.0)
        _optional_float(self.maximum_clipping_fraction, "maximum_clipping_fraction", 0.0, 1.0)
        _optional_int(self.minimum_frames, "minimum_frames", 1, REFERENCE_RATE*MAX_DURATION_SECONDS)
        if (self.minimum_integrated_lkfs is not None and self.maximum_integrated_lkfs is not None
                and self.minimum_integrated_lkfs > self.maximum_integrated_lkfs):
            raise AudioContractError("minimum integrated loudness exceeds maximum")

    @property
    def needs_lra(self) -> bool:
        return self.maximum_loudness_range_lu is not None

    @property
    def needs_peak_estimate(self) -> bool:
        return self.maximum_estimated_peak is not None

    def encode(self) -> bytes:
        raw = json.dumps({"format": POLICY_FORMAT, "limits": asdict(self)},
                         ensure_ascii=True, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode("ascii")
        if len(raw) > MAX_POLICY_BYTES:
            raise AudioLimitError("Delivery policy exceeds encoded byte cap")
        return raw

    @property
    def sha256(self) -> str:
        return sha256(self.encode()).hexdigest()


def _unique_fields(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise AudioContractError("Duplicate delivery policy JSON key: " + key)
        result[key] = value
    return result


def _no_constant(name: str):
    raise AudioContractError("Nonfinite JSON constant: " + name)


def parse_delivery_policy(data: bytes) -> DeliveryPolicy:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_POLICY_BYTES:
        raise AudioLimitError("Invalid delivery policy byte length")
    try:
        document = json.loads(data.decode("utf-8"),
                              object_pairs_hook=_unique_fields,
                              parse_constant=_no_constant)
    except AudioContractError:
        raise
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise AudioContractError("Malformed delivery policy JSON") from exc
    if type(document) is not dict or set(document) != {"format", "limits"}:
        raise AudioContractError("Delivery policy requires format and limits")
    if document["format"] != POLICY_FORMAT or type(document["limits"]) is not dict:
        raise AudioContractError("Unsupported delivery policy format")
    fields = DeliveryPolicy.__dataclass_fields__
    if not set(document["limits"]) <= set(fields):
        raise AudioContractError("Unknown delivery policy limit")
    return DeliveryPolicy(**document["limits"])


@dataclass(frozen=True, slots=True)
class DeliveryAuditOptions:
    include_loudness_range: bool = False
    include_finite_sinc_peak: bool = False
    peak_settings: PeakEstimateSettings = PeakEstimateSettings()
    packet_frames: int = 8192

    def __post_init__(self) -> None:
        if type(self.include_loudness_range) is not bool:
            raise AudioContractError("include_loudness_range must be boolean")
        if type(self.include_finite_sinc_peak) is not bool:
            raise AudioContractError("include_finite_sinc_peak must be boolean")
        if type(self.peak_settings) is not PeakEstimateSettings:
            raise AudioContractError("Expected PeakEstimateSettings")
        if type(self.packet_frames) is not int or not 1 <= self.packet_frames <= MAX_PACKET_FRAMES:
            raise AudioContractError("Invalid delivery packet length")


@dataclass(frozen=True, slots=True)
class DeliveryFinding:
    code: str
    measured: float | int | None
    limit: float | int
    relation: str
    unit: str

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class VerifiedDeliveryAudit:
    source_sha256: str
    sample_rate: int
    channels: int
    frames: int
    bits_per_sample: int
    file_bytes: int
    policy_sha256: str
    options: DeliveryAuditOptions
    quality: QualityReport
    integrated_loudness: dict
    loudness_range: dict | None
    finite_sinc_peak: dict | None
    findings: tuple[DeliveryFinding, ...]
    protocol: str = REPORT_FORMAT

    @property
    def passed(self) -> bool:
        return not self.findings

    def as_dict(self) -> dict:
        return {
            "protocol": self.protocol,
            "source_sha256": self.source_sha256,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "frames": self.frames,
            "bits_per_sample": self.bits_per_sample,
            "file_bytes": self.file_bytes,
            "policy_sha256": self.policy_sha256,
            "options": asdict(self.options),
            "quality": self.quality.as_dict(),
            "integrated_loudness": self.integrated_loudness,
            "loudness_range": self.loudness_range,
            "finite_sinc_peak": self.finite_sinc_peak,
            "findings": [record.as_dict() for record in self.findings],
            "passed": self.passed,
            "source_verified": True,
            "source_modified": False,
            "stage": "decoded-integer-pcm",
            "true_peak_measured": False,
            "broadcast_meter_certified": False,
            "human_quality_assessed": False,
            "recording_rights_verified": False,
            "model_inference": False,
        }

    @property
    def digest(self) -> str:
        document = json.dumps(self.as_dict(), sort_keys=True,
                              separators=(",", ":"), allow_nan=False)
        return sha256(document.encode("ascii")).hexdigest()


def _check_gate(findings: list[DeliveryFinding], code: str,
                value: float | int | None, limit: float | int | None,
                *, minimum: bool, unit: str) -> None:
    if limit is None:
        return
    fails = (value is None or (value < limit if minimum else value > limit))
    if fails:
        findings.append(DeliveryFinding(
            code, value, limit, "minimum" if minimum else "maximum", unit,
        ))


def evaluate_delivery_policy(
    policy: DeliveryPolicy,
    quality: QualityReport,
    integrated_loudness,
    loudness_range,
    finite_sinc_peak,
) -> tuple[DeliveryFinding, ...]:
    """Pure reproducible evaluation; absent required measurements fail closed."""
    if type(policy) is not DeliveryPolicy or type(quality) is not QualityReport:
        raise AudioContractError("Expected delivery policy and quality report")
    if not hasattr(integrated_loudness, "integrated_lkfs"):
        raise AudioContractError("Missing integrated loudness report")
    if policy.needs_lra and loudness_range is None:
        raise AudioContractError("LRA gate needs measured LRA evidence")
    if policy.needs_peak_estimate and finite_sinc_peak is None:
        raise AudioContractError("Estimated peak gate needs measured peak evidence")
    if quality.frames != integrated_loudness.frames:
        raise AudioIntegrityError("Quality and loudness clocks disagree")
    if loudness_range is not None and (
        loudness_range.frames != quality.frames or loudness_range.channels != quality.channels
    ):
        raise AudioIntegrityError("LRA and PCM clock or channel topology disagree")
    if finite_sinc_peak is not None and (
        finite_sinc_peak.frames != quality.frames or finite_sinc_peak.channels != quality.channels
    ):
        raise AudioIntegrityError("Peak estimate clock or channels disagree")
    result: list[DeliveryFinding] = []
    _check_gate(result, "integrated-lkfs-low", integrated_loudness.integrated_lkfs,
                policy.minimum_integrated_lkfs, minimum=True, unit="LKFS")
    _check_gate(result, "integrated-lkfs-high", integrated_loudness.integrated_lkfs,
                policy.maximum_integrated_lkfs, minimum=False, unit="LKFS")
    _check_gate(result, "momentary-lkfs-high", integrated_loudness.maximum_momentary_lkfs,
                policy.maximum_momentary_lkfs, minimum=False, unit="LKFS")
    _check_gate(result, "loudness-range-high",
                loudness_range.range_lu if loudness_range is not None else None,
                policy.maximum_loudness_range_lu, minimum=False, unit="LU")
    _check_gate(result, "sample-peak-high", quality.peak_amplitude,
                policy.maximum_sample_peak, minimum=False, unit="linear")
    _check_gate(result, "estimated-inter-sample-peak-high",
                finite_sinc_peak.estimated_peak if finite_sinc_peak is not None else None,
                policy.maximum_estimated_peak, minimum=False, unit="linear")
    _check_gate(result, "dc-absolute-high", quality.dc_offset_absolute,
                policy.maximum_absolute_dc, minimum=False, unit="linear")
    _check_gate(result, "clip-fraction-high", quality.clipping_fraction,
                policy.maximum_clipping_fraction, minimum=False, unit="fraction")
    _check_gate(result, "duration-frames-low", quality.frames,
                policy.minimum_frames, minimum=True, unit="frames")
    return tuple(result)


def inspect_verified_delivery(
    path: str | Path, policy: DeliveryPolicy = DeliveryPolicy(), *,
    options: DeliveryAuditOptions = DeliveryAuditOptions(),
    expected_sha256: str | None = None,
) -> VerifiedDeliveryAudit:
    """Run each requested bounded meter during one SHA-authenticated WAV pass."""
    if type(policy) is not DeliveryPolicy or type(options) is not DeliveryAuditOptions:
        raise AudioContractError("Expected delivery policy and audit options")
    with WavPacketReader(path, packet_frames=options.packet_frames,
                         expected_sha256=expected_sha256) as reader:
        rate, channels, frames = (
            reader.info.sample_rate, reader.info.channels, reader.info.frames,
        )
        if rate != REFERENCE_RATE or channels not in (1, 2):
            raise AudioContractError("Delivery reference requires 48 kHz mono/stereo PCM")
        # Preflight all work before scanning. An interpolator that exceeds its
        # measured work budget may never begin a partial audit.
        lra_on = options.include_loudness_range or policy.needs_lra
        peak_on = options.include_finite_sinc_peak or policy.needs_peak_estimate
        if peak_on:
            product_count = options.peak_settings.work(channels, frames)
            other_units = frames * channels * (32 if lra_on else 16)
            if product_count > MAX_INTERPOLATION_PRODUCTS or (
                product_count + other_units > MAX_COMBINED_WORK
            ):
                raise AudioLimitError("Combined audio delivery analysis exceeds work budget")
        loudness = WeightedLoudnessAccumulator(rate, channels, expected_frames=frames)
        quality_meter = StreamingQualityAccumulator(
            rate, channels, expected_frames=frames,
            limits=QualityLimits(),
        )
        lra = StreamingLoudnessRangeAccumulator(
            rate, channels, expected_frames=frames,
        ) if lra_on else None
        peak = InterpolatedPeakAccumulator(
            rate, channels, settings=options.peak_settings,
            expected_frames=frames,
        ) if peak_on else None
        for packet in reader:
            loudness.update(packet)
            quality_meter.update(packet)
            if lra is not None:
                lra.update(packet)
            if peak is not None:
                # Limit the peak estimator's allocation independently of the
                # caller's valid WAV packet length.
                for start in range(0, packet.frames, MAX_PEAK_PACKET_FRAMES):
                    peak.update(FramePacket(
                        packet.sample_rate, packet.start_frame + start,
                        packet.samples[:, start:start+MAX_PEAK_PACKET_FRAMES],
                    ))
        if reader.state != "verified" or reader.verified_sha256 is None:
            raise AudioIntegrityError("Incomplete authenticated delivery input")
        weighted = loudness.finish()
        quality = quality_meter.finalize()
        lra_report = lra.finish() if lra is not None else None
        peak_report = peak.finish() if peak is not None else None
        findings = evaluate_delivery_policy(policy, quality, weighted,
                                            lra_report, peak_report)
        return VerifiedDeliveryAudit(
            reader.verified_sha256, rate, channels, frames,
            reader.info.bits_per_sample, reader.info.file_bytes,
            policy.sha256, options, quality, weighted.as_dict(),
            lra_report.as_dict() if lra_report is not None else None,
            peak_report.as_dict() if peak_report is not None else None,
            findings,
        )
