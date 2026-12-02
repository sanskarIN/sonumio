"""Signed numerical changes between two independently verified stereo releases.

Sonumio's stereo delivery meter already reports centered correlation, hypothetical
50/50 mono fold-down retention, RMS balance and inter-channel DC. This module
compares two *completed* metering reports; no waveform is reconstructed, no
phase is inferred from Pearson correlation, and no perceptual claim is made.

Absolute candidate values remain visible alongside signed deltas. Missing or
undefined statistics fail every requested dependent rule rather than being
silently treated as zero or passing a quality gate.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
from pathlib import Path

from .delivery_audit import _optional_float, _unique_fields, _no_constant
from .errors import AudioContractError, AudioIntegrityError, AudioLimitError
from .stereo_delivery import (
    StereoDeliveryPolicy, StereoNumericalSummary, VerifiedStereoDelivery,
    inspect_verified_stereo,
)

POLICY_FORMAT = "sonumio-stereo-release-comparison-policy-v1"
REPORT_FORMAT = "sonumio-stereo-release-comparison-v1"
MAX_POLICY_BYTES = 16 * 1024
MAX_FRAMES_DIFFERENCE = 120 * 192000


def _integer(value, name: str, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise AudioContractError(f"{name} must be an integer in [{low}, {high}]")
    return value


@dataclass(frozen=True, slots=True)
class StereoComparisonPolicy:
    """All thresholds opt-in; signed changes have precisely defined direction.

    A correlation drop is `reference - candidate`, even for negative source
    correlations. Mono retention drop and channel-minimum RMS drop use the same
    reference-to-candidate direction. An imbalance/DC increase is `candidate -
    reference`; improvements in any direction never trigger an upper bound.
    """

    maximum_correlation_drop: float | None = None
    maximum_mono_retention_drop: float | None = None
    maximum_channel_imbalance_increase_db: float | None = None
    maximum_channel_dc_difference_increase: float | None = None
    maximum_min_channel_rms_drop_db: float | None = None
    maximum_lr_balance_shift_db: float | None = None
    maximum_frame_difference: int | None = None
    forbid_strong_correlation_sign_flip: bool = False
    minimum_strong_correlation: float = .5

    def __post_init__(self) -> None:
        for name, high in (
            ("maximum_correlation_drop", 2.0),
            ("maximum_mono_retention_drop", 1.0),
            ("maximum_channel_imbalance_increase_db", 120.0),
            ("maximum_channel_dc_difference_increase", 2.0),
            ("maximum_min_channel_rms_drop_db", 120.0),
            ("maximum_lr_balance_shift_db", 120.0),
        ):
            _optional_float(getattr(self, name), name, 0., high)
        if self.maximum_frame_difference is not None:
            _integer(self.maximum_frame_difference, "maximum frame difference", 0,
                     MAX_FRAMES_DIFFERENCE)
        if type(self.forbid_strong_correlation_sign_flip) is not bool:
            raise AudioContractError("Sign flip gate must be boolean")
        if self.minimum_strong_correlation is None:
            raise AudioContractError("minimum strong correlation cannot be null")
        _optional_float(self.minimum_strong_correlation,
                        "minimum strong correlation", 0., 1.)

    def encode(self) -> bytes:
        payload = json.dumps({"format": POLICY_FORMAT, "limits": asdict(self)},
            ensure_ascii=True, allow_nan=False, sort_keys=True,
            separators=(",", ":")).encode("ascii")
        if len(payload) > MAX_POLICY_BYTES:
            raise AudioLimitError("Stereo comparison policy exceeds byte cap")
        return payload

    @property
    def sha256(self) -> str:
        return sha256(self.encode()).hexdigest()


def parse_stereo_comparison_policy(payload: bytes) -> StereoComparisonPolicy:
    if type(payload) is not bytes or not 1 <= len(payload) <= MAX_POLICY_BYTES:
        raise AudioLimitError("Invalid bounded stereo comparison policy bytes")
    try:
        doc = json.loads(payload.decode("utf-8"), object_pairs_hook=_unique_fields,
                         parse_constant=_no_constant)
    except AudioContractError:
        raise
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise AudioContractError("Invalid stereo comparison policy JSON") from exc
    if type(doc) is not dict or set(doc) != {"format", "limits"}:
        raise AudioContractError("Invalid stereo comparison policy fields")
    if doc["format"] != POLICY_FORMAT or type(doc["limits"]) is not dict:
        raise AudioContractError("Unsupported stereo comparison policy schema")
    if not set(doc["limits"]) <= set(StereoComparisonPolicy.__dataclass_fields__):
        raise AudioContractError("Unknown stereo comparison limit")
    return StereoComparisonPolicy(**doc["limits"])


@dataclass(frozen=True, slots=True)
class StereoComparisonFinding:
    code: str
    reference: float | int | None
    candidate: float | int | None
    measured: float | int | None
    limit: float | int
    unit: str
    relation: str = "maximum"

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class StereoComparisonMetrics:
    correlation_change: float | None
    correlation_drop: float | None
    mono_retention_change: float | None
    mono_retention_drop: float | None
    channel_imbalance_change_db: float | None
    channel_imbalance_increase_db: float | None
    channel_dc_difference_change: float
    channel_dc_difference_increase: float
    minimum_channel_rms_change_db: float | None
    minimum_channel_rms_drop_db: float | None
    lr_balance_shift_db: float | None
    strong_correlation_sign_flip: bool | None
    frame_difference: int

    def as_dict(self) -> dict:
        return asdict(self)


def _safe_metric(value: float | int | None, name: str, low: float,
                 high: float) -> float | None:
    if value is None:
        return None
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise AudioIntegrityError(f"Invalid stereo comparison metric: {name}")
    return float(value)


def _db_ratio(candidate: float, reference: float) -> float | None:
    if candidate <= 0. or reference <= 0.:
        return None
    return 20 * math.log10(candidate / reference)


def stereo_comparison_metrics(reference: StereoNumericalSummary,
                              candidate: StereoNumericalSummary, *,
                              reference_frames: int, candidate_frames: int,
                              strong_threshold: float = .5) -> StereoComparisonMetrics:
    if type(reference) is not StereoNumericalSummary or type(candidate) is not StereoNumericalSummary:
        raise AudioContractError("Expected complete stereo numerical summaries")
    _integer(reference_frames, "reference frames", 1, 120*192000)
    _integer(candidate_frames, "candidate frames", 1, 120*192000)
    _optional_float(strong_threshold, "strong correlation threshold", 0, 1)
    entries = (reference, candidate)
    for summary in entries:
        _safe_metric(summary.centered_correlation, "correlation", -1, 1)
        _safe_metric(summary.equal_mix_retention, "mono retention", 0, 1)
        _safe_metric(summary.channel_imbalance_db, "imbalance", 0, 120)
        _safe_metric(summary.channel_dc_difference, "dc difference", 0, 2)
        _safe_metric(summary.minimum_channel_rms, "minimum RMS", 0, 10)
        _safe_metric(summary.left_rms, "left RMS", 0, 10)
        _safe_metric(summary.right_rms, "right RMS", 0, 10)
    def change(key: str) -> float | None:
        a = getattr(reference, key)
        b = getattr(candidate, key)
        return float(b - a) if a is not None and b is not None else None
    correlation_change = change("centered_correlation")
    retention_change = change("equal_mix_retention")
    imbalance_change = change("channel_imbalance_db")
    dc_change = change("channel_dc_difference")
    min_rms_db = _db_ratio(candidate.minimum_channel_rms, reference.minimum_channel_rms)
    base_lr = _db_ratio(reference.right_rms, reference.left_rms)
    cand_lr = _db_ratio(candidate.right_rms, candidate.left_rms)
    balance_shift = (cand_lr - base_lr if base_lr is not None and cand_lr is not None
                     else None)
    ref_corr = reference.centered_correlation
    cand_corr = candidate.centered_correlation
    flip = None
    if ref_corr is not None and cand_corr is not None:
        flip = bool(ref_corr*cand_corr < 0 and
                    abs(ref_corr) >= strong_threshold and
                    abs(cand_corr) >= strong_threshold)
    return StereoComparisonMetrics(
        correlation_change=correlation_change,
        correlation_drop=-correlation_change if correlation_change is not None else None,
        mono_retention_change=retention_change,
        mono_retention_drop=-retention_change if retention_change is not None else None,
        channel_imbalance_change_db=imbalance_change,
        channel_imbalance_increase_db=imbalance_change,
        channel_dc_difference_change=dc_change,
        channel_dc_difference_increase=dc_change,
        minimum_channel_rms_change_db=min_rms_db,
        minimum_channel_rms_drop_db=-min_rms_db if min_rms_db is not None else None,
        lr_balance_shift_db=balance_shift,
        strong_correlation_sign_flip=flip,
        frame_difference=abs(reference_frames-candidate_frames),
    )


def evaluate_stereo_comparison(policy: StereoComparisonPolicy,
        reference: StereoNumericalSummary, candidate: StereoNumericalSummary, *,
        reference_frames: int, candidate_frames: int
        ) -> tuple[StereoComparisonMetrics, tuple[StereoComparisonFinding, ...]]:
    if type(policy) is not StereoComparisonPolicy:
        raise AudioContractError("Expected strict stereo comparison policy")
    metrics = stereo_comparison_metrics(
        reference, candidate, reference_frames=reference_frames,
        candidate_frames=candidate_frames,
        strong_threshold=policy.minimum_strong_correlation,
    )
    checks = (
        ("correlation-drop", metrics.correlation_drop, policy.maximum_correlation_drop,
         reference.centered_correlation, candidate.centered_correlation, "correlation"),
        ("mono-retention-drop", metrics.mono_retention_drop,
         policy.maximum_mono_retention_drop,
         reference.equal_mix_retention, candidate.equal_mix_retention, "fraction"),
        ("channel-imbalance-increase", metrics.channel_imbalance_increase_db,
         policy.maximum_channel_imbalance_increase_db,
         reference.channel_imbalance_db, candidate.channel_imbalance_db, "dB"),
        ("dc-difference-increase", metrics.channel_dc_difference_increase,
         policy.maximum_channel_dc_difference_increase,
         reference.channel_dc_difference, candidate.channel_dc_difference, "linear"),
        ("minimum-rms-drop", metrics.minimum_channel_rms_drop_db,
         policy.maximum_min_channel_rms_drop_db,
         reference.minimum_channel_rms, candidate.minimum_channel_rms, "dB"),
        ("left-right-balance-shift", abs(metrics.lr_balance_shift_db)
         if metrics.lr_balance_shift_db is not None else None,
         policy.maximum_lr_balance_shift_db, None, None, "dB"),
        ("frame-difference", metrics.frame_difference, policy.maximum_frame_difference,
         reference_frames, candidate_frames, "frames"),
    )
    findings = []
    for code, measured, limit, base, cand, unit in checks:
        if limit is None:
            continue
        if measured is None or measured > limit:
            findings.append(StereoComparisonFinding(
                code, base, cand, measured, limit, unit))
    if policy.forbid_strong_correlation_sign_flip and metrics.strong_correlation_sign_flip is not False:
        findings.append(StereoComparisonFinding(
            "strong-correlation-sign-flip", reference.centered_correlation,
            candidate.centered_correlation,
            1 if metrics.strong_correlation_sign_flip else None, 0, "boolean"))
    return metrics, tuple(findings)


@dataclass(frozen=True, slots=True)
class VerifiedStereoComparison:
    reference_sha256: str
    candidate_sha256: str
    reference_frames: int
    candidate_frames: int
    sample_rate: int
    policy_sha256: str
    reference: StereoNumericalSummary
    candidate: StereoNumericalSummary
    metrics: StereoComparisonMetrics
    findings: tuple[StereoComparisonFinding, ...]
    protocol: str = REPORT_FORMAT

    @property
    def passed(self) -> bool:
        return not self.findings

    def as_dict(self) -> dict:
        return {
            "protocol": self.protocol,
            "reference_sha256": self.reference_sha256,
            "candidate_sha256": self.candidate_sha256,
            "reference_frames": self.reference_frames,
            "candidate_frames": self.candidate_frames,
            "sample_rate": self.sample_rate,
            "channels": 2,
            "policy_sha256": self.policy_sha256,
            "reference": self.reference.as_dict(),
            "candidate": self.candidate.as_dict(),
            "metrics": self.metrics.as_dict(),
            "findings": [finding.as_dict() for finding in self.findings],
            "passed": self.passed,
            "source_verified": True,
            "both_sources_verified": True,
            "sources_modified": False,
            "physical_phase_measured": False,
            "perceptual_quality_assessed": False,
            "model_inference": False,
        }

    @property
    def digest(self) -> str:
        return sha256(json.dumps(self.as_dict(),sort_keys=True,
            separators=(",", ":"),ensure_ascii=True,
            allow_nan=False).encode("ascii")).hexdigest()


def compare_verified_stereo(
    reference_path: str | Path, candidate_path: str | Path, *,
    reference_sha256: str, candidate_sha256: str,
    policy: StereoComparisonPolicy = StereoComparisonPolicy(),
    packet_frames: int = 8192,
) -> VerifiedStereoComparison:
    """Both input WAV digests are mandatory; never return partly checked comparisons."""
    if type(policy) is not StereoComparisonPolicy:
        raise AudioContractError("Expected strict stereo comparison policy")
    if type(reference_sha256) is not str or type(candidate_sha256) is not str:
        raise AudioContractError("Each source must have an explicit SHA256 pin")
    reference = inspect_verified_stereo(
        reference_path, StereoDeliveryPolicy(),
        packet_frames=packet_frames, expected_sha256=reference_sha256,
    )
    candidate = inspect_verified_stereo(
        candidate_path, StereoDeliveryPolicy(),
        packet_frames=packet_frames, expected_sha256=candidate_sha256,
    )
    if (reference.sample_rate != candidate.sample_rate
            or reference.channels != candidate.channels):
        raise AudioContractError("Comparison requires identical sample clocks and stereo layout")
    metrics, findings = evaluate_stereo_comparison(
        policy, reference.numerical, candidate.numerical,
        reference_frames=reference.frames, candidate_frames=candidate.frames,
    )
    return VerifiedStereoComparison(
        reference.source_sha256, candidate.source_sha256,
        reference.frames, candidate.frames, reference.sample_rate,
        policy.sha256, reference.numerical, candidate.numerical,
        metrics, findings,
    )
