"""Two-source SHA-verified audio numerical regression and quality delta checks.

No assumptions about the meaning of higher/lower loudness, or the quality
of human listening, are made. A comparison is *not* published until both
WAV inputs have independently passed canonical-byte verification.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
import math
from pathlib import Path

from .delivery_audit import (
    DeliveryAuditOptions, DeliveryPolicy, VerifiedDeliveryAudit,
    _optional_float, _optional_int, inspect_verified_delivery,
    _unique_fields, _no_constant,
)
from .errors import AudioContractError, AudioIntegrityError, AudioLimitError

COMPARISON_FORMAT = "sonumio-audio-delivery-comparison-policy-v1"
REPORT_FORMAT = "sonumio-verified-delivery-comparison-v1"
MAX_COMPARISON_POLICY_BYTES = 16 * 1024


@dataclass(frozen=True, slots=True)
class ComparisonPolicy:
    maximum_abs_integrated_shift_lu: float | None = None
    maximum_momentary_increase_lu: float | None = None
    maximum_lra_increase_lu: float | None = None
    maximum_sample_peak_increase: float | None = None
    maximum_estimated_peak_increase: float | None = None
    maximum_absolute_dc_increase: float | None = None
    maximum_clipping_fraction_increase: float | None = None
    maximum_abs_rms_shift_db: float | None = None
    maximum_abs_frame_delta: int | None = None
    require_same_frames: bool = True
    require_same_channels: bool = True

    def __post_init__(self) -> None:
        for name in ("maximum_abs_integrated_shift_lu", "maximum_momentary_increase_lu",
                     "maximum_lra_increase_lu", "maximum_abs_rms_shift_db"):
            _optional_float(getattr(self, name), name, 0., 120.)
        for name in ("maximum_sample_peak_increase", "maximum_estimated_peak_increase",
                     "maximum_absolute_dc_increase"):
            _optional_float(getattr(self, name), name, 0., 10.)
        _optional_float(self.maximum_clipping_fraction_increase,
                        "maximum_clipping_fraction_increase", 0., 1.)
        _optional_int(self.maximum_abs_frame_delta, "maximum_abs_frame_delta", 0, 48_000*120)
        if type(self.require_same_frames) is not bool or type(self.require_same_channels) is not bool:
            raise AudioContractError("Comparison topology switches must be booleans")

    @property
    def needs_lra(self) -> bool:
        return self.maximum_lra_increase_lu is not None

    @property
    def needs_peak_estimate(self) -> bool:
        return self.maximum_estimated_peak_increase is not None

    def encode(self) -> bytes:
        raw = json.dumps({"format": COMPARISON_FORMAT,"limits":asdict(self)},
                         sort_keys=True,separators=(",", ":"),allow_nan=False,
                         ensure_ascii=True).encode("ascii")
        if len(raw)>MAX_COMPARISON_POLICY_BYTES:
            raise AudioLimitError("Comparison policy too large")
        return raw

    @property
    def sha256(self) -> str:
        return sha256(self.encode()).hexdigest()


def parse_comparison_policy(data: bytes) -> ComparisonPolicy:
    if type(data) is not bytes or not 1<=len(data)<=MAX_COMPARISON_POLICY_BYTES:
        raise AudioLimitError("Invalid comparison policy byte count")
    try:
        row=json.loads(data.decode("utf-8"),object_pairs_hook=_unique_fields,
                       parse_constant=_no_constant)
    except AudioContractError:
        raise
    except (UnicodeError,ValueError,RecursionError) as exc:
        raise AudioContractError("Invalid comparison policy JSON") from exc
    if type(row) is not dict or set(row)!={"format","limits"}:
        raise AudioContractError("Comparison policy requires format and limits")
    if row["format"]!=COMPARISON_FORMAT or type(row["limits"]) is not dict:
        raise AudioContractError("Unsupported comparison policy")
    if not set(row["limits"])<=set(ComparisonPolicy.__dataclass_fields__):
        raise AudioContractError("Unknown comparison threshold")
    return ComparisonPolicy(**row["limits"])


@dataclass(frozen=True, slots=True)
class ComparisonDelta:
    code: str
    baseline: float | int | None
    candidate: float | int | None
    signed_change: float | int | None
    unit: str

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ComparisonFinding:
    code: str
    measured: float | int | None
    limit: float | int
    relation: str
    unit: str

    def as_dict(self) -> dict:
        return asdict(self)


def _signed_metric(code: str, baseline, candidate, unit: str, *, ratio_db=False
                   ) -> ComparisonDelta:
    if baseline is not None and (type(baseline) not in (float,int) or not math.isfinite(baseline)):
        raise AudioContractError("Nonfinite baseline metric")
    if candidate is not None and (type(candidate) not in (float,int) or not math.isfinite(candidate)):
        raise AudioContractError("Nonfinite candidate metric")
    if baseline is None or candidate is None:
        delta=None
    elif ratio_db:
        if baseline<0 or candidate<0:
            raise AudioContractError("Negative RMS amplitude")
        delta=(0. if baseline==candidate==0 else
               20.*math.log10(candidate/baseline)
               if baseline>0 and candidate>0 else None)
    else:
        delta=candidate-baseline
    return ComparisonDelta(code,baseline,candidate,delta,unit)


def derive_comparison_deltas(baseline: VerifiedDeliveryAudit,
                             candidate: VerifiedDeliveryAudit) -> tuple[ComparisonDelta, ...]:
    if type(baseline) is not VerifiedDeliveryAudit or type(candidate) is not VerifiedDeliveryAudit:
        raise AudioContractError("Expected two fully verified delivery audits")
    if baseline.sample_rate!=candidate.sample_rate:
        raise AudioContractError("Source sample clocks are not comparable")
    def get_audit(obj,field):
        return obj.integrated_loudness.get(field)
    def lra(obj):
        return obj.loudness_range.get('range_lu') if obj.loudness_range is not None else None
    def est(obj):
        return obj.finite_sinc_peak.get('estimated_peak') if obj.finite_sinc_peak is not None else None
    return (
        _signed_metric("integrated-loudness",get_audit(baseline,'integrated_lkfs'),
                       get_audit(candidate,'integrated_lkfs'),"LU"),
        _signed_metric("maximum-momentary",get_audit(baseline,'maximum_momentary_lkfs'),
                       get_audit(candidate,'maximum_momentary_lkfs'),"LU"),
        _signed_metric("loudness-range",lra(baseline),lra(candidate),"LU"),
        _signed_metric("sample-peak",baseline.quality.peak_amplitude,
                       candidate.quality.peak_amplitude,"linear"),
        _signed_metric("estimated-peak",est(baseline),est(candidate),"linear"),
        _signed_metric("absolute-dc",baseline.quality.dc_offset_absolute,
                       candidate.quality.dc_offset_absolute,"linear"),
        _signed_metric("clip-fraction",baseline.quality.clipping_fraction,
                       candidate.quality.clipping_fraction,"fraction"),
        _signed_metric("rms-shift-db",baseline.quality.rms_amplitude,
                       candidate.quality.rms_amplitude,"dB",ratio_db=True),
        _signed_metric("frame-count",baseline.frames,candidate.frames,"frames"),
    )


def evaluate_comparison(policy: ComparisonPolicy, baseline: VerifiedDeliveryAudit,
                        candidate: VerifiedDeliveryAudit) -> tuple[tuple[ComparisonDelta, ...], tuple[ComparisonFinding, ...]]:
    if type(policy) is not ComparisonPolicy:
        raise AudioContractError("Expected comparison policy")
    deltas=derive_comparison_deltas(baseline,candidate)
    values={delta.code:delta for delta in deltas}
    findings=[]
    if policy.require_same_channels and baseline.channels!=candidate.channels:
        findings.append(ComparisonFinding("channel-topology-changed",candidate.channels,
                                          baseline.channels,"equal","channels"))
    if policy.require_same_frames and baseline.frames!=candidate.frames:
        findings.append(ComparisonFinding("duration-changed",candidate.frames,
                                          baseline.frames,"equal","frames"))
    def ceiling(metric,code,limit,*,absolute=False):
        if limit is None:return
        value=values[metric].signed_change
        measured=abs(value) if value is not None and absolute else value
        if measured is None or measured>limit:
            findings.append(ComparisonFinding(code,measured,limit,
                                             "maximum-absolute" if absolute else "maximum",values[metric].unit))
    ceiling("integrated-loudness","integrated-loudness-shift",policy.maximum_abs_integrated_shift_lu,absolute=True)
    ceiling("maximum-momentary","momentary-loudness-increase",policy.maximum_momentary_increase_lu)
    ceiling("loudness-range","loudness-range-increase",policy.maximum_lra_increase_lu)
    ceiling("sample-peak","sample-peak-increase",policy.maximum_sample_peak_increase)
    ceiling("estimated-peak","estimated-peak-increase",policy.maximum_estimated_peak_increase)
    ceiling("absolute-dc","dc-increase",policy.maximum_absolute_dc_increase)
    ceiling("clip-fraction","clip-fraction-increase",policy.maximum_clipping_fraction_increase)
    ceiling("rms-shift-db","rms-shift",policy.maximum_abs_rms_shift_db,absolute=True)
    ceiling("frame-count","frame-delta",policy.maximum_abs_frame_delta,absolute=True)
    return deltas,tuple(findings)


@dataclass(frozen=True, slots=True)
class VerifiedDeliveryComparison:
    baseline: VerifiedDeliveryAudit
    candidate: VerifiedDeliveryAudit
    policy_sha256: str
    deltas: tuple[ComparisonDelta, ...]
    findings: tuple[ComparisonFinding, ...]
    protocol: str = REPORT_FORMAT

    @property
    def passed(self) -> bool:
        return not self.findings

    def as_dict(self, *, include_audits: bool = False) -> dict:
        if type(include_audits) is not bool:
            raise AudioContractError("include_audits must be boolean")
        doc = {
            "protocol": self.protocol,
            "baseline_sha256": self.baseline.source_sha256,
            "candidate_sha256": self.candidate.source_sha256,
            "identical_source_bytes": self.baseline.source_sha256==self.candidate.source_sha256,
            "baseline_audit_sha256": self.baseline.digest,
            "candidate_audit_sha256": self.candidate.digest,
            "policy_sha256": self.policy_sha256,
            "deltas": [delta.as_dict() for delta in self.deltas],
            "findings": [f.as_dict() for f in self.findings],
            "passed": self.passed,
            "both_sources_verified": True,
            "audio_modified": False,
            "human_quality_comparison_performed": False,
            "broadcast_meter_certified": False,
            "model_inference": False,
        }
        if include_audits:
            doc["baseline_audit"]=self.baseline.as_dict()
            doc["candidate_audit"]=self.candidate.as_dict()
        return doc

    @property
    def digest(self) -> str:
        raw=json.dumps(self.as_dict(include_audits=True),sort_keys=True,
                       separators=(",", ":"),ensure_ascii=True,allow_nan=False)
        return sha256(raw.encode("ascii")).hexdigest()


def compare_verified_audio(
    baseline_path: str | Path, candidate_path: str | Path,
    *, policy: ComparisonPolicy = ComparisonPolicy(),
    options: DeliveryAuditOptions = DeliveryAuditOptions(),
    baseline_sha256: str | None = None, candidate_sha256: str | None = None,
) -> VerifiedDeliveryComparison:
    """Never return partial comparisons if either source fails verification."""
    if type(policy) is not ComparisonPolicy or type(options) is not DeliveryAuditOptions:
        raise AudioContractError("Expected comparison policy and numeric audit options")
    use_lra = options.include_loudness_range or policy.needs_lra
    use_peak = options.include_finite_sinc_peak or policy.needs_peak_estimate
    if use_lra!=options.include_loudness_range or use_peak!=options.include_finite_sinc_peak:
        options=replace(options,include_loudness_range=use_lra,
                        include_finite_sinc_peak=use_peak)
    blank=DeliveryPolicy()
    baseline=inspect_verified_delivery(baseline_path,blank,
                                       options=options,expected_sha256=baseline_sha256)
    candidate=inspect_verified_delivery(candidate_path,blank,
                                        options=options,expected_sha256=candidate_sha256)
    deltas,findings=evaluate_comparison(policy,baseline,candidate)
    return VerifiedDeliveryComparison(baseline,candidate,policy.sha256,deltas,findings)
