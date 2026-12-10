"""Explicit numerical delivery gates for offline mixer renders.

Quality policies measure pre-encoding float PCM on the declared region.
They do not measure perceptual quality, LUFS, intersample true peak, copyright
or broadcast compliance. Quiet spans and stereo correlation are computed on
fixed analysis bins, with explicit bin resolution and signal thresholds.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

from .errors import AudioContractError, AudioIntegrityError, AudioLimitError
from .interpolated_peak import (
    InterpolatedPeakAccumulator, InterpolatedPeakReport, PeakEstimateSettings,
    MAX_PACKET_FRAMES as MAX_PEAK_PACKET_FRAMES,
    MAX_PRODUCTS as MAX_PEAK_PRODUCTS,
)
from .streaming import FramePacket
from .sample_mix_archive import preflight_mix_archive, publish_mix_archive, VerifiedMixArchive
from .sample_mix_graph import MAX_GRAPH_WORK
from .sample_mix_io import MixRecipe
from .sample_mix_render import PreparedMix
from .sample_preview_export import ExportSettings
from .sample_preview_waveform import MAX_BINS, MAX_TOTAL_BIN_CHANNELS, WaveformAccumulator, WaveformPlan, WaveformReport
from .sample_sequence import SequenceError, _integer, _label, _number
from .sample_sequence_bundle import VerifiedSampleBundle
from .sample_sequence_io import _array, _object
from .sample_sequence_preview import FrameRegion
from .sample_sequence_project import _decode, _json, _sha

FORMAT = "sonumio-mix-quality-policy-v1"
MAX_POLICY_BYTES = 256 * 1024
MAX_RULES = 17
MAX_QUALITY_FINDINGS = 32768
MAX_FLOAT32 = 3.4028234663852886e38


@dataclass(frozen=True, slots=True)
class StreamLimits:
    maximum_peak: float = 1.
    minimum_rms: float | None = None
    maximum_rms: float | None = None
    maximum_abs_dc: float | None = None
    maximum_overrange_fraction: float = 0.
    maximum_rail_fraction: float | None = None
    quiet_peak: float | None = None
    maximum_quiet_frames: int | None = None
    minimum_correlation: float | None = None
    correlation_minimum_rms: float = .0001
    maximum_estimated_peak: float | None = None

    def __post_init__(self) -> None:
        _number(self.maximum_peak, "maximum peak", 0, MAX_FLOAT32)
        for name in ("minimum_rms", "maximum_rms", "maximum_abs_dc", "quiet_peak", "maximum_estimated_peak"):
            value = getattr(self, name)
            if value is not None:
                _number(value, name, 0, MAX_FLOAT32)
        if self.minimum_rms is not None and self.maximum_rms is not None and self.minimum_rms > self.maximum_rms:
            raise SequenceError("minimum RMS exceeds maximum RMS")
        _number(self.maximum_overrange_fraction, "maximum overrange fraction", 0, 1)
        if self.maximum_rail_fraction is not None:
            _number(self.maximum_rail_fraction, "maximum rail fraction", 0, 1)
        if (self.quiet_peak is None) != (self.maximum_quiet_frames is None):
            raise SequenceError("quiet threshold and duration must be specified together")
        if self.maximum_quiet_frames is not None:
            _integer(self.maximum_quiet_frames, "maximum quiet frames", 0, 120 * 192000)
        if self.minimum_correlation is not None:
            _number(self.minimum_correlation, "minimum correlation", -1, 1)
        _number(self.correlation_minimum_rms, "minimum correlation RMS", 0, MAX_FLOAT32)


@dataclass(frozen=True, slots=True)
class QualityRule:
    node: str | None = None
    limits: StreamLimits = StreamLimits()

    def __post_init__(self) -> None:
        if self.node is not None:
            _label(self.node, "quality rule node")
        if type(self.limits) is not StreamLimits:
            raise SequenceError("expected stream quality limits")


@dataclass(frozen=True, slots=True)
class MixQualityPolicy:
    bundle_sha256: str
    recipe_sha256: str
    bins: int
    rules: tuple[QualityRule, ...]

    def __post_init__(self) -> None:
        _sha(self.bundle_sha256)
        _sha(self.recipe_sha256)
        _integer(self.bins, "quality bins", 1, MAX_BINS)
        if (type(self.rules) is not tuple or not 1 <= len(self.rules) <= MAX_RULES
                or any(type(rule) is not QualityRule for rule in self.rules)):
            raise SequenceError("expected bounded quality rule table")
        if len({rule.node for rule in self.rules}) != len(self.rules):
            raise SequenceError("duplicate quality stream rule")

    def encode(self) -> bytes:
        document = {"format": FORMAT, **asdict(self)}
        for rule in document["rules"]:
            if rule["limits"]["maximum_estimated_peak"] is None:
                del rule["limits"]["maximum_estimated_peak"]
        raw = _json(document)
        if len(raw) > MAX_POLICY_BYTES:
            raise AudioLimitError("mix quality policy exceeds byte budget")
        return raw

    @property
    def sha256(self) -> str:
        return sha256(self.encode()).hexdigest()


def parse_quality_policy(data: bytes) -> MixQualityPolicy:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_POLICY_BYTES:
        raise SequenceError("invalid mix quality policy size")
    obj = _object(_decode(data), {"format", "bundle_sha256", "recipe_sha256", "bins", "rules"},
                  set(), "mix quality policy")
    if obj["format"] != FORMAT:
        raise SequenceError("unsupported mix quality policy")
    rules = []
    for raw in _array(obj["rules"], MAX_RULES, "quality rules"):
        rule = _object(raw, {"node"}, {"limits"}, "quality rule")
        limits = StreamLimits(**_object(rule.get("limits", {}), set(), set(StreamLimits.__dataclass_fields__),
                                        "stream limits"))
        rules.append(QualityRule(rule["node"], limits))
    return MixQualityPolicy(obj["bundle_sha256"], obj["recipe_sha256"], obj["bins"], tuple(rules))


@dataclass(frozen=True, slots=True)
class QualityFinding:
    code: str
    measured: float | int | None
    limit: float | int
    channel: int | None = None
    region: FrameRegion | None = None


@dataclass(frozen=True, slots=True)
class StreamQualityReport:
    node: str | None
    limits: StreamLimits
    waveform: WaveformReport
    findings: tuple[QualityFinding, ...]
    quiet_regions: tuple[FrameRegion, ...]
    correlation_bins_checked: int
    correlation_bins_skipped: int
    estimated_intersample_peak: float | None = None

    @property
    def passed(self) -> bool:
        return not self.findings

    def as_dict(self, *, include_bins: bool = False) -> dict:
        limits = asdict(self.limits)
        if limits["maximum_estimated_peak"] is None:
            del limits["maximum_estimated_peak"]
        report = {"node": self.node, "limits": limits, "passed": self.passed,
                  "waveform": self.waveform.as_dict(include_bins=include_bins),
                  "findings": [asdict(finding) for finding in self.findings],
                  "quiet_regions": [asdict(region) for region in self.quiet_regions],
                  "correlation_bins_checked": self.correlation_bins_checked,
                  "correlation_bins_skipped": self.correlation_bins_skipped}
        if self.estimated_intersample_peak is not None:
            report["estimated_intersample_peak"] = self.estimated_intersample_peak
            report["certified_true_peak"] = False
        return report


def evaluate_quality(rule: QualityRule, waveform: WaveformReport, *,
                     peak_report: InterpolatedPeakReport | None = None) -> StreamQualityReport:
    if type(rule) is not QualityRule or type(waveform) is not WaveformReport:
        raise SequenceError("expected quality rule and waveform measurement")
    limits = rule.limits
    if limits.maximum_estimated_peak is not None and peak_report is None:
        raise SequenceError("estimated intersample peak report required by quality policy")
    if peak_report is not None and (
        peak_report.sample_rate != waveform.sample_rate
        or peak_report.channels != len(waveform.channels)
        or peak_report.frames != waveform.region.frames
        or any(location.channel != i for i, location in enumerate(peak_report.channel_peaks))
    ):
        raise SequenceError("peak report does not match waveform clock or channels")
    if limits.minimum_correlation is not None and len(waveform.channels) != 2:
        raise SequenceError("stereo correlation policy requires stereo PCM")
    findings = []
    for channel in waveform.channels:
        measures = (("peak", channel.peak, limits.maximum_peak, False),
                    ("rms-low", channel.rms, limits.minimum_rms, True),
                    ("rms-high", channel.rms, limits.maximum_rms, False),
                    ("absolute-dc", abs(channel.dc_mean), limits.maximum_abs_dc, False),
                    ("overrange-fraction", channel.overrange_samples / waveform.region.frames, limits.maximum_overrange_fraction, False),
                    ("rail-fraction", channel.rail_samples / waveform.region.frames, limits.maximum_rail_fraction, False))
        for code, measured, limit, minimum in measures:
            if limit is not None and (measured < limit if minimum else measured > limit):
                findings.append(QualityFinding(code, measured, limit, channel.channel, waveform.region))
        if limits.maximum_estimated_peak is not None:
            measured = peak_report.channel_peaks[channel.channel].amplitude
            if measured > limits.maximum_estimated_peak:
                findings.append(QualityFinding(
                    "estimated-intersample-peak", measured, limits.maximum_estimated_peak,
                    channel.channel, waveform.region,
                ))
    quiet = []
    checked = skipped = 0
    for item in waveform.bins:
        region = FrameRegion(item.start_frame, item.stop_frame)
        if limits.quiet_peak is not None and max(ch.peak for ch in item.channels) <= limits.quiet_peak:
            if quiet and quiet[-1].stop == region.start:
                quiet[-1] = FrameRegion(quiet[-1].start, region.stop)
            else:
                quiet.append(region)
        if limits.minimum_correlation is not None:
            if min(ch.rms for ch in item.channels) < limits.correlation_minimum_rms:
                skipped += 1
            else:
                checked += 1
                correlation = item.stereo.correlation
                if correlation is None:
                    findings.append(QualityFinding("undefined-correlation", None, limits.minimum_correlation, region=region))
                elif correlation < limits.minimum_correlation:
                    findings.append(QualityFinding("stereo-correlation", correlation, limits.minimum_correlation, region=region))
    if limits.maximum_quiet_frames is not None:
        for region in quiet:
            if region.frames > limits.maximum_quiet_frames:
                findings.append(QualityFinding("quiet-span", region.frames, limits.maximum_quiet_frames, region=region))
    return StreamQualityReport(
        rule.node, limits, waveform, tuple(findings), tuple(quiet), checked, skipped,
        None if peak_report is None else peak_report.estimated_peak,
    )


@dataclass(frozen=True, slots=True)
class MixQualityReport:
    recipe_sha256: str
    policy_sha256: str
    streams: tuple[StreamQualityReport, ...]

    @property
    def passed(self) -> bool:
        return all(stream.passed for stream in self.streams)

    def as_dict(self, *, include_bins: bool = False) -> dict:
        report = {"protocol": "sonumio-mix-quality-report-v1", "recipe_sha256": self.recipe_sha256,
                  "policy_sha256": self.policy_sha256, "passed": self.passed,
                  "streams": [stream.as_dict(include_bins=include_bins) for stream in self.streams],
                  "stage": "post-fader-pre-encoding", "true_peak_measured": False,
                  "loudness_lufs_measured": False, "perceptual_quality_verified": False}
        if any(s.estimated_intersample_peak is not None for s in self.streams):
            report["finite_sinc_peak_estimate_measured"] = True
        return report

    @property
    def sha256(self) -> str:
        return sha256(_json(self.as_dict(include_bins=True))).hexdigest()


def update_peak_meter(meter: InterpolatedPeakAccumulator, samples, start_frame: int) -> None:
    """Feed region-relative PCM positions to the bounded finite-sinc estimator."""
    for local in range(0, samples.shape[1], MAX_PEAK_PACKET_FRAMES):
        meter.update(FramePacket(
            meter.sample_rate, start_frame + local,
            samples[:, local:local + MAX_PEAK_PACKET_FRAMES],
        ))


def inspect_mix_quality(bundle: VerifiedSampleBundle, recipe: MixRecipe,
                        policy: MixQualityPolicy) -> MixQualityReport:
    if type(bundle) is not VerifiedSampleBundle or type(recipe) is not MixRecipe or type(policy) is not MixQualityPolicy:
        raise SequenceError("expected bundle, recipe and quality policy")
    if (bundle.archive_sha256 != recipe.bundle_sha256 or policy.bundle_sha256 != bundle.archive_sha256
            or policy.recipe_sha256 != recipe.sha256):
        raise AudioIntegrityError("mix quality policy digest guard mismatch")
    if any(rule.node is not None and rule.node not in recipe.options.retain_nodes for rule in policy.rules):
        raise SequenceError("quality policy references unretained node")
    channels = bundle.project.channels
    if channels != 2 and any(rule.limits.minimum_correlation is not None for rule in policy.rules):
        raise SequenceError("stereo correlation policy requires stereo project")
    if policy.bins * len(policy.rules) * channels > MAX_TOTAL_BIN_CHANNELS:
        raise AudioLimitError("quality analysis exceeds bin-channel budget")
    if (policy.bins * 2 + channels * 6) * len(policy.rules) > MAX_QUALITY_FINDINGS:
        raise AudioLimitError("quality analysis exceeds potential finding budget")
    plan = WaveformPlan(recipe.options.region, policy.bins)
    settings = PeakEstimateSettings()
    count = sum(rule.limits.maximum_estimated_peak is not None for rule in policy.rules)
    if count * settings.work(channels, plan.region.frames) > MAX_PEAK_PRODUCTS:
        raise AudioLimitError("combined peak estimation exceeds work budget")
    prepared = PreparedMix(bundle.project, bundle.sources, recipe.graph, recipe.options)
    meters = {rule.node: WaveformAccumulator(bundle.project.sample_rate, channels, plan) for rule in policy.rules}
    peaks = {
        rule.node: InterpolatedPeakAccumulator(
            bundle.project.sample_rate, channels, settings=settings,
            expected_frames=plan.region.frames,
        )
        for rule in policy.rules if rule.limits.maximum_estimated_peak is not None
    }
    for block in prepared.blocks():
        available = {None: block.audio, **dict(block.nodes)}
        for name, meter in meters.items():
            meter.push(block.region.start, available[name])
        for name, meter in peaks.items():
            update_peak_meter(meter, available[name].samples,
                              block.region.start - plan.region.start)
    peak_reports = {name: meter.finish() for name, meter in peaks.items()}
    streams = tuple(evaluate_quality(
        rule, meters[rule.node].finish(), peak_report=peak_reports.get(rule.node),
    ) for rule in policy.rules)
    return MixQualityReport(recipe.sha256, policy.sha256, streams)


@dataclass(frozen=True, slots=True)
class CheckedMixPublication:
    quality: MixQualityReport
    archive: VerifiedMixArchive

    def as_dict(self) -> dict:
        return {"protocol": "sonumio-checked-mix-publication-v1", "quality": self.quality.as_dict(),
                "quality_sha256": self.quality.sha256, "archive": self.archive.summary()}


def publish_checked_mix(path: str | Path, bundle: VerifiedSampleBundle, recipe: MixRecipe,
                        policy: MixQualityPolicy, settings: ExportSettings = ExportSettings(), *,
                        expected_sha256: str | None = None, overwrite: bool = False) -> CheckedMixPublication:
    preflight = preflight_mix_archive(bundle, recipe, settings)
    # The two independent renders must fit a combined budget before either
    # render is executed. A failed gate never creates or replaces a file.
    if preflight["budget"]["work_units"] * 2 > MAX_GRAPH_WORK:
        raise AudioLimitError("quality gate and export exceed combined render work budget")
    quality = inspect_mix_quality(bundle, recipe, policy)
    if not quality.passed:
        raise AudioContractError("mix quality gate failed; inspect quality report before publishing")
    verified = publish_mix_archive(path, bundle, recipe, settings, expected_sha256=expected_sha256, overwrite=overwrite)
    return CheckedMixPublication(quality, verified)
