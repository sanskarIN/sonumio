"""Measured master-fader gain staging with an independent verification pass.

All measurements are unweighted sample-domain RMS and sample peak. This
module neither estimates true peak nor claims broadcast loudness compliance.
A target is subordinate to the sample-peak ceiling, maximum boost and the
master fader's representable range. No dynamics, clipping or limiting is
introduced. The original source-bound recipe remains immutable.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math

import numpy as np

from .errors import AudioIntegrityError, AudioLimitError
from .sample_mix_io import MixRecipe
from .sample_mix_render import PreparedMix, inspect_mix
from .sample_mix_stream import _bound
from .sample_preview_waveform import WaveformAccumulator, WaveformPlan
from .sample_sequence import SequenceError, _number, compile_sequence
from .sample_sequence_bundle import VerifiedSampleBundle
from .sample_sequence_io import _object
from .sample_sequence_preview import FrameRegion
from .sample_sequence_project import _decode, _sha

FORMAT = "sonumio-master-gain-plan-v1"
MAX_GAIN_PLAN_BYTES = 16 * 1024
MAX_GAIN_STAGE_WORK = 600_000_000
# Margin against final float32 quantization and alternative operation order
# in the second pass. Actual measured ceiling remains a strict requirement.
PEAK_MARGIN = 1 - 8 * np.finfo(np.float32).eps


def dbfs(value: float) -> float | None:
    return 20*math.log10(value) if value > 0 else None


@dataclass(frozen=True,slots=True)
class GainStagePolicy:
    expected_recipe_sha256: str
    target_dbfs: float
    target_kind: str = "rms"
    ceiling_dbfs: float = -1.
    max_boost_db: float = 12.
    scope: str = "full"
    require_target: bool = False
    expected_result_sha256: str | None = None

    def __post_init__(self):
        _sha(self.expected_recipe_sha256)
        if self.expected_result_sha256 is not None:
            _sha(self.expected_result_sha256)
        _number(self.target_dbfs,"gain-stage target dBFS",-120,0)
        _number(self.ceiling_dbfs,"sample peak ceiling dBFS",-120,0)
        _number(self.max_boost_db,"maximum gain-stage boost dB",0,36)
        if self.target_kind not in ("rms","peak"):
            raise SequenceError("gain target must be rms or peak")
        if self.scope not in ("full","recipe") or type(self.require_target) is not bool:
            raise SequenceError("invalid gain stage scope or target policy")


def parse_gain_stage(data: bytes) -> GainStagePolicy:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_GAIN_PLAN_BYTES:
        raise AudioLimitError("gain-stage policy exceeds byte budget")
    raw=_object(_decode(data),{"format","expected_recipe_sha256","target_dbfs"},
                {"target_kind","ceiling_dbfs","max_boost_db","scope","require_target","expected_result_sha256"},"gain-stage policy")
    if raw.pop("format")!=FORMAT:
        raise SequenceError("unsupported master gain policy format")
    return GainStagePolicy(**raw)


@dataclass(frozen=True,slots=True)
class LevelSummary:
    region: FrameRegion
    channels: int
    sample_peak: float
    rms: float
    peak_dbfs: float | None
    rms_dbfs: float | None
    crest_db: float | None
    overrange_samples: int
    channel_rms: tuple[float,...]


def _measure(bundle: VerifiedSampleBundle,recipe: MixRecipe,region: FrameRegion) -> LevelSummary:
    options=replace(recipe.options,region=region,retain_nodes=())
    project=bundle.project
    prepared=PreparedMix(project,bundle.sources,recipe.graph,options)
    meter=WaveformAccumulator(project.sample_rate,project.channels,WaveformPlan(region,1))
    for block in prepared.blocks():
        meter.push(block.region.start,block.audio)
    summary=meter.finish().channels
    peak=max(c.peak for c in summary)
    rms=math.sqrt(math.fsum(c.rms**2 for c in summary)/project.channels)
    return LevelSummary(region,project.channels,peak,rms,dbfs(peak),dbfs(rms),
                        dbfs(peak/rms) if rms else None,sum(c.overrange_samples for c in summary),tuple(c.rms for c in summary))


@dataclass(frozen=True,slots=True)
class GainDecision:
    original_gain: float
    proposed_gain: float
    multiplier: float
    desired_multiplier: float | None
    predicted_peak: float
    predicted_rms: float
    limiting_factors: tuple[str,...]
    silent: bool


def decide_gain(levels: LevelSummary,current_gain: float,policy: GainStagePolicy) -> GainDecision:
    """Pure scalar decision. Final eligibility depends on a rendered check."""
    if type(levels) is not LevelSummary or type(policy) is not GainStagePolicy:
        raise SequenceError("expected measured levels and gain-stage policy")
    _number(current_gain,"master gain",0,4)
    if (not math.isfinite(levels.sample_peak) or not math.isfinite(levels.rms)
            or levels.rms<0 or levels.sample_peak<levels.rms*(1-1e-12)):
        raise SequenceError("invalid measured gain-stage levels")
    if levels.sample_peak==0:
        return GainDecision(current_gain,current_gain,1.,None,0.,0.,("silent",),True)
    if current_gain<=0 or levels.rms<=0:
        raise SequenceError("inconsistent nonzero signal and zero master gain")
    target=10**(policy.target_dbfs/20)
    metric=levels.rms if policy.target_kind=="rms" else levels.sample_peak
    desired=target/metric
    ceiling=10**(policy.ceiling_dbfs/20)
    peak_limit=ceiling*float(PEAK_MARGIN)/levels.sample_peak
    bounds={"sample-peak-ceiling":peak_limit,"max-boost":10**(policy.max_boost_db/20),"fader-range":4/current_gain}
    factor=min(desired,*bounds.values())
    proposed=min(4.,current_gain*factor)
    actual=proposed/current_gain
    limiting=tuple(key for key,limit in bounds.items() if limit<desired and math.isclose(limit,factor,rel_tol=1e-12,abs_tol=0.))
    return GainDecision(current_gain,proposed,actual,desired,levels.sample_peak*actual,levels.rms*actual,limiting,False)


@dataclass(frozen=True,slots=True)
class GainStageResult:
    recipe: MixRecipe
    previous_recipe_sha256: str
    policy: GainStagePolicy
    before: LevelSummary
    decision: GainDecision
    after: LevelSummary
    target_error_db: float | None
    target_met: bool
    ceiling_verified: bool
    full_project_verified: bool

    def as_dict(self):
        return {"protocol":"sonumio-master-gain-result-v1","recipe_sha256":self.recipe.sha256,
                "previous_recipe_sha256":self.previous_recipe_sha256,"bundle_sha256":self.recipe.bundle_sha256,
                "policy":asdict(self.policy),"before":asdict(self.before),"decision":asdict(self.decision),
                "after":asdict(self.after),"target_error_db":self.target_error_db,"target_met":self.target_met,
                "sample_peak_ceiling_verified":self.ceiling_verified,"full_project_verified":self.full_project_verified,
                "source_mutated":False,"loudness_lufs_measured":False,"true_peak_measured":False,"limiter_applied":False}


def stage_master_gain(bundle: VerifiedSampleBundle,recipe: MixRecipe,policy: GainStagePolicy) -> GainStageResult:
    _bound(bundle,recipe)
    if type(policy) is not GainStagePolicy:
        raise SequenceError("expected GainStagePolicy")
    if policy.expected_recipe_sha256!=recipe.sha256:
        raise AudioIntegrityError("gain-stage recipe digest mismatch")
    project=bundle.project
    inspect_mix(project,recipe.graph,recipe.options)
    full=compile_sequence(project.sequence,project.sample_rate,tail_frames=project.tail_frames).frames
    region=FrameRegion(0,full) if policy.scope=="full" else recipe.options.region
    opts=replace(recipe.options,region=region,retain_nodes=())
    estimate=inspect_mix(project,recipe.graph,opts)
    if 2*(estimate["budget"]["work_units"]+region.stop*project.channels*len(project.tracks))>MAX_GAIN_STAGE_WORK:
        raise AudioLimitError("two-pass gain staging exceeds aggregate work budget")
    before=_measure(bundle,recipe,region)
    node=next(n for n in recipe.graph.nodes if n.name==recipe.graph.master)
    decision=decide_gain(before,node.gain,policy)
    new_nodes=tuple(replace(n,gain=decision.proposed_gain) if n.name==recipe.graph.master else n for n in recipe.graph.nodes)
    result=replace(recipe,graph=replace(recipe.graph,nodes=new_nodes))
    result.encode()
    if policy.expected_result_sha256 is not None and result.sha256!=policy.expected_result_sha256:
        raise AudioIntegrityError("gain-stage result digest mismatch")
    after=_measure(bundle,result,region)
    verified=after.sample_peak <= 10**(policy.ceiling_dbfs/20)
    if not verified:
        raise AudioIntegrityError("rendered master exceeds requested sample peak ceiling")
    measured=after.rms_dbfs if policy.target_kind=="rms" else after.peak_dbfs
    error=None if measured is None else measured-policy.target_dbfs
    met=error is not None and abs(error)<=.001
    if policy.require_target and not met:
        raise SequenceError("requested master gain target cannot be met within constraints")
    return GainStageResult(result,recipe.sha256,policy,before,decision,after,error,met,verified,region==FrameRegion(0,full))
