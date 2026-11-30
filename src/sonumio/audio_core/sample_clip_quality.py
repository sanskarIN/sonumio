"""Numerical pre-encoding quality checks for verified clip renders."""
from __future__ import annotations

from dataclasses import asdict,dataclass
from hashlib import sha256

from .errors import AudioIntegrityError,AudioLimitError
from .sample_asset_identity import _decode,_json,_sha
from .sample_clip_inspection import inspect_waveforms
from .sample_clip_io import VerifiedClipBundle
from .sample_clip_model import ClipRegion
from .sample_clip_render import ClipRenderOptions
from .sample_mix_quality import QualityRule,StreamLimits,StreamQualityReport,evaluate_quality,MAX_QUALITY_FINDINGS
from .sample_preview_waveform import MAX_BINS
from .sample_sequence import SequenceError,_integer
from .sample_sequence_io import _array,_object

FORMAT="sonumio-clip-quality-policy-v1"
MAX_POLICY_BYTES=256*1024
MAX_RULES=17


@dataclass(frozen=True,slots=True)
class ClipQualityPolicy:
    archive_sha256:str
    region:ClipRegion
    bins:int
    rules:tuple[QualityRule,...]
    solo_tracks:tuple[str,...]=()

    def __post_init__(self):
        _sha(self.archive_sha256)
        if type(self.region) is not ClipRegion:
            raise SequenceError("expected clip quality region")
        _integer(self.bins,"quality bins",1,min(MAX_BINS,self.region.frames))
        if (type(self.rules) is not tuple or not 1<=len(self.rules)<=MAX_RULES
                or any(type(r) is not QualityRule for r in self.rules)
                or len({r.node for r in self.rules})!=len(self.rules)):
            raise SequenceError("invalid quality rule table")
        ClipRenderOptions(self.region,solo_tracks=self.solo_tracks)

    def encode(self):
        raw=_json({"format":FORMAT,**asdict(self)})
        if len(raw)>MAX_POLICY_BYTES:
            raise AudioLimitError("clip quality policy exceeds byte budget")
        return raw

    @property
    def sha256(self):
        return sha256(self.encode()).hexdigest()


def parse_quality_policy(data):
    if type(data) is not bytes or not 1<=len(data)<=MAX_POLICY_BYTES:
        raise SequenceError("invalid clip quality policy size")
    obj=_object(_decode(data),{"format","archive_sha256","region","bins","rules"},
                {"solo_tracks"},"clip quality policy")
    if obj["format"]!=FORMAT:
        raise SequenceError("unsupported clip quality policy")
    region=ClipRegion(**_object(obj["region"],{"start","stop"},set(),"clip quality region"))
    rules=[]
    for row in _array(obj["rules"],MAX_RULES,"clip quality rules"):
        row=_object(row,{"node"},{"limits"},"clip quality rule")
        limits=StreamLimits(**_object(row.get("limits",{}),set(),set(StreamLimits.__dataclass_fields__),"stream limits"))
        rules.append(QualityRule(row["node"],limits))
    solo=tuple(_array(obj.get("solo_tracks",[]),32,"quality solo tracks"))
    return ClipQualityPolicy(obj["archive_sha256"],region,obj["bins"],tuple(rules),solo)


@dataclass(frozen=True,slots=True)
class ClipQualityReport:
    policy:ClipQualityPolicy
    streams:tuple[StreamQualityReport,...]

    @property
    def passed(self):
        return all(s.passed for s in self.streams)

    def as_dict(self,*,include_bins=False):
        return {"protocol":"sonumio-clip-quality-report-v1","policy_sha256":self.policy.sha256,
                "passed":self.passed,"streams":[s.as_dict(include_bins=include_bins) for s in self.streams],
                "stage":"post-track/pre-encoding","true_peak_measured":False,
                "loudness_lufs_measured":False,"perceptual_quality_verified":False}


def inspect_clip_quality(bundle,policy,*,block_frames=4096):
    if type(bundle) is not VerifiedClipBundle or type(policy) is not ClipQualityPolicy:
        raise SequenceError("expected verified clip bundle and policy")
    if bundle.archive_sha256!=policy.archive_sha256:
        raise AudioIntegrityError("clip quality source digest mismatch")
    channels=bundle.session.channels
    if channels!=2 and any(r.limits.minimum_correlation is not None for r in policy.rules):
        raise SequenceError("correlation policy requires stereo PCM")
    if (policy.bins*2+channels*6)*len(policy.rules)>MAX_QUALITY_FINDINGS:
        raise AudioLimitError("clip quality finding budget exceeded")
    tracks=tuple(r.node for r in policy.rules if r.node is not None)
    options=ClipRenderOptions(policy.region,block_frames,tracks,policy.solo_tracks)
    waveforms=inspect_waveforms(bundle,options,bins=policy.bins)
    by_name={None:waveforms.master,**dict(waveforms.tracks)}
    return ClipQualityReport(policy,tuple(evaluate_quality(r,by_name[r.node]) for r in policy.rules))
