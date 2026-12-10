"""SHA-verified stereo fold-down and correlation acceptance gates.

Delegates PCM moments to Sonumio's first-party streaming
channel_relationships implementation. No waveform output is written and no
metric is interpreted as proof of an audible or perceptual defect.
"""
from __future__ import annotations

from dataclasses import asdict,dataclass
from hashlib import sha256
import json
import math
from pathlib import Path

from .channel_relationships import (
    StreamingChannelRelationshipAccumulator,ChannelRelationshipReport,
)
from .delivery_audit import _optional_float,_unique_fields,_no_constant
from .errors import AudioContractError,AudioIntegrityError,AudioLimitError
from .wave_reader import WavPacketReader

POLICY_FORMAT="sonumio-stereo-numerical-delivery-policy-v1"
REPORT_FORMAT="sonumio-verified-stereo-numerical-delivery-v1"
MAX_POLICY_BYTES=16*1024
MAX_DURATION_SECONDS=120
MAX_PACKET_FRAMES=65_536


@dataclass(frozen=True,slots=True)
class StereoDeliveryPolicy:
    minimum_centered_correlation:float|None=None
    minimum_equal_mix_retention:float|None=None
    maximum_channel_imbalance_db:float|None=None
    maximum_dc_difference:float|None=None
    minimum_channel_rms:float|None=None

    def __post_init__(self):
        _optional_float(self.minimum_centered_correlation,"minimum correlation",-1.,1.)
        _optional_float(self.minimum_equal_mix_retention,"minimum mono retention",0.,1.)
        _optional_float(self.maximum_channel_imbalance_db,"maximum channel imbalance",0.,120.)
        _optional_float(self.maximum_dc_difference,"maximum DC difference",0.,2.)
        _optional_float(self.minimum_channel_rms,"minimum channel RMS",0.,10.)

    def encode(self)->bytes:
        data=json.dumps({"format":POLICY_FORMAT,"limits":asdict(self)},
            sort_keys=True,ensure_ascii=True,separators=(",", ":"),allow_nan=False).encode("ascii")
        if len(data)>MAX_POLICY_BYTES:
            raise AudioLimitError("Stereo quality policy exceeds byte cap")
        return data

    @property
    def sha256(self):return sha256(self.encode()).hexdigest()


def parse_stereo_policy(data:bytes)->StereoDeliveryPolicy:
    if type(data) is not bytes or not 1<=len(data)<=MAX_POLICY_BYTES:
        raise AudioLimitError("Invalid bounded stereo policy size")
    try:
        value=json.loads(data.decode("utf-8"),object_pairs_hook=_unique_fields,
                         parse_constant=_no_constant)
    except AudioContractError:
        raise
    except (UnicodeError,ValueError,RecursionError) as exc:
        raise AudioContractError("Invalid stereo policy JSON") from exc
    if type(value) is not dict or set(value)!={"format","limits"}:
        raise AudioContractError("Missing stereo policy format or limits")
    if value["format"]!=POLICY_FORMAT or type(value["limits"]) is not dict:
        raise AudioContractError("Unsupported stereo policy schema")
    if not set(value["limits"])<=set(StereoDeliveryPolicy.__dataclass_fields__):
        raise AudioContractError("Unknown stereo numerical gate")
    return StereoDeliveryPolicy(**value["limits"])


@dataclass(frozen=True,slots=True)
class StereoDeliveryFinding:
    code:str
    measured:float|None
    limit:float
    relation:str
    unit:str

    def as_dict(self):return asdict(self)


@dataclass(frozen=True,slots=True)
class StereoNumericalSummary:
    centered_correlation:float|None
    equal_mix_retention:float|None
    channel_imbalance_db:float|None
    channel_dc_difference:float
    minimum_channel_rms:float
    left_rms:float
    right_rms:float

    def as_dict(self):return asdict(self)


def summarize_stereo(report:ChannelRelationshipReport)->StereoNumericalSummary:
    if type(report) is not ChannelRelationshipReport or report.channels!=2 or len(report.pairs)!=1:
        raise AudioContractError("Expected complete two-channel relationship report")
    if len(report.channel_rms)!=2 or len(report.channel_dc)!=2:
        raise AudioIntegrityError("Stereo meter channel table incomplete")
    left,right=report.channel_rms
    if any(type(x) not in (float,int) or not math.isfinite(x) or x<0 for x in (left,right)):
        raise AudioIntegrityError("Stereo RMS source contains invalid values")
    dc0,dc1=report.channel_dc
    if any(type(x) not in (float,int) or not math.isfinite(x) for x in (dc0,dc1)):
        raise AudioIntegrityError("Invalid stereo DC metrics")
    pair=report.pairs[0]
    correlation=pair.centered_correlation
    retention=pair.equal_mix_retention
    for metric,low,high in ((correlation,-1.,1.),(retention,0.,1.)):
        if metric is not None and (type(metric) not in (int,float) or
                                   not math.isfinite(metric) or not low<=metric<=high):
            raise AudioIntegrityError("Invalid normalized stereo metric")
    if not left or not right:
        imbalance=0. if left==right==0. else None
    else:
        imbalance=20*math.log10(max(left,right)/min(left,right))
    return StereoNumericalSummary(correlation,retention,imbalance,
        abs(dc0-dc1),min(left,right),float(left),float(right))


def evaluate_stereo_policy(policy:StereoDeliveryPolicy,
                           report:ChannelRelationshipReport)->tuple[StereoDeliveryFinding,...]:
    if type(policy) is not StereoDeliveryPolicy:
        raise AudioContractError("Expected strict stereo delivery policy")
    result=summarize_stereo(report)
    checks=(
        ("stereo-correlation-low",result.centered_correlation,
         policy.minimum_centered_correlation,True,"correlation"),
        ("mono-retention-low",result.equal_mix_retention,
         policy.minimum_equal_mix_retention,True,"fraction"),
        ("channel-imbalance-high",result.channel_imbalance_db,
         policy.maximum_channel_imbalance_db,False,"dB"),
        ("dc-channel-difference-high",result.channel_dc_difference,
         policy.maximum_dc_difference,False,"linear"),
        ("channel-rms-low",result.minimum_channel_rms,
         policy.minimum_channel_rms,True,"linear"),
    )
    findings=[]
    for code,measure,limit,minimum,unit in checks:
        if limit is None:continue
        if measure is None or (measure<limit if minimum else measure>limit):
            findings.append(StereoDeliveryFinding(code,measure,limit,
                      "minimum" if minimum else "maximum",unit))
    return tuple(findings)


@dataclass(frozen=True,slots=True)
class VerifiedStereoDelivery:
    source_sha256:str
    sample_rate:int
    channels:int
    frames:int
    policy_sha256:str
    relationships:ChannelRelationshipReport
    numerical:StereoNumericalSummary
    findings:tuple[StereoDeliveryFinding,...]
    protocol:str=REPORT_FORMAT

    @property
    def passed(self):return not self.findings

    def as_dict(self):
        return {"protocol":self.protocol,"source_sha256":self.source_sha256,
                "sample_rate":self.sample_rate,"channels":self.channels,
                "frames":self.frames,"policy_sha256":self.policy_sha256,
                "relationships":self.relationships.as_dict(),
                "numerical":self.numerical.as_dict(),
                "findings":[f.as_dict() for f in self.findings],
                "passed":self.passed,"source_verified":True,
                "media_modified":False,"physical_phase_measured":False,
                "perceptual_quality_assessed":False,"model_inference":False}

    @property
    def digest(self):
        raw=json.dumps(self.as_dict(),sort_keys=True,separators=(",", ":"),
                       ensure_ascii=True,allow_nan=False).encode("ascii")
        return sha256(raw).hexdigest()


def inspect_verified_stereo(path:str|Path,policy:StereoDeliveryPolicy=StereoDeliveryPolicy(),*,
         packet_frames:int=8192,expected_sha256:str|None=None)->VerifiedStereoDelivery:
    if type(policy) is not StereoDeliveryPolicy:
        raise AudioContractError("Expected strict stereo policy")
    if type(packet_frames) is not int or not 1<=packet_frames<=MAX_PACKET_FRAMES:
        raise AudioContractError("Invalid bounded stereo packet size")
    with WavPacketReader(path,packet_frames=packet_frames,
                         expected_sha256=expected_sha256) as reader:
        rate,channels,frames=reader.info.sample_rate,reader.info.channels,reader.info.frames
        if channels!=2:
            raise AudioContractError("Stereo numerical delivery requires two-channel PCM")
        if frames>rate*MAX_DURATION_SECONDS:
            raise AudioLimitError("Stereo QA is limited to 120 seconds")
        meter=StreamingChannelRelationshipAccumulator(rate,channels,expected_frames=frames)
        for packet in reader:
            meter.update(packet)
        if reader.state!="verified" or reader.verified_sha256 is None:
            raise AudioIntegrityError("Stereo source has not been completely authenticated")
        evidence=meter.finalize()
        summary=summarize_stereo(evidence)
        findings=evaluate_stereo_policy(policy,evidence)
        return VerifiedStereoDelivery(reader.verified_sha256,rate,channels,frames,
                                      policy.sha256,evidence,summary,findings)
