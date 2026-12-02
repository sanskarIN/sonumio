"""Bounded all-or-nothing SHA-pinned stereo delivery inspection batches."""
from __future__ import annotations

from dataclasses import asdict,dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import stat

from .delivery_audit import _unique_fields,_no_constant
from .delivery_batch import (
    DeliveryBatchItem,_resolve_source,MAX_ITEMS,MAX_AGGREGATE_SOURCE_BYTES,
)
from .errors import AudioContractError,AudioIntegrityError,AudioLimitError
from .stereo_delivery import (
    StereoDeliveryPolicy,VerifiedStereoDelivery,
    inspect_verified_stereo,parse_stereo_policy,
)

FORMAT="sonumio-stereo-verified-batch-v1"
REPORT_FORMAT="sonumio-stereo-verified-batch-report-v1"
MAX_MANIFEST_BYTES=64*1024


@dataclass(frozen=True,slots=True)
class StereoBatchManifest:
    policy:StereoDeliveryPolicy
    sources:tuple[DeliveryBatchItem,...]

    def __post_init__(self):
        if type(self.policy) is not StereoDeliveryPolicy:
            raise AudioContractError("Invalid stereo batch policy")
        if type(self.sources) is not tuple or not 1<=len(self.sources)<=MAX_ITEMS or any(
                type(item) is not DeliveryBatchItem for item in self.sources):
            raise AudioLimitError("Stereo batch requires 1..8 pinned WAV sources")
        labels=[x.label for x in self.sources]
        names=[x.relative_path for x in self.sources]
        if len(set(labels))!=len(labels) or len(set(names))!=len(names):
            raise AudioContractError("Duplicate stereo batch label or WAV path")

    def encode(self)->bytes:
        row={"format":FORMAT,"policy":json.loads(self.policy.encode()),
             "sources":[asdict(item) for item in self.sources]}
        data=json.dumps(row,sort_keys=True,ensure_ascii=True,
                        separators=(",", ":"),allow_nan=False).encode("ascii")
        if len(data)>MAX_MANIFEST_BYTES:
            raise AudioLimitError("Stereo manifest byte budget exceeded")
        return data

    @property
    def sha256(self):return sha256(self.encode()).hexdigest()


def parse_stereo_batch(data:bytes)->StereoBatchManifest:
    if type(data) is not bytes or not 1<=len(data)<=MAX_MANIFEST_BYTES:
        raise AudioLimitError("Invalid bounded stereo manifest")
    try:
        raw=json.loads(data.decode("utf-8"),object_pairs_hook=_unique_fields,
                       parse_constant=_no_constant)
    except AudioContractError:
        raise
    except (UnicodeError,ValueError,RecursionError) as exc:
        raise AudioContractError("Malformed stereo batch JSON") from exc
    if type(raw) is not dict or set(raw)!={"format","policy","sources"}:
        raise AudioContractError("Missing stereo manifest fields")
    if raw["format"]!=FORMAT or type(raw["policy"]) is not dict:
        raise AudioContractError("Unsupported stereo batch format")
    policy_blob=json.dumps(raw["policy"],sort_keys=True,
             ensure_ascii=True,separators=(",", ":"),allow_nan=False).encode("ascii")
    policy=parse_stereo_policy(policy_blob)
    if type(raw["sources"]) is not list or not 1<=len(raw["sources"])<=MAX_ITEMS:
        raise AudioLimitError("Expected 1..8 source rows")
    items=[]
    keys=set(DeliveryBatchItem.__dataclass_fields__)
    for item in raw["sources"]:
        if type(item) is not dict or set(item)!=keys:
            raise AudioContractError("Invalid stereo batch source fields")
        items.append(DeliveryBatchItem(**item))
    return StereoBatchManifest(policy,tuple(items))


def read_stereo_manifest(path:str|Path)->StereoBatchManifest:
    source=Path(path)
    try:
        before=source.lstat()
        if not stat.S_ISREG(before.st_mode):
            raise AudioContractError("Stereo manifest must be ordinary file")
        fd=os.open(source,os.O_RDONLY | getattr(os,"O_BINARY",0) |
                   getattr(os,"O_NOFOLLOW",0))
        with os.fdopen(fd,"rb") as fp:
            after=os.fstat(fp.fileno())
            if not stat.S_ISREG(after.st_mode) or (before.st_dev,before.st_ino)!=(after.st_dev,after.st_ino):
                raise AudioIntegrityError("Stereo manifest replaced during read")
            data=fp.read(MAX_MANIFEST_BYTES+1)
    except (OSError,ValueError) as exc:
        raise AudioContractError("Cannot open ordinary stereo batch manifest") from exc
    return parse_stereo_batch(data)


@dataclass(frozen=True,slots=True)
class StereoBatchResult:
    label:str
    relative_path:str
    stereo:VerifiedStereoDelivery

    @property
    def passed(self):return self.stereo.passed
    def as_dict(self):
        return {"label":self.label,"relative_path":self.relative_path,
                "passed":self.passed,"stereo":self.stereo.as_dict()}


@dataclass(frozen=True,slots=True)
class VerifiedStereoBatch:
    manifest_sha256:str
    policy_sha256:str
    sources:tuple[StereoBatchResult,...]
    protocol:str=REPORT_FORMAT

    @property
    def passed(self):return all(x.passed for x in self.sources)

    def as_dict(self):
        return {"protocol":self.protocol,"manifest_sha256":self.manifest_sha256,
            "policy_sha256":self.policy_sha256,"source_count":len(self.sources),
            "passed":self.passed,"all_sources_verified":True,
            "source_files_modified":False,
            "sources":[item.as_dict() for item in self.sources],
            "perceptual_audio_quality_measured":False,"model_inference":False}

    @property
    def digest(self):
        return sha256(json.dumps(self.as_dict(),sort_keys=True,
                separators=(",", ":"),ensure_ascii=True,
                allow_nan=False).encode("ascii")).hexdigest()


def inspect_stereo_batch(path:str|Path,*,packet_frames:int=8192)->VerifiedStereoBatch:
    if type(packet_frames) is not int or not 1<=packet_frames<=65_536:
        raise AudioContractError("Invalid bounded batch packet size")
    manifest=read_stereo_manifest(path)
    base=Path(path).resolve(strict=True).parent
    files=[]
    total=0
    for item in manifest.sources:
        source=_resolve_source(base,item.relative_path)
        total+=source.lstat().st_size
        if total>MAX_AGGREGATE_SOURCE_BYTES:
            raise AudioLimitError("Stereo batch source bytes exceed budget")
        files.append(source)
    result=[]
    for item,source in zip(manifest.sources,files):
        result.append(StereoBatchResult(item.label,item.relative_path,
            inspect_verified_stereo(source,manifest.policy,packet_frames=packet_frames,
                                    expected_sha256=item.expected_sha256)))
    return VerifiedStereoBatch(manifest.sha256,manifest.policy.sha256,tuple(result))
