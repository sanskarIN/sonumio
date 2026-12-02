"""Bounded all-or-nothing comparison of multiple SHA-pinned release WAV pairs.

Every original and candidate file must pass independent, full-file SHA checks.
Only after all pairs are verified may a complete JSON receipt be emitted.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import stat

from .delivery_audit import DeliveryAuditOptions, _unique_fields, _no_constant
from .delivery_batch import (
    _clean_relative_name, MAX_ITEMS, MAX_AGGREGATE_SOURCE_BYTES,
    _LABEL, _SHA,
)
from .delivery_compare import (
    ComparisonPolicy, VerifiedDeliveryComparison, COMPARISON_FORMAT,
    compare_verified_audio, parse_comparison_policy,
)
from .errors import AudioContractError, AudioIntegrityError, AudioLimitError

FORMAT="sonumio-verified-release-comparison-batch-v1"
REPORT_FORMAT="sonumio-verified-release-comparison-batch-report-v1"
MAX_MANIFEST_BYTES=64*1024


@dataclass(frozen=True,slots=True)
class ComparisonPair:
    label: str
    baseline_path: str
    baseline_sha256: str
    candidate_path: str
    candidate_sha256: str

    def __post_init__(self):
        if type(self.label) is not str or not _LABEL.fullmatch(self.label):
            raise AudioContractError("Invalid comparison pair label")
        for key in ("baseline_path","candidate_path"):
            _clean_relative_name(getattr(self,key))
        for key in ("baseline_sha256","candidate_sha256"):
            value=getattr(self,key)
            if type(value) is not str or not _SHA.fullmatch(value):
                raise AudioContractError("Comparison requires pinned SHA256 for both sources")


@dataclass(frozen=True,slots=True)
class ComparisonManifest:
    policy: ComparisonPolicy
    pairs: tuple[ComparisonPair,...]

    def __post_init__(self):
        if type(self.policy) is not ComparisonPolicy:
            raise AudioContractError("Expected versioned numerical comparison policy")
        if type(self.pairs) is not tuple or not 1<=len(self.pairs)<=MAX_ITEMS or any(
                type(p) is not ComparisonPair for p in self.pairs):
            raise AudioLimitError("Comparison batch expects 1..8 file pairs")
        labels=[p.label for p in self.pairs]
        if len(set(labels))!=len(labels):
            raise AudioContractError("Duplicate comparison pair label")
        # Repeated same path with conflicting SHA is ambiguous and unsafe.
        digests={}
        for pair in self.pairs:
            for path,expected in ((pair.baseline_path,pair.baseline_sha256),
                                  (pair.candidate_path,pair.candidate_sha256)):
                if path in digests and digests[path]!=expected:
                    raise AudioContractError("A WAV path has conflicting pinned SHA256")
                digests[path]=expected

    def encode(self) -> bytes:
        value={"format":FORMAT,"policy":json.loads(self.policy.encode()),
               "pairs":[asdict(p) for p in self.pairs]}
        raw=json.dumps(value,sort_keys=True,separators=(",", ":"),allow_nan=False,
                       ensure_ascii=True).encode("ascii")
        if len(raw)>MAX_MANIFEST_BYTES:
            raise AudioLimitError("Comparison manifest exceeds byte cap")
        return raw

    @property
    def sha256(self):
        return sha256(self.encode()).hexdigest()


def parse_comparison_manifest(raw: bytes) -> ComparisonManifest:
    if type(raw) is not bytes or not 1<=len(raw)<=MAX_MANIFEST_BYTES:
        raise AudioLimitError("Invalid comparison manifest byte count")
    try:
        value=json.loads(raw.decode("utf-8"),object_pairs_hook=_unique_fields,
                         parse_constant=_no_constant)
    except AudioContractError:
        raise
    except (UnicodeError,ValueError,RecursionError) as exc:
        raise AudioContractError("Invalid comparison manifest JSON") from exc
    if type(value) is not dict or set(value)!={"format","policy","pairs"} or value["format"]!=FORMAT:
        raise AudioContractError("Unsupported comparison manifest schema")
    if type(value["policy"]) is not dict:
        raise AudioContractError("Expected embedded comparison policy object")
    policy_raw=json.dumps(value["policy"],sort_keys=True,separators=(",", ":"),
                          ensure_ascii=True,allow_nan=False).encode("ascii")
    policy=parse_comparison_policy(policy_raw)
    if type(value["pairs"]) is not list or not 1<=len(value["pairs"])<=MAX_ITEMS:
        raise AudioLimitError("Comparison manifest requires 1..8 pairs")
    pairs=[]
    keys=set(ComparisonPair.__dataclass_fields__)
    for item in value["pairs"]:
        if type(item) is not dict or set(item)!=keys:
            raise AudioContractError("Comparison pair schema has missing or extra fields")
        pairs.append(ComparisonPair(**item))
    return ComparisonManifest(policy,tuple(pairs))


def read_comparison_manifest(path: str | Path) -> ComparisonManifest:
    source=Path(path)
    try:
        before=source.lstat()
        if not stat.S_ISREG(before.st_mode):
            raise AudioContractError("Expected regular comparison manifest")
        fd=os.open(source,os.O_RDONLY | getattr(os,"O_BINARY",0) | getattr(os,"O_NOFOLLOW",0))
        with os.fdopen(fd,"rb") as stream:
            after=os.fstat(stream.fileno())
            if not stat.S_ISREG(after.st_mode) or (before.st_ino,before.st_dev)!=(after.st_ino,after.st_dev):
                raise AudioIntegrityError("Comparison manifest replaced during open")
            raw=stream.read(MAX_MANIFEST_BYTES+1)
    except (OSError,ValueError) as exc:
        raise AudioContractError("Cannot read manifest as regular file") from exc
    return parse_comparison_manifest(raw)


@dataclass(frozen=True,slots=True)
class ComparisonBatchItem:
    label: str
    result: VerifiedDeliveryComparison

    def as_dict(self):
        return {"label":self.label,"comparison":self.result.as_dict()}


@dataclass(frozen=True,slots=True)
class VerifiedComparisonBatch:
    manifest_sha256: str
    pairs: tuple[ComparisonBatchItem,...]
    protocol: str = REPORT_FORMAT

    @property
    def passed(self):
        return all(pair.result.passed for pair in self.pairs)

    def as_dict(self):
        return {"protocol":self.protocol,"manifest_sha256":self.manifest_sha256,
                "pair_count":len(self.pairs),"passed":self.passed,
                "pairs":[p.as_dict() for p in self.pairs],
                "all_sources_verified":True,"media_modified":False,
                "perceptual_quality_verified":False}

    @property
    def digest(self):
        return sha256(json.dumps(self.as_dict(),ensure_ascii=True,sort_keys=True,
                                 separators=(",", ":"),allow_nan=False).encode("ascii")).hexdigest()


def compare_batch(manifest_path: str | Path, *,
                  options: DeliveryAuditOptions = DeliveryAuditOptions()) -> VerifiedComparisonBatch:
    if type(options) is not DeliveryAuditOptions:
        raise AudioContractError("Expected delivery audit options")
    source=Path(manifest_path)
    manifest=read_comparison_manifest(source)
    root=source.parent.resolve(strict=True)
    files=[]
    total_bytes=0
    for item in manifest.pairs:
        for name in (item.baseline_path,item.candidate_path):
            # Resolve checks all ancestor symlinks; disallow directory escape.
            file=(root / name).resolve(strict=True)
            if not file.is_relative_to(root):
                raise AudioContractError("WAV path escapes manifest root")
            info=file.lstat()
            if not stat.S_ISREG(info.st_mode):
                raise AudioContractError("WAV path must be a regular file")
            total_bytes+=info.st_size
            files.append(file)
    if total_bytes>MAX_AGGREGATE_SOURCE_BYTES:
        raise AudioLimitError("Comparison batch source bytes exceed budget")
    out=[]
    for index,item in enumerate(manifest.pairs):
        result=compare_verified_audio(files[2*index],files[2*index+1],
            policy=manifest.policy,options=options,
            baseline_sha256=item.baseline_sha256,
            candidate_sha256=item.candidate_sha256)
        out.append(ComparisonBatchItem(item.label,result))
    return VerifiedComparisonBatch(manifest.sha256,tuple(out))
