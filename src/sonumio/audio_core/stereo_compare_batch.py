"""Bounded, all-or-nothing batches of SHA-verified stereo release comparisons.

Pair descriptors reuse the existing strict release-comparison path and
SHA checks. At most eight pairs may be inspected and the aggregate size of
all referenced WAVs is checked before any PCM decode. The caller emits
results only after *every* file has passed its independent full-file hash.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import stat

from .delivery_audit import _unique_fields, _no_constant
from .delivery_batch import MAX_ITEMS, MAX_AGGREGATE_SOURCE_BYTES, _resolve_source
from .delivery_compare_batch import ComparisonPair
from .errors import AudioContractError, AudioIntegrityError, AudioLimitError
from .stereo_compare import (
    StereoComparisonPolicy, VerifiedStereoComparison, compare_verified_stereo,
    parse_stereo_comparison_policy,
)

FORMAT = "sonumio-stereo-release-comparison-batch-v1"
REPORT_FORMAT = "sonumio-stereo-release-comparison-batch-report-v1"
MAX_MANIFEST_BYTES = 64 * 1024


@dataclass(frozen=True, slots=True)
class StereoComparisonManifest:
    policy: StereoComparisonPolicy
    pairs: tuple[ComparisonPair, ...]

    def __post_init__(self):
        if type(self.policy) is not StereoComparisonPolicy:
            raise AudioContractError("Expected stereo release comparison policy")
        if type(self.pairs) is not tuple or not 1 <= len(self.pairs) <= MAX_ITEMS or any(
                type(item) is not ComparisonPair for item in self.pairs):
            raise AudioLimitError("Stereo comparison batch requires 1..8 verified pairs")
        labels = tuple(p.label for p in self.pairs)
        if len(set(labels)) != len(labels):
            raise AudioContractError("Duplicate stereo comparison labels")
        bound = {}
        for pair in self.pairs:
            for name, digest in ((pair.baseline_path, pair.baseline_sha256),
                                 (pair.candidate_path, pair.candidate_sha256)):
                if name in bound and bound[name] != digest:
                    raise AudioContractError("WAV path has conflicting declared hash pins")
                bound[name] = digest

    def encode(self) -> bytes:
        payload = json.dumps({
            "format": FORMAT,
            "policy": json.loads(self.policy.encode()),
            "pairs": [asdict(pair) for pair in self.pairs],
        }, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
            allow_nan=False).encode("ascii")
        if len(payload) > MAX_MANIFEST_BYTES:
            raise AudioLimitError("Stereo comparison manifest exceeds byte budget")
        return payload

    @property
    def sha256(self):
        return sha256(self.encode()).hexdigest()


def parse_stereo_comparison_manifest(payload: bytes) -> StereoComparisonManifest:
    if type(payload) is not bytes or not 1 <= len(payload) <= MAX_MANIFEST_BYTES:
        raise AudioLimitError("Invalid bounded stereo comparison manifest bytes")
    try:
        document = json.loads(payload.decode("utf-8"),
                              object_pairs_hook=_unique_fields,
                              parse_constant=_no_constant)
    except AudioContractError:
        raise
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise AudioContractError("Malformed stereo comparison manifest JSON") from exc
    if type(document) is not dict or set(document) != {"format", "policy", "pairs"}:
        raise AudioContractError("Incomplete stereo comparison manifest")
    if document["format"] != FORMAT or type(document["policy"]) is not dict:
        raise AudioContractError("Unknown stereo comparison batch format")
    policy_raw = json.dumps(document["policy"], sort_keys=True,
                            separators=(",", ":"), ensure_ascii=True,
                            allow_nan=False).encode("ascii")
    policy = parse_stereo_comparison_policy(policy_raw)
    raw_pairs = document["pairs"]
    if type(raw_pairs) is not list or not 1 <= len(raw_pairs) <= MAX_ITEMS:
        raise AudioLimitError("Stereo comparison manifest requires 1..8 pairs")
    pairs = []
    required = set(ComparisonPair.__dataclass_fields__)
    for raw in raw_pairs:
        if type(raw) is not dict or set(raw) != required:
            raise AudioContractError("Stereo comparison pair has missing/unknown fields")
        pairs.append(ComparisonPair(**raw))
    return StereoComparisonManifest(policy, tuple(pairs))


def read_stereo_comparison_manifest(path: str | Path) -> StereoComparisonManifest:
    source = Path(path)
    try:
        before = source.lstat()
        if not stat.S_ISREG(before.st_mode):
            raise AudioContractError("Manifest must be an ordinary file")
        fd = os.open(source, os.O_RDONLY | getattr(os, "O_BINARY", 0) |
                     getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(fd, "rb") as reader:
            after = os.fstat(reader.fileno())
            if (not stat.S_ISREG(after.st_mode)
                    or (before.st_dev, before.st_ino) != (after.st_dev, after.st_ino)):
                raise AudioIntegrityError("Manifest replaced between inspection and open")
            raw = reader.read(MAX_MANIFEST_BYTES + 1)
    except (OSError, ValueError) as exc:
        raise AudioContractError("Cannot read ordinary stereo comparison manifest") from exc
    return parse_stereo_comparison_manifest(raw)


@dataclass(frozen=True, slots=True)
class StereoComparisonBatchItem:
    label: str
    comparison: VerifiedStereoComparison

    def as_dict(self):
        return {"label": self.label, "comparison": self.comparison.as_dict(),
                "passed": self.comparison.passed}


@dataclass(frozen=True, slots=True)
class VerifiedStereoComparisonBatch:
    manifest_sha256: str
    policy_sha256: str
    pairs: tuple[StereoComparisonBatchItem, ...]
    protocol: str = REPORT_FORMAT

    @property
    def passed(self):
        return all(item.comparison.passed for item in self.pairs)

    def as_dict(self):
        return {
            "protocol": self.protocol,
            "manifest_sha256": self.manifest_sha256,
            "policy_sha256": self.policy_sha256,
            "pair_count": len(self.pairs),
            "passed": self.passed,
            "pairs": [pair.as_dict() for pair in self.pairs],
            "all_sources_verified": True,
            "media_modified": False,
            "physical_phase_measured": False,
            "perceptual_quality_assessed": False,
            "model_inference": False,
        }

    @property
    def digest(self):
        return sha256(json.dumps(self.as_dict(),sort_keys=True,
            separators=(",", ":"),ensure_ascii=True,
            allow_nan=False).encode("ascii")).hexdigest()


def compare_stereo_batch(manifest_path: str | Path, *,
                         packet_frames: int = 8192) -> VerifiedStereoComparisonBatch:
    if type(packet_frames) is not int or not 1 <= packet_frames <= 65_536:
        raise AudioContractError("Invalid bounded comparison batch packet length")
    source = Path(manifest_path)
    manifest = read_stereo_comparison_manifest(source)
    base = source.resolve(strict=True).parent
    pairs = []
    total_bytes = 0
    for item in manifest.pairs:
        ref = _resolve_source(base, item.baseline_path)
        cand = _resolve_source(base, item.candidate_path)
        total_bytes += ref.lstat().st_size + cand.lstat().st_size
        if total_bytes > MAX_AGGREGATE_SOURCE_BYTES:
            raise AudioLimitError("Comparison batch exceeds aggregate file-size budget")
        pairs.append((ref,cand))
    completed = []
    for item,(ref,cand) in zip(manifest.pairs,pairs):
        result = compare_verified_stereo(
            ref,cand,reference_sha256=item.baseline_sha256,
            candidate_sha256=item.candidate_sha256,
            policy=manifest.policy,packet_frames=packet_frames,
        )
        completed.append(StereoComparisonBatchItem(item.label,result))
    return VerifiedStereoComparisonBatch(manifest.sha256,
                                         manifest.policy.sha256,tuple(completed))
