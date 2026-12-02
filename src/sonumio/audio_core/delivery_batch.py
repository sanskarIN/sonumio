"""Bounded, all-or-nothing authenticated multi-WAV delivery audit.

A batch manifest names at most eight ordinary local files beneath the
manifest directory. Every file must pass RIFF/PCM integrity verification
before JSON can be published; no partial outputs, staging files, or WAV
writes are produced. Policy failures are distinct from corrupt inputs.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat

from .delivery_audit import (
    DeliveryPolicy, DeliveryAuditOptions, VerifiedDeliveryAudit,
    parse_delivery_policy, inspect_verified_delivery, _unique_fields,
    _no_constant, MAX_POLICY_BYTES,
)
from .errors import AudioContractError, AudioIntegrityError, AudioLimitError

MANIFEST_FORMAT = "sonumio-verified-delivery-batch-v1"
REPORT_FORMAT = "sonumio-verified-delivery-batch-report-v1"
MAX_MANIFEST_BYTES = 64 * 1024
MAX_ITEMS = 8
MAX_AGGREGATE_SOURCE_BYTES = 512 * 1024 * 1024
_LABEL = re.compile(r"[A-Za-z0-9_.-]{1,64}\Z")
_SHA = re.compile(r"[0-9a-f]{64}\Z")


def _clean_relative_name(value: str) -> str:
    """Use portable slash-only relative names, rejecting traversal and URLs."""
    if type(value) is not str or not 1 <= len(value) <= 255:
        raise AudioContractError("Invalid bounded relative WAV path")
    if ("\\" in value or ":" in value or "\x00" in value
            or value.startswith("/") or "//" in value):
        raise AudioContractError("WAV path must be an ordinary relative POSIX path")
    path = PurePosixPath(value)
    if any(part in (".", "..", "") for part in value.split("/")):
        raise AudioContractError("WAV path traversal or ambiguous component")
    if path.is_absolute() or path.suffix.lower() != ".wav":
        raise AudioContractError("Delivery batch accepts relative WAV filenames only")
    return str(path)


@dataclass(frozen=True, slots=True)
class DeliveryBatchItem:
    label: str
    relative_path: str
    expected_sha256: str

    def __post_init__(self) -> None:
        if type(self.label) is not str or not _LABEL.fullmatch(self.label):
            raise AudioContractError("Invalid unique batch item label")
        _clean_relative_name(self.relative_path)
        if type(self.expected_sha256) is not str or not _SHA.fullmatch(self.expected_sha256):
            raise AudioContractError("Missing or invalid pinned WAV SHA-256")


@dataclass(frozen=True, slots=True)
class DeliveryBatchManifest:
    policy: DeliveryPolicy
    sources: tuple[DeliveryBatchItem, ...]

    def __post_init__(self) -> None:
        if type(self.policy) is not DeliveryPolicy:
            raise AudioContractError("Expected strict numerical delivery policy")
        if (type(self.sources) is not tuple or not 1 <= len(self.sources) <= MAX_ITEMS
                or any(type(item) is not DeliveryBatchItem for item in self.sources)):
            raise AudioLimitError("Batch must declare 1..8 pinned WAV sources")
        labels = [item.label for item in self.sources]
        names = [item.relative_path for item in self.sources]
        if len(set(labels)) != len(labels) or len(set(names)) != len(names):
            raise AudioContractError("Duplicate label or relative WAV path")

    @property
    def sha256(self) -> str:
        document = {"format": MANIFEST_FORMAT, "policy": asdict(self.policy),
                    "sources": [asdict(item) for item in self.sources]}
        payload = json.dumps(document, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=True, allow_nan=False).encode("ascii")
        return sha256(payload).hexdigest()


def parse_delivery_batch_manifest(data: bytes) -> DeliveryBatchManifest:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_MANIFEST_BYTES:
        raise AudioLimitError("Invalid delivery batch manifest byte length")
    try:
        obj = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_fields,
                         parse_constant=_no_constant)
    except AudioContractError:
        raise
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise AudioContractError("Malformed delivery batch JSON") from exc
    if type(obj) is not dict or set(obj) != {"format", "policy", "sources"}:
        raise AudioContractError("Batch requires format, policy and sources")
    if obj["format"] != MANIFEST_FORMAT:
        raise AudioContractError("Unsupported delivery batch format")
    if type(obj["policy"]) is not dict:
        raise AudioContractError("Malformed embedded delivery policy")
    policy_data = json.dumps(obj["policy"], ensure_ascii=True, sort_keys=True,
                             separators=(",", ":"), allow_nan=False).encode("ascii")
    if len(policy_data) > MAX_POLICY_BYTES:
        raise AudioLimitError("Embedded delivery policy exceeds byte budget")
    policy = parse_delivery_policy(policy_data)
    if type(obj["sources"]) is not list or not 1 <= len(obj["sources"]) <= MAX_ITEMS:
        raise AudioLimitError("Expected bounded WAV source list")
    items = []
    for row in obj["sources"]:
        if type(row) is not dict or set(row) != {"label", "relative_path", "expected_sha256"}:
            raise AudioContractError("Each WAV source needs label, path and digest")
        items.append(DeliveryBatchItem(**row))
    return DeliveryBatchManifest(policy, tuple(items))


def read_batch_manifest(path: str | Path) -> DeliveryBatchManifest:
    """Read a local ordinary, non-symlink manifest without unbounded allocation."""
    source = Path(path)
    try:
        info = source.lstat()
        if not stat.S_ISREG(info.st_mode):
            raise AudioContractError("Expected ordinary batch manifest file")
        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(source, flags)
        with os.fdopen(descriptor, "rb") as stream:
            opened = os.fstat(stream.fileno())
            if (not stat.S_ISREG(opened.st_mode)
                    or opened.st_ino != info.st_ino or opened.st_dev != info.st_dev):
                raise AudioIntegrityError("Batch manifest changed during open")
            raw = stream.read(MAX_MANIFEST_BYTES+1)
    except (OSError, ValueError) as exc:
        raise AudioContractError("Cannot read ordinary batch manifest") from exc
    return parse_delivery_batch_manifest(raw)


@dataclass(frozen=True, slots=True)
class BatchSourceResult:
    label: str
    relative_path: str
    audit: VerifiedDeliveryAudit

    @property
    def passed(self) -> bool:
        return self.audit.passed

    def as_dict(self) -> dict:
        return {
            "label": self.label,
            "relative_path": self.relative_path,
            "passed": self.passed,
            "audit": self.audit.as_dict(),
        }


@dataclass(frozen=True, slots=True)
class VerifiedDeliveryBatch:
    manifest_sha256: str
    policy_sha256: str
    sources: tuple[BatchSourceResult, ...]
    protocol: str = REPORT_FORMAT

    @property
    def passed(self) -> bool:
        return all(item.passed for item in self.sources)

    def as_dict(self, *, include_details: bool = True) -> dict:
        if type(include_details) is not bool:
            raise AudioContractError("include_details must be boolean")
        return {
            "protocol": self.protocol,
            "manifest_sha256": self.manifest_sha256,
            "policy_sha256": self.policy_sha256,
            "file_count": len(self.sources),
            "passed_count": sum(item.passed for item in self.sources),
            "failed_count": sum(not item.passed for item in self.sources),
            "passed": self.passed,
            "verified_sources": True,
            "source_files_modified": False,
            "items": [item.as_dict() if include_details else {
                "label": item.label, "relative_path": item.relative_path,
                "source_sha256": item.audit.source_sha256,
                "audit_sha256": item.audit.digest, "passed": item.passed,
            } for item in self.sources],
            "broadcast_meter_certified": False,
            "model_inference": False,
        }

    @property
    def digest(self) -> str:
        raw = json.dumps(self.as_dict(), sort_keys=True, ensure_ascii=True,
                         separators=(",", ":"), allow_nan=False)
        return sha256(raw.encode("ascii")).hexdigest()


def _resolve_source(base: Path, relative_path: str) -> Path:
    """Reject traversal, directory symlink escape, and non-ordinary leaf nodes."""
    _clean_relative_name(relative_path)
    target = base.joinpath(*relative_path.split("/"))
    try:
        info = target.lstat()
        if not stat.S_ISREG(info.st_mode):
            raise AudioContractError("Source is not an ordinary local file")
        resolved = target.resolve(strict=True)
        resolved.relative_to(base)
    except (OSError, ValueError) as exc:
        raise AudioContractError("Invalid or missing pinned batch WAV") from exc
    return target


def inspect_delivery_batch(
    manifest_path: str | Path,
    *, options: DeliveryAuditOptions = DeliveryAuditOptions(),
) -> VerifiedDeliveryBatch:
    if type(options) is not DeliveryAuditOptions:
        raise AudioContractError("Expected delivery audit options")
    manifest = read_batch_manifest(manifest_path)
    base = Path(manifest_path).resolve(strict=True).parent
    locations = []
    total_bytes = 0
    for item in manifest.sources:
        wav = _resolve_source(base, item.relative_path)
        size = wav.lstat().st_size
        if size <= 44:
            raise AudioContractError("Empty or header-only source WAV")
        total_bytes += size
        if total_bytes > MAX_AGGREGATE_SOURCE_BYTES:
            raise AudioLimitError("Batch WAV byte budget exceeded")
        locations.append((item, wav))
    # The batch is transactional for stdout: report construction occurs only
    # after every source has fully passed data integrity verification.
    reports = tuple(
        BatchSourceResult(item.label, item.relative_path, inspect_verified_delivery(
            path, manifest.policy, options=options,
            expected_sha256=item.expected_sha256,
        ))
        for item, path in locations
    )
    return VerifiedDeliveryBatch(manifest.sha256, manifest.policy.sha256, reports)
