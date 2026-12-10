"""Local verified-WAV numerical delivery audit with strict JSON policies.

All report output is serialized only after full source authentication. A
failing *numerical* delivery policy produces an inspectable JSON result;
source corruption, malformed policy, unsupported rate or invalid controls
cause exit status 2 with no partial JSON. No WAV file is changed.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import sys

from .delivery_audit import (
    DeliveryAuditOptions, DeliveryPolicy, MAX_POLICY_BYTES,
    inspect_verified_delivery, parse_delivery_policy,
)
from .errors import AudioContractError, AudioIntegrityError
from .interpolated_peak import PeakEstimateSettings

_SHA_RE = re.compile(r"[0-9a-f]{64}\Z")


def read_strict_policy_file(
    path: str | Path, *, expected_sha256: str | None = None,
) -> tuple[DeliveryPolicy, str]:
    """Bounded ordinary-file policy read; raw-byte SHA pin, not canonical JSON."""
    source = Path(path)
    if expected_sha256 is not None and (
        type(expected_sha256) is not str or not _SHA_RE.fullmatch(expected_sha256)
    ):
        raise AudioContractError("Expected strict lowercase policy SHA-256")
    try:
        info = source.lstat()
        if not stat.S_ISREG(info.st_mode):
            raise AudioContractError("Policy must be an ordinary local file")
        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(source, flags)
        with os.fdopen(fd, "rb") as reader:
            opened = os.fstat(reader.fileno())
            if not stat.S_ISREG(opened.st_mode) or (
                opened.st_ino != info.st_ino or opened.st_dev != info.st_dev
            ):
                raise AudioIntegrityError("Policy source changed during open")
            data = reader.read(MAX_POLICY_BYTES + 1)
    except (OSError, ValueError) as exc:
        raise AudioContractError("Cannot inspect ordinary local policy file") from exc
    raw_sha256 = sha256(data).hexdigest()
    if expected_sha256 is not None and raw_sha256 != expected_sha256:
        raise AudioIntegrityError("Delivery policy SHA-256 mismatch")
    return parse_delivery_policy(data), raw_sha256


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Canonical integer PCM WAV")
    parser.add_argument("--policy", type=Path,
                        help="Optional strict v1 JSON numerical-delivery policy")
    parser.add_argument("--expected-policy-sha256",
                        help="Require exact SHA-256 of raw policy JSON bytes")
    parser.add_argument("--expected-sha256",
                        help="Require exact lowercase SHA-256 of complete source WAV")
    parser.add_argument("--packet-frames", type=int, default=8192)
    parser.add_argument("--include-lra", action="store_true",
                        help="Include EBU short-term loudness range; may be required by policy")
    parser.add_argument("--include-estimated-peak", action="store_true",
                        help="Include optional bounded finite-sinc intersample peak estimate")
    parser.add_argument("--peak-factor", type=int, choices=(2, 4, 8), default=4)
    parser.add_argument("--peak-radius", type=int, default=16)
    parser.add_argument("--peak-beta", type=float, default=8.6)
    parser.add_argument("--summary-only", action="store_true",
                        help="Omit LRA per-window records from the JSON summary")
    parser.add_argument("--fail-on-findings", action="store_true",
                        help="Exit 1 when the verified numerical policy does not pass")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.expected_policy_sha256 is not None and args.policy is None:
            raise AudioContractError("Policy SHA pin requires --policy")
        if args.policy is not None:
            policy, raw_policy_sha = read_strict_policy_file(
                args.policy, expected_sha256=args.expected_policy_sha256,
            )
        else:
            policy, raw_policy_sha = DeliveryPolicy(), None
        options = DeliveryAuditOptions(
            include_loudness_range=args.include_lra,
            include_finite_sinc_peak=args.include_estimated_peak,
            packet_frames=args.packet_frames,
            peak_settings=PeakEstimateSettings(
                factor=args.peak_factor, radius=args.peak_radius, beta=args.peak_beta,
            ),
        )
        report = inspect_verified_delivery(
            args.input, policy, options=options,
            expected_sha256=args.expected_sha256,
        )
        document = report.as_dict()
        document["source_path"] = str(args.input)
        document["raw_policy_sha256"] = raw_policy_sha
        document["evidence_sha256"] = report.digest
        if args.summary_only and document["loudness_range"] is not None:
            document["loudness_range"].pop("windows", None)
        payload = json.dumps(document, ensure_ascii=True, sort_keys=True, allow_nan=False)
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        print("Sonumio delivery audit: " + str(exc), file=sys.stderr)
        return 2
    print(payload)
    return 1 if args.fail_on_findings and not report.passed else 0


if __name__ == "__main__":
    raise SystemExit(main())
