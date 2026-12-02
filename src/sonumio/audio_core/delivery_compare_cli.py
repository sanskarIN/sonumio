"""Compare two SHA-verified original WAVs by explicitly selected numerical gates.

No media writes. Exit 0 when checks pass, 1 on quality regression (optional),
2 on malformed data/changed source. No JSON is printed for integrity failures.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import stat
import sys

from .delivery_audit import DeliveryAuditOptions
from .delivery_compare import (
    ComparisonPolicy, MAX_COMPARISON_POLICY_BYTES,
    compare_verified_audio, parse_comparison_policy,
)
from .errors import AudioContractError, AudioIntegrityError, AudioLimitError


def read_comparison_policy(path: str | Path) -> ComparisonPolicy:
    """Safely read a bounded ordinary file; do not follow symlinks."""
    source = Path(path)
    try:
        before = source.lstat()
        if not stat.S_ISREG(before.st_mode):
            raise AudioContractError("Comparison policy must be ordinary file")
        descriptor = os.open(source, os.O_RDONLY | getattr(os,"O_BINARY",0)
                             | getattr(os,"O_NOFOLLOW",0))
        with os.fdopen(descriptor,"rb") as fp:
            now = os.fstat(fp.fileno())
            if not stat.S_ISREG(now.st_mode) or (now.st_ino,now.st_dev)!=(before.st_ino,before.st_dev):
                raise AudioIntegrityError("Comparison policy replaced during open")
            raw = fp.read(MAX_COMPARISON_POLICY_BYTES+1)
    except (OSError, ValueError) as exc:
        raise AudioContractError("Cannot read comparison policy") from exc
    return parse_comparison_policy(raw)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path,help="Previously approved canonical 48k WAV")
    parser.add_argument("candidate",type=Path,help="New canonical 48k WAV")
    parser.add_argument("--baseline-sha256",required=True,help="Trusted SHA256 of baseline WAV")
    parser.add_argument("--candidate-sha256",required=True,help="Trusted SHA256 of candidate WAV")
    parser.add_argument("--policy",type=Path,help="Optional versioned numerical comparison policy")
    parser.add_argument("--packet-frames",type=int,default=8192)
    parser.add_argument("--include-audits",action="store_true",help="Include complete source reports")
    parser.add_argument("--include-lra",action="store_true")
    parser.add_argument("--include-finite-sinc-peak",action="store_true")
    parser.add_argument("--fail-on-findings",action="store_true",help="Exit 1 when a numerical policy fails")
    args = parser.parse_args(argv)
    try:
        policy=read_comparison_policy(args.policy) if args.policy is not None else ComparisonPolicy()
        options=DeliveryAuditOptions(
            packet_frames=args.packet_frames,
            include_loudness_range=args.include_lra,
            include_finite_sinc_peak=args.include_finite_sinc_peak,
        )
        report=compare_verified_audio(
            args.baseline,args.candidate,policy=policy,options=options,
            baseline_sha256=args.baseline_sha256,candidate_sha256=args.candidate_sha256,
        )
        payload=json.dumps(report.as_dict(include_audits=args.include_audits),
                           sort_keys=True,allow_nan=False)
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        print(f"Sonumio verified WAV comparison: {exc}",file=sys.stderr)
        return 2
    print(payload)
    return 1 if args.fail_on_findings and not report.passed else 0


if __name__=="__main__":
    raise SystemExit(main())
