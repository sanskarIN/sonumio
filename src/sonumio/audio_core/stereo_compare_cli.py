"""Source-authenticated numerical stereo release regression CLI.

Example: sonumio-wav-stereo-compare baseline.wav candidate.wav
    --reference-sha256 HEX --candidate-sha256 HEX
    --policy policy.json --fail-on-warnings
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .stereo_compare import (
    StereoComparisonPolicy, compare_verified_stereo, parse_stereo_comparison_policy,
    MAX_POLICY_BYTES,
)


def _read_regular(path: Path, max_bytes: int) -> bytes:
    import stat
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError("Expected an ordinary local policy file")
    with path.open("rb") as stream:
        payload = stream.read(max_bytes+1)
    if not 0 < len(payload) <= max_bytes:
        raise ValueError("Policy exceeds declared byte bounds")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--reference-sha256", required=True)
    parser.add_argument("--candidate-sha256", required=True)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--packet-frames", type=int, default=8192)
    parser.add_argument("--fail-on-warnings", action="store_true")
    args = parser.parse_args(argv)
    try:
        policy = (parse_stereo_comparison_policy(_read_regular(args.policy,MAX_POLICY_BYTES))
                  if args.policy is not None else StereoComparisonPolicy())
        comparison = compare_verified_stereo(
            args.reference, args.candidate,
            reference_sha256=args.reference_sha256,
            candidate_sha256=args.candidate_sha256,
            policy=policy,packet_frames=args.packet_frames,
        )
        # No partial JSON on integrity errors or malformed reports.
        payload=json.dumps(comparison.as_dict(),sort_keys=True,allow_nan=False)
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        print(f"Sonumio stereo comparison: {exc}",file=sys.stderr)
        return 2
    print(payload)
    return 1 if args.fail_on_warnings and not comparison.passed else 0


if __name__ == "__main__":
    raise SystemExit(main())
