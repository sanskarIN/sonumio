"""Compare SHA-pinned WAV exports for numeric frame delay, polarity and gain."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .release_alignment import AlignmentSettings, inspect_verified_release_alignment


def main(argv:list[str]|None=None)->int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("candidate",type=Path)
    parser.add_argument("--baseline-sha256",required=True)
    parser.add_argument("--candidate-sha256",required=True)
    parser.add_argument("--window-frames",type=int,default=4096)
    parser.add_argument("--max-lag-frames",type=int,default=256)
    parser.add_argument("--packet-frames",type=int,default=8192)
    parser.add_argument("--minimum-reference-rms",type=float,default=1.e-5)
    parser.add_argument("--max-absolute-lag-frames",type=int)
    parser.add_argument("--minimum-absolute-correlation",type=float)
    parser.add_argument("--max-window-lag-spread",type=int)
    parser.add_argument("--reject-polarity-inversion",action="store_true")
    parser.add_argument("--fail-on-findings",action="store_true")
    args=parser.parse_args(argv)
    try:
        settings=AlignmentSettings(
            window_frames=args.window_frames,max_lag_frames=args.max_lag_frames,
            packet_frames=args.packet_frames,
            minimum_reference_rms=args.minimum_reference_rms,
            maximum_abs_lag_frames=args.max_absolute_lag_frames,
            minimum_abs_correlation=args.minimum_absolute_correlation,
            maximum_window_lag_spread=args.max_window_lag_spread,
            allow_polarity_inversion=not args.reject_polarity_inversion,
        )
        report=inspect_verified_release_alignment(args.baseline,args.candidate,
            baseline_sha256=args.baseline_sha256,
            candidate_sha256=args.candidate_sha256,settings=settings)
        payload=json.dumps(report.as_dict(),sort_keys=True,allow_nan=False)
    except (OSError,ValueError,TypeError,RuntimeError) as exc:
        print(f"Sonumio verified WAV alignment: {exc}",file=sys.stderr)
        return 2
    print(payload)
    return 1 if args.fail_on_findings and not report.passed else 0


if __name__=="__main__":
    raise SystemExit(main())
