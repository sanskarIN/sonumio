"""All-or-nothing, SHA-verified multi-pair numerical WAV release comparison."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .delivery_audit import DeliveryAuditOptions
from .delivery_compare_batch import compare_batch


def main(argv: list[str] | None = None) -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("--packet-frames",type=int,default=8192)
    parser.add_argument("--include-lra",action="store_true")
    parser.add_argument("--include-finite-sinc-peak",action="store_true")
    parser.add_argument("--fail-on-findings",action="store_true")
    args=parser.parse_args(argv)
    try:
        opts=DeliveryAuditOptions(packet_frames=args.packet_frames,
             include_loudness_range=args.include_lra,
             include_finite_sinc_peak=args.include_finite_sinc_peak)
        report=compare_batch(args.manifest,options=opts)
        payload=json.dumps(report.as_dict(),sort_keys=True,allow_nan=False)
    except (OSError,ValueError,TypeError,RuntimeError) as exc:
        print(f"Sonumio verified release comparison batch: {exc}",file=sys.stderr)
        return 2
    print(payload)
    return 1 if args.fail_on_findings and not report.passed else 0


if __name__=="__main__":
    raise SystemExit(main())
