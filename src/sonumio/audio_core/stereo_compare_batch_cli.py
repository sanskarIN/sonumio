"""Run all-or-nothing, SHA-pinned stereo release comparisons for up to 8 WAV pairs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .stereo_compare_batch import compare_stereo_batch


def main(argv: list[str] | None = None) -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("--packet-frames",type=int,default=8192)
    parser.add_argument("--fail-on-warnings",action="store_true")
    args=parser.parse_args(argv)
    try:
        receipt=compare_stereo_batch(args.manifest,packet_frames=args.packet_frames)
        payload=json.dumps(receipt.as_dict(),sort_keys=True,allow_nan=False)
    except (OSError,ValueError,TypeError,RuntimeError) as exc:
        print(f"Sonumio stereo comparison batch: {exc}",file=sys.stderr)
        return 2
    print(payload)
    return 1 if args.fail_on_warnings and not receipt.passed else 0


if __name__ == "__main__":
    raise SystemExit(main())
