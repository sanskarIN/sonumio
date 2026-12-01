"""Offline sequence validation CLI: emits compiled event metadata, not audio."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from .sample_sequence import SequenceError, compile_sequence
from .sample_sequence_io import MAX_JSON_BYTES, parse_sequence


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path, help="local sequence JSON file")
    parser.add_argument("--sample-rate", type=int, default=24000)
    parser.add_argument("--tail-frames", type=int, default=0)
    parser.add_argument("--summary", action="store_true", help="omit individual event records")
    args = parser.parse_args(argv)
    try:
        # Bounded read instead of stat + read_bytes, avoiding file-size races.
        with args.plan.open("rb") as stream:
            data = stream.read(MAX_JSON_BYTES + 1)
        result = compile_sequence(parse_sequence(data), args.sample_rate,
                                  tail_frames=args.tail_frames)
        report = {
            "protocol": "sonumio-sample-sequence-compiled-v1",
            "sample_rate": result.sample_rate,
            "frames": result.frames,
            "candidate_count": result.candidate_count,
            "skipped_count": result.skipped_count,
            "event_count": len(result.events),
            "audio_rendered": False,
        }
        if not args.summary:
            report["events"] = [asdict(event) for event in result.events]
        print(json.dumps(report, sort_keys=True, allow_nan=False))
        return 0
    except (OSError, SequenceError) as exc:
        print(f"sequence validation failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
