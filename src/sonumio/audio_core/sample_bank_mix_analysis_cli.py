"""Measure a pinned remix and compare it with the archived decoded master."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .errors import AudioContractError
from .sample_bank_mix_analysis import AnalysisSettings, analyze_mix_project
from .sample_bank_mixer_wav import load_mix_project
from .sample_bank_sequence import SequenceError
from .sample_bank_sequence_io import canonical_bytes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--expected-plan-bytes-sha256")
    parser.add_argument("--expected-plan-sha256")
    parser.add_argument("--expected-archive-sha256")
    parser.add_argument("--window-frames", type=int, default=4096)
    parser.add_argument("--silence-threshold", type=float, default=1e-5)
    parser.add_argument("--peak-limit", type=float, default=1.0)
    parser.add_argument("--no-pairwise", action="store_true")
    args = parser.parse_args(argv)
    try:
        settings = AnalysisSettings(args.window_frames, args.silence_threshold,
                                    args.peak_limit, not args.no_pairwise)
        loaded = load_mix_project(
            args.plan, args.archive,
            expected_plan_bytes_sha256=args.expected_plan_bytes_sha256,
            expected_plan_sha256=args.expected_plan_sha256,
            expected_archive_sha256=args.expected_archive_sha256,
        )
        output = canonical_bytes(analyze_mix_project(loaded, settings))
    except (SequenceError, AudioContractError, OSError) as exc:
        print(f"sample-bank-mix-analysis: {exc}", file=sys.stderr)
        return 2
    print(output.decode("utf-8"), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
