"""CLI for SHA-verified time-local stereo mono-fold-down diagnostics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .stereo_temporal_timeline import StereoTimelinePlan, inspect_verified_stereo_timeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Canonical 48 kHz stereo PCM WAV")
    parser.add_argument("--expected-sha256", help="Trusted full-file SHA-256 digest")
    windows = parser.add_mutually_exclusive_group()
    windows.add_argument("--window-frames", type=int, default=2048)
    windows.add_argument(
        "--adaptive-window", action="store_true",
        help="Widen the default window when needed to cover the whole file",
    )
    parser.add_argument("--packet-frames", type=int, default=8192)
    parser.add_argument("--min-mono-retention", type=float)
    parser.add_argument("--min-reference-rms", type=float, default=0.001)
    parser.add_argument("--fail-on-warnings", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = inspect_verified_stereo_timeline(
            args.input, expected_sha256=args.expected_sha256,
            packet_frames=args.packet_frames, adaptive_window=args.adaptive_window,
            plan=StereoTimelinePlan(
                window_frames=args.window_frames,
                minimum_mono_retention=args.min_mono_retention,
                minimum_reference_rms=args.min_reference_rms,
            ),
        )
        text = json.dumps(report.as_dict(), sort_keys=True, allow_nan=False)
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        print("Sonumio stereo timeline: " + str(exc), file=sys.stderr)
        return 2
    print(text)
    return 1 if args.fail_on_warnings and not report.passed else 0


if __name__ == "__main__":
    raise SystemExit(main())
