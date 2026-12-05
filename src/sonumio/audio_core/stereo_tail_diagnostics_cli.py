"""Inspect frequency-local stereo cancellation near the end of a verified WAV."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .stereo_band_spectrum import StereoBandLimits, StereoBandPlan
from .stereo_tail_diagnostics import StereoTailPlan, inspect_verified_stereo_tail


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Canonical 48 kHz stereo PCM WAV")
    parser.add_argument("--expected-sha256", help="Optional trusted full-file SHA-256")
    parser.add_argument("--tail-frames", type=int, default=48_000)
    parser.add_argument("--fft-frames", type=int, default=1024)
    parser.add_argument("--hop-frames", type=int, default=512)
    parser.add_argument("--temporal-block-frames", type=int, default=256,
                        help="End-aligned time-domain block size, 64..8192 frames")
    parser.add_argument("--min-temporal-retention", type=float,
                        help="Optional minimum active-block mono-retention fraction")
    parser.add_argument("--min-temporal-rms", type=float, default=0.001,
                        help="Ignore quiet temporal blocks below this reference RMS")
    parser.add_argument("--packet-frames", type=int, default=8192)
    parser.add_argument("--min-mono-retention", type=float)
    parser.add_argument("--min-coherence", type=float)
    parser.add_argument("--min-band-rms", type=float, default=0.0001)
    parser.add_argument(
        "--fail-on-warnings", action="store_true",
        help="Return 1 when the numerical tail-local gates find a problem",
    )
    args = parser.parse_args(argv)
    try:
        report = inspect_verified_stereo_tail(
            args.input, expected_sha256=args.expected_sha256,
            packet_frames=args.packet_frames,
            plan=StereoTailPlan(
                tail_frames=args.tail_frames,
                spectrum=StereoBandPlan(
                    fft_frames=args.fft_frames, hop_frames=args.hop_frames,
                    include_partial_tail=True,
                ),
                temporal_block_frames=args.temporal_block_frames,
                minimum_temporal_mono_retention=args.min_temporal_retention,
                minimum_temporal_reference_rms=args.min_temporal_rms,
            ),
            limits=StereoBandLimits(
                args.min_mono_retention, args.min_coherence, args.min_band_rms,
            ),
        )
        document = json.dumps(report.as_dict(), sort_keys=True, allow_nan=False)
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        print("Sonumio stereo tail inspection: " + str(exc), file=sys.stderr)
        return 2
    print(document)
    return 1 if args.fail_on_warnings and not report.passed else 0


if __name__ == "__main__":
    raise SystemExit(main())
