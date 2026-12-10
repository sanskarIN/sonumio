"""Inspect whole-track and final-tail stereo QA from one verified WAV read."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .stereo_band_spectrum import StereoBandPlan, StereoBandLimits
from .stereo_tail_diagnostics import StereoTailPlan
from .stereo_temporal_timeline import StereoTimelinePlan
from .stereo_joint_qa import inspect_verified_stereo_qa


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Canonical 48 kHz stereo integer PCM WAV")
    parser.add_argument("--expected-sha256", help="Optional full-file trusted SHA-256 pin")
    parser.add_argument("--packet-frames", type=int, default=8192)
    parser.add_argument("--whole-fft-frames", type=int, default=1024)
    parser.add_argument("--whole-hop-frames", type=int, default=512)
    parser.add_argument("--whole-include-partial-tail", action="store_true")
    parser.add_argument("--tail-frames", type=int, default=48000)
    parser.add_argument("--tail-fft-frames", type=int, default=1024)
    parser.add_argument("--tail-hop-frames", type=int, default=512)
    parser.add_argument("--temporal-block-frames", type=int, default=256)
    parser.add_argument("--min-whole-mono-retention", type=float)
    parser.add_argument("--min-tail-mono-retention", type=float)
    parser.add_argument("--min-temporal-retention", type=float)
    parser.add_argument("--min-whole-coherence", type=float)
    parser.add_argument("--min-tail-coherence", type=float)
    parser.add_argument("--min-whole-band-rms", type=float, default=0.0001)
    parser.add_argument("--min-tail-band-rms", type=float, default=0.0001)
    parser.add_argument("--min-temporal-rms", type=float, default=0.001)
    parser.add_argument("--include-timeline", action="store_true")
    parser.add_argument("--timeline-window-frames", type=int)
    parser.add_argument("--min-timeline-retention", type=float)
    parser.add_argument("--min-timeline-rms", type=float)
    parser.add_argument("--fail-on-warnings", action="store_true")
    args = parser.parse_args(argv)
    try:
        if not args.include_timeline and (
            args.timeline_window_frames is not None or
            args.min_timeline_retention is not None or
            args.min_timeline_rms is not None
        ):
            raise ValueError("Timeline numerical options require --include-timeline")
        result = inspect_verified_stereo_qa(
            args.input,
            expected_sha256=args.expected_sha256,
            packet_frames=args.packet_frames,
            whole_plan=StereoBandPlan(
                fft_frames=args.whole_fft_frames,
                hop_frames=args.whole_hop_frames,
                include_partial_tail=args.whole_include_partial_tail,
            ),
            whole_limits=StereoBandLimits(
                args.min_whole_mono_retention, args.min_whole_coherence,
                args.min_whole_band_rms,
            ),
            tail_plan=StereoTailPlan(
                tail_frames=args.tail_frames,
                spectrum=StereoBandPlan(
                    fft_frames=args.tail_fft_frames,
                    hop_frames=args.tail_hop_frames,
                    include_partial_tail=True,
                ),
                temporal_block_frames=args.temporal_block_frames,
                minimum_temporal_mono_retention=args.min_temporal_retention,
                minimum_temporal_reference_rms=args.min_temporal_rms,
            ),
            tail_limits=StereoBandLimits(
                args.min_tail_mono_retention, args.min_tail_coherence,
                args.min_tail_band_rms,
            ),
            timeline_plan=(
                StereoTimelinePlan(
                    window_frames=(
                        2048 if args.timeline_window_frames is None
                        else args.timeline_window_frames
                    ),
                    minimum_mono_retention=args.min_timeline_retention,
                    minimum_reference_rms=(
                        0.001 if args.min_timeline_rms is None
                        else args.min_timeline_rms
                    ),
                )
                if args.include_timeline else None
            ),
        )
        payload = json.dumps(result.as_dict(), sort_keys=True, allow_nan=False)
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        print("Sonumio joint stereo QA: " + str(exc), file=sys.stderr)
        return 2
    print(payload)
    return 1 if args.fail_on_warnings and not result.passed else 0


if __name__ == "__main__":
    raise SystemExit(main())
