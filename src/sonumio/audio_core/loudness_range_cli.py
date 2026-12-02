"""Verify canonical 48 kHz WAV and report integrated loudness plus EBU LRA.

Reads the file only once, validates all source bytes before returning JSON,
and never opens an output path or alters input audio. This is a bounded
mono/stereo numerical reference, not certified broadcast compliance.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sys

from .errors import AudioContractError, AudioIntegrityError
from .k_weighted_loudness import MAX_PACKET_FRAMES, WeightedLoudnessAccumulator
from .loudness_range import StreamingLoudnessRangeAccumulator
from .wave_reader import WavPacketReader


@dataclass(frozen=True, slots=True)
class VerifiedRangeInspection:
    path: str
    source_sha256: str
    sample_rate: int
    channels: int
    frames: int
    bits_per_sample: int
    file_bytes: int
    integrated_loudness: dict
    loudness_range: dict
    maximum_loudness_range_lu: float | None
    minimum_integrated_lkfs: float | None
    maximum_integrated_lkfs: float | None
    policy_passed: bool
    protocol: str = "sonumio-verified-48khz-loudness-range-v1"

    def as_dict(self) -> dict:
        return {
            **asdict(self),
            "verified_source": True,
            "source_modified": False,
            "broadcast_meter_certified": False,
            "true_peak_measured": False,
            "model_inference": False,
        }


def _optional_number(value, name, low, high):
    if value is None:
        return None
    if type(value) not in (float, int) or not math.isfinite(value):
        raise AudioContractError(name + " must be finite")
    if not low <= value <= high:
        raise AudioContractError(name + " outside permitted bounds")
    return float(value)


def inspect_verified_loudness_range(
    path: str | Path, *, packet_frames: int = 8192,
    expected_sha256: str | None = None,
    maximum_lra_lu: float | None = None,
    minimum_lkfs: float | None = None,
    maximum_lkfs: float | None = None,
    include_windows: bool = True,
) -> VerifiedRangeInspection:
    """Inspect a verified WAV using one source pass and two bounded meters."""
    if type(packet_frames) is not int or not 1 <= packet_frames <= MAX_PACKET_FRAMES:
        raise AudioContractError("Invalid WAV loudness-range packet length")
    if type(include_windows) is not bool:
        raise AudioContractError("include_windows must be boolean")
    ceiling = _optional_number(maximum_lra_lu, "maximum LRA", 0.0, 120.0)
    low = _optional_number(minimum_lkfs, "minimum integrated LKFS", -120.0, 20.0)
    high = _optional_number(maximum_lkfs, "maximum integrated LKFS", -120.0, 20.0)
    if low is not None and high is not None and low > high:
        raise AudioContractError("minimum integrated loudness exceeds maximum")

    with WavPacketReader(path, packet_frames=packet_frames,
                         expected_sha256=expected_sha256) as reader:
        rate = reader.info.sample_rate
        channels = reader.info.channels
        frames = reader.info.frames
        integrated = WeightedLoudnessAccumulator(
            rate, channels, expected_frames=frames,
        )
        range_meter = StreamingLoudnessRangeAccumulator(
            rate, channels, expected_frames=frames,
        )
        for packet in reader:
            integrated.update(packet)
            range_meter.update(packet)
        if reader.state != "verified" or reader.verified_sha256 is None:
            raise AudioIntegrityError("WAV bytes not authenticated to EOF")
        i = integrated.finish()
        r = range_meter.finish()
        pass_integrated = (
            i.integrated_lkfs is not None and
            (low is None or i.integrated_lkfs >= low) and
            (high is None or i.integrated_lkfs <= high)
        )
        pass_lra = r.range_lu is not None and (
            ceiling is None or r.range_lu <= ceiling
        )
        has_loudness_gate = low is not None or high is not None
        policy_passed = (
            (not has_loudness_gate or pass_integrated) and
            (ceiling is None or pass_lra)
        )
        return VerifiedRangeInspection(
            str(path), reader.verified_sha256, rate, channels, frames,
            reader.info.bits_per_sample, reader.info.file_bytes,
            i.as_dict(), r.as_dict(include_windows=include_windows),
            ceiling, low, high, policy_passed,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--expected-sha256", help="Lowercase SHA-256 digest of entire source WAV")
    parser.add_argument("--packet-frames", type=int, default=8192)
    parser.add_argument("--max-lra-lu", type=float, help="Optional permitted loudness range")
    parser.add_argument("--min-lkfs", type=float, help="Optional minimum integrated loudness")
    parser.add_argument("--max-lkfs", type=float, help="Optional maximum integrated loudness")
    parser.add_argument("--summary-only", action="store_true", help="Omit individual 3-second windows")
    parser.add_argument("--fail-on-warnings", action="store_true",
                        help="Exit 1 after verified JSON when an optional policy fails")
    args = parser.parse_args(argv)
    try:
        report = inspect_verified_loudness_range(
            args.input, packet_frames=args.packet_frames,
            expected_sha256=args.expected_sha256,
            maximum_lra_lu=args.max_lra_lu,
            minimum_lkfs=args.min_lkfs,
            maximum_lkfs=args.max_lkfs,
            include_windows=not args.summary_only,
        )
        payload = json.dumps(report.as_dict(), sort_keys=True, allow_nan=False)
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        print("Sonumio WAV loudness range: " + str(exc), file=sys.stderr)
        return 2
    print(payload)
    return 1 if args.fail_on_warnings and not report.policy_passed else 0


if __name__ == "__main__":
    raise SystemExit(main())
