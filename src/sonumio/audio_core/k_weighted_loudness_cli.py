"""Authenticated local 48 kHz mono/stereo K-weighted WAV loudness inspection.

Invoke with python -m sonumio.audio_core.k_weighted_loudness_cli.
No file is written; JSON is emitted only after WavPacketReader verifies
the complete source and the expected SHA-256, when supplied.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys

from .errors import AudioContractError, AudioIntegrityError
from .k_weighted_loudness import MAX_PACKET_FRAMES, WeightedLoudnessAccumulator
from .wave_reader import WavPacketReader


@dataclass(frozen=True, slots=True)
class VerifiedLoudnessInspection:
    source_sha256: str
    path: str
    format_bits_per_sample: int
    file_bytes: int
    loudness: dict
    minimum_lkfs: float | None
    maximum_lkfs: float | None
    policy_passed: bool
    protocol: str = "sonumio-verified-k-weighted-loudness-v1"

    def as_dict(self) -> dict:
        return {
            **asdict(self), "source_verified": True,
            "source_modified": False, "broadcast_meter_certified": False,
            "model_inference": False,
        }


def _threshold(value: float | None, name: str) -> float | None:
    if value is None:
        return None
    from math import isfinite
    if type(value) not in (int, float) or not isfinite(value):
        raise AudioContractError(f"{name} must be a finite number")
    if not -120.0 <= value <= 20.0:
        raise AudioContractError(f"{name} must be within -120..20 LKFS")
    return float(value)


def inspect_verified_loudness(
    path: str | Path, *, packet_frames: int = 8192,
    expected_sha256: str | None = None,
    minimum_lkfs: float | None = None,
    maximum_lkfs: float | None = None,
) -> VerifiedLoudnessInspection:
    """Reject incomplete or modified WAVs without emitting any report."""
    if type(packet_frames) is not int or not 1 <= packet_frames <= MAX_PACKET_FRAMES:
        raise AudioContractError("Invalid bounded packet frame size")
    minimum_lkfs = _threshold(minimum_lkfs, "minimum loudness")
    maximum_lkfs = _threshold(maximum_lkfs, "maximum loudness")
    if (minimum_lkfs is not None and maximum_lkfs is not None
            and minimum_lkfs > maximum_lkfs):
        raise AudioContractError("minimum LKFS threshold exceeds maximum")
    with WavPacketReader(path, packet_frames=packet_frames,
                         expected_sha256=expected_sha256) as reader:
        meter = WeightedLoudnessAccumulator(
            reader.info.sample_rate, reader.info.channels,
            expected_frames=reader.info.frames,
        )
        for packet in reader:
            meter.update(packet)
        if reader.state != "verified" or reader.verified_sha256 is None:
            raise AudioIntegrityError("Incomplete authenticated WAV loudness inspection")
        measurement = meter.finish()
        result = measurement.integrated_lkfs
        bounded = (result is not None and
                   (minimum_lkfs is None or result >= minimum_lkfs) and
                   (maximum_lkfs is None or result <= maximum_lkfs))
        policy_passed = bounded if (minimum_lkfs is not None or maximum_lkfs is not None) else True
        return VerifiedLoudnessInspection(
            reader.verified_sha256, str(path), reader.info.bits_per_sample,
            reader.info.file_bytes, measurement.as_dict(),
            minimum_lkfs, maximum_lkfs, policy_passed,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Canonical 48 kHz mono/stereo integer PCM WAV")
    parser.add_argument("--expected-sha256", help="SHA-256 pin of the complete source WAV")
    parser.add_argument("--packet-frames", type=int, default=8192)
    parser.add_argument("--min-lkfs", type=float, help="Minimum accepted integrated LKFS")
    parser.add_argument("--max-lkfs", type=float, help="Maximum accepted integrated LKFS")
    parser.add_argument("--fail-on-warnings", action="store_true",
                        help="Return exit code 1 when an optional loudness policy fails")
    args = parser.parse_args(argv)
    try:
        inspection = inspect_verified_loudness(
            args.input, packet_frames=args.packet_frames,
            expected_sha256=args.expected_sha256,
            minimum_lkfs=args.min_lkfs,
            maximum_lkfs=args.max_lkfs,
        )
        payload = json.dumps(inspection.as_dict(), sort_keys=True, allow_nan=False)
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        print(f"Sonumio verified loudness inspection: {exc}", file=sys.stderr)
        return 2
    print(payload)
    return 1 if args.fail_on_warnings and not inspection.policy_passed else 0


if __name__ == "__main__":
    raise SystemExit(main())
