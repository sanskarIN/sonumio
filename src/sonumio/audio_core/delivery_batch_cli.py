"""Batch delivery inspection: verify every pinned WAV before emitting JSON.

Manifest sources must be relative to the manifest directory. A single
corrupt/unverified source prevents any audit result being printed. Numerical
policy findings are instead reported for each authenticated source.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .delivery_audit import DeliveryAuditOptions
from .delivery_batch import inspect_delivery_batch
from .interpolated_peak import PeakEstimateSettings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="Strict v1 JSON manifest with WAV hashes")
    parser.add_argument("--packet-frames", type=int, default=8192)
    parser.add_argument("--include-lra", action="store_true")
    parser.add_argument("--include-estimated-peak", action="store_true")
    parser.add_argument("--peak-factor", type=int, choices=(2, 4, 8), default=4)
    parser.add_argument("--peak-radius", type=int, default=16)
    parser.add_argument("--peak-beta", type=float, default=8.6)
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--fail-on-findings", action="store_true")
    args = parser.parse_args(argv)
    try:
        options = DeliveryAuditOptions(
            include_loudness_range=args.include_lra,
            include_finite_sinc_peak=args.include_estimated_peak,
            packet_frames=args.packet_frames,
            peak_settings=PeakEstimateSettings(
                factor=args.peak_factor, radius=args.peak_radius, beta=args.peak_beta,
            ),
        )
        batch = inspect_delivery_batch(args.manifest, options=options)
        doc = batch.as_dict(include_details=not args.summary_only)
        doc["audit_sha256"] = batch.digest
        output = json.dumps(doc, ensure_ascii=True, sort_keys=True, allow_nan=False)
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        print("Sonumio batch delivery audit: " + str(exc), file=sys.stderr)
        return 2
    print(output)
    return 1 if args.fail_on_findings and not batch.passed else 0


if __name__ == "__main__":
    raise SystemExit(main())
