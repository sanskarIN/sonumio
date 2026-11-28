"""Verified local HPSS stem export and archive inspection commands.

A single ZIP is used as the transaction boundary: no half-published pair of
WAVs can be mistaken for completed separation. All WAVs are local integer
PCM, and the source file must be a fully verified ordinary regular file.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .errors import AudioContractError, AudioFormatError, AudioIntegrityError, AudioLimitError
from .hpss import HpssSettings
from .hpss_bundle import (
    HpssBundleOptions, MAX_PACKAGE_BYTES, create_hpss_bundle,
    inspect_hpss_bundle, publish_hpss_bundle,
)
from .hashing import strict_sha256


def register_hpss_bundle_commands(sub):
    generate = sub.add_parser(
        "hpss-export", help="Export original harmonic/percussive PCM stems as one verified ZIP"
    )
    generate.add_argument("--source", type=Path, required=True)
    generate.add_argument("--source-sha256")
    generate.add_argument("--output", type=Path, required=True)
    generate.add_argument("--expected-output-sha256")
    generate.add_argument("--n-fft", type=int, default=1024)
    generate.add_argument("--hop-frames", type=int, default=256)
    generate.add_argument("--harmonic-median-frames", type=int, default=17)
    generate.add_argument("--percussive-median-bins", type=int, default=17)
    generate.add_argument("--mask-power", type=float, default=2.)
    generate.add_argument("--margin-harmonic", type=float, default=1.)
    generate.add_argument("--margin-percussive", type=float, default=1.)
    generate.add_argument("--output-bits", type=int, choices=(8,16,24,32), default=16)
    generate.add_argument("--dither-seed", type=int)
    generate.add_argument("--maximum-archive-bytes", type=int, default=MAX_PACKAGE_BYTES)
    generate.add_argument("--packet-frames", type=int, default=8192)
    generate.add_argument("--overwrite", action="store_true")
    generate.add_argument("--create-parent", action="store_true")
    inspect = sub.add_parser(
        "hpss-verify", help="Verify a local HPSS stem ZIP without extracting any files"
    )
    inspect.add_argument("--source", type=Path, required=True)
    inspect.add_argument("--expected-sha256")
    audit = sub.add_parser(
        "hpss-audit", help="Compare verified stems with an independently pinned source WAV"
    )
    audit.add_argument("--source", type=Path, required=True,
                       help="Original decoded PCM WAV")
    audit.add_argument("--source-sha256", help="Exact original source WAV digest")
    audit.add_argument("--archive", type=Path, required=True)
    audit.add_argument("--archive-sha256", help="Exact original HPSS ZIP digest")
    audit.add_argument("--packet-frames", type=int, default=8192)
    return generate, inspect, audit


def _export(args):
    from .room_response_io import ensure_distinct
    from .wave_snapshot import read_verified_pcm
    # Check source identity before expensive spectral work or path creation.
    ensure_distinct(args.source, args.output)
    if args.source_sha256 is not None:
        strict_sha256(args.source_sha256)
    if args.expected_output_sha256 is not None:
        strict_sha256(args.expected_output_sha256)
    if args.output.suffix.lower() != ".zip":
        raise AudioFormatError("HPSS export requires a .zip output")
    settings = HpssSettings(
        n_fft=args.n_fft, hop_frames=args.hop_frames,
        harmonic_median_frames=args.harmonic_median_frames,
        percussive_median_bins=args.percussive_median_bins,
        mask_power=args.mask_power, margin_harmonic=args.margin_harmonic,
        margin_percussive=args.margin_percussive,
    )
    options = HpssBundleOptions(
        hpss=settings, output_bits=args.output_bits, dither_seed=args.dither_seed,
        maximum_archive_bytes=args.maximum_archive_bytes,
    )
    source = read_verified_pcm(
        args.source, expected_sha256=args.source_sha256,
        packet_frames=args.packet_frames,
    )
    raw, receipt = create_hpss_bundle(source.audio, options)
    published = publish_hpss_bundle(
        raw, args.output, expected_sha256=args.expected_output_sha256,
        source_path=args.source, overwrite=args.overwrite,
        create_parent=args.create_parent,
    )
    if receipt.archive_sha256 != published.archive_sha256:
        raise AudioIntegrityError("Published HPSS archive differs from generated digest")
    return {
        "protocol": "sonumio-hpss-export-cli-v1",
        "input_source_sha256": source.sha256,
        "archive": published.as_dict(),
        "external_samples_used": False,
        "trained_model_inference": False,
        "remote_publication": False,
    }


def _verify(args):
    from .asset_archive import _snapshot
    if args.expected_sha256 is not None:
        strict_sha256(args.expected_sha256)
    raw = _snapshot(args.source, MAX_PACKAGE_BYTES)
    receipt = inspect_hpss_bundle(raw, expected_sha256=args.expected_sha256)
    return {
        "protocol": "sonumio-hpss-verify-cli-v1",
        "archive": receipt.as_dict(),
        "files_extracted": 0,
        "model_inference": False,
        "remote_publication": False,
    }


def _audit(args):
    from .asset_archive import _snapshot
    from .wave_snapshot import read_verified_pcm
    from .room_response_io import ensure_distinct
    from .hpss_reconstruction import audit_hpss_reconstruction
    ensure_distinct(args.source, args.archive)
    if args.source_sha256 is not None:
        strict_sha256(args.source_sha256)
    if args.archive_sha256 is not None:
        strict_sha256(args.archive_sha256)
    original = read_verified_pcm(
        args.source, expected_sha256=args.source_sha256,
        packet_frames=args.packet_frames,
    )
    package = _snapshot(args.archive, MAX_PACKAGE_BYTES)
    result = audit_hpss_reconstruction(
        package, original.audio, expected_archive_sha256=args.archive_sha256,
    )
    return {
        "protocol": "sonumio-hpss-audit-cli-v1",
        "input_source_sha256": original.sha256,
        "analysis": result.as_dict(),
        "files_extracted": 0,
        "audio_written": False,
        "trained_model_inference": False,
        "remote_publication": False,
    }


def run_hpss_bundle_command(args) -> int:
    try:
        if args.command == "hpss-export":
            result = _export(args)
        elif args.command == "hpss-verify":
            result = _verify(args)
        elif args.command == "hpss-audit":
            result = _audit(args)
        else:
            raise AudioContractError("Unknown HPSS command")
        output = json.dumps(result, sort_keys=True, allow_nan=False)
    except (AudioContractError, AudioFormatError, AudioIntegrityError, AudioLimitError,
            OSError, ValueError, TypeError, RuntimeError, OverflowError) as exc:
        print(f"Sonumio HPSS: {exc}", file=sys.stderr)
        return 2
    print(output)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    register_hpss_bundle_commands(sub)
    return run_hpss_bundle_command(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
