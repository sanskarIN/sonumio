"""Inspect, render or independently replay a local pinned sample-bank project."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .errors import AudioContractError
from .sample_bank import BankRenderPins, MAX_BANK_SOURCES
from .sample_bank_project import (
    export_project, inspect_project, load_project, verify_project_wav,
)
from .sample_bank_sequence import SequenceError, identifier
from .sample_bank_sequence_io import canonical_bytes


def parse_bindings(values: list[str]) -> dict[str, Path]:
    if type(values) is not list or not 1 <= len(values) <= MAX_BANK_SOURCES:
        raise SequenceError("Expected one to sixteen source bindings")
    result = {}
    for value in values:
        if type(value) is not str or len(value) > 4096:
            raise SequenceError("Invalid source binding")
        key, sep, path = value.partition("=")
        if not sep or not path or "\x00" in path:
            raise SequenceError("Source binding must be ID=PATH")
        identifier(key, "source binding ID")
        if key in result:
            raise SequenceError("Duplicate source binding")
        result[key] = Path(path)
    return result


def _common(parser):
    parser.add_argument("project", type=Path)
    parser.add_argument("--source", action="append", required=True, metavar="ID=PATH")
    parser.add_argument("--expected-project-sha256")
    parser.add_argument("--expected-bank-sha256")
    parser.add_argument("--expected-arrangement-sha256")
    parser.add_argument("--expected-schedule-sha256")
    parser.add_argument("--packet-frames", type=int, default=8192)


def _output(parser):
    parser.add_argument("output", type=Path)
    parser.add_argument("--expected-output-pcm-sha256")
    parser.add_argument("--expected-wav-sha256")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="Verify source WAVs and compile schedule")
    render = commands.add_parser("render", help="Render and atomically publish a WAV")
    verify = commands.add_parser("verify", help="Re-render and compare an existing WAV")
    for command in (inspect, render, verify):
        _common(command)
    for command in (render, verify):
        _output(command)
    render.add_argument("--overwrite", action="store_true")
    render.add_argument("--create-parent", action="store_true")
    args = parser.parse_args(argv)
    try:
        bindings = parse_bindings(args.source)
        pins = BankRenderPins(bank=args.expected_bank_sha256,
                              arrangement=args.expected_arrangement_sha256,
                              schedule=args.expected_schedule_sha256,
                              output_pcm=getattr(args, "expected_output_pcm_sha256", None))
        options = {"bindings": bindings, "expected_sha256": args.expected_project_sha256,
                   "packet_frames": args.packet_frames}
        if args.command == "inspect":
            result = inspect_project(load_project(args.project, **options), pins=pins)
        elif args.command == "render":
            result = export_project(args.project, args.output, pins=pins,
                                    expected_wav_sha256=args.expected_wav_sha256,
                                    overwrite=args.overwrite, create_parent=args.create_parent,
                                    **options)
        else:
            result = verify_project_wav(args.project, args.output, pins=pins,
                                        expected_wav_sha256=args.expected_wav_sha256, **options)
        encoded = canonical_bytes(result).decode("ascii")
    except (SequenceError, AudioContractError, OSError) as exc:
        print(f"sample-bank-project: {exc}", file=sys.stderr)
        return 2
    print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
