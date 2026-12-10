"""Prepare a verified sample-bank document from an arrangement and local WAVs."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .errors import AudioContractError
from .sample_bank_json_output import add_json_output, finish_json_output
from .sample_bank_prepare import capture_sources, parse_capture_slots, prepare_bank_file
from .sample_bank_project import ExportFormat
from .sample_bank_project_cli import parse_bindings
from .sample_bank_sequence import SequenceError
from .sample_bank_sequence_io import canonical_bytes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arrangement", type=Path)
    parser.add_argument("--source", action="append", required=True, metavar="ID=PATH")
    parser.add_argument("--slice", action="append", required=True,
                        metavar="ID:START:STOP[:LABEL]")
    parser.add_argument("--gain", action="append", default=[], metavar="ID=GAIN")
    parser.add_argument("--expected-source", action="append", default=[], metavar="ID=SHA256")
    parser.add_argument("--expected-arrangement-sha256")
    parser.add_argument("--bits", type=int, choices=(8, 16, 24, 32), default=16)
    parser.add_argument("--dither-seed", type=int)
    parser.add_argument("--packet-frames", type=int, default=8192)
    parser.add_argument("--receipt", action="store_true")
    add_json_output(parser)
    args = parser.parse_args(argv)
    try:
        sources = capture_sources(parse_bindings(args.source), gains=args.gain,
                                  pins=args.expected_source)
        result = prepare_bank_file(
            args.arrangement, sources, parse_capture_slots(args.slice),
            expected_arrangement_sha256=args.expected_arrangement_sha256,
            format=ExportFormat(args.bits, args.dither_seed), packet_frames=args.packet_frames,
        )
        output = canonical_bytes(result.receipt()) if args.receipt else result.document
        output = finish_json_output(args, output,
                                    inputs=(args.arrangement, *(source.path for source in sources)))
    except (SequenceError, AudioContractError, OSError) as exc:
        print(f"sample-bank-prepare: {exc}", file=sys.stderr)
        return 2
    print(output.decode("ascii"), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
