"""Inspect, publish or independently verify a batch of alternate mixes."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .errors import AudioContractError
from .sample_bank_mix_batch import inspect_mix_batch
from .sample_bank_mix_batch_archive import (
    export_mix_batch_archive, load_mix_batch, read_mix_batch_archive,
)
from .sample_bank_stem_archive import read_stem_archive_file
from .sample_bank_sequence import SequenceError
from .sample_bank_sequence_io import canonical_bytes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("inspect", "create", "verify"):
        command = commands.add_parser(name)
        if name != "verify":
            command.add_argument("batch", type=Path)
            command.add_argument("--expected-batch-bytes-sha256")
            command.add_argument("--expected-batch-sha256")
        command.add_argument("stems", type=Path)
        if name != "inspect":
            command.add_argument("archive", type=Path)
            command.add_argument("--expected-archive-sha256")
        if name == "create":
            command.add_argument("--overwrite", action="store_true")
            command.add_argument("--create-parent", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "inspect":
            batch = load_mix_batch(
                args.batch, expected_bytes_sha256=args.expected_batch_bytes_sha256,
                expected_batch_sha256=args.expected_batch_sha256,
            )
            stems = read_stem_archive_file(args.stems, expected_sha256=batch.base.archive_sha256)
            output = inspect_mix_batch(batch, stems)
        elif args.command == "create":
            output = export_mix_batch_archive(
                args.batch, args.stems, args.archive,
                expected_batch_bytes_sha256=args.expected_batch_bytes_sha256,
                expected_batch_sha256=args.expected_batch_sha256,
                expected_archive_sha256=args.expected_archive_sha256,
                overwrite=args.overwrite, create_parent=args.create_parent,
            ).as_dict()
        else:
            output = read_mix_batch_archive(
                args.archive, args.stems, expected_sha256=args.expected_archive_sha256,
            ).as_dict()
    except (SequenceError, AudioContractError, OSError) as exc:
        print(f"sample-bank-mix-batch: {exc}", file=sys.stderr)
        return 2
    print(canonical_bytes(output).decode("utf-8"), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
