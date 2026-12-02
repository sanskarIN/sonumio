"""Create or verify a self-contained offline sample-bank ZIP project."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .errors import AudioContractError
from .sample_bank_archive import export_archive, read_archive_file
from .sample_bank_project_cli import parse_bindings
from .sample_bank_sequence import SequenceError
from .sample_bank_sequence_io import canonical_bytes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create", help="Capture sources and replay before atomic publication")
    create.add_argument("project", type=Path)
    create.add_argument("archive", type=Path)
    create.add_argument("--source", action="append", required=True, metavar="ID=PATH")
    create.add_argument("--expected-project-sha256")
    create.add_argument("--overwrite", action="store_true")
    create.add_argument("--create-parent", action="store_true")
    verify = commands.add_parser("verify", help="Verify and replay without extracting files")
    verify.add_argument("archive", type=Path)
    for command in (create, verify):
        command.add_argument("--expected-archive-sha256")
    args = parser.parse_args(argv)
    try:
        if args.command == "create":
            result = export_archive(
                args.project, args.archive, bindings=parse_bindings(args.source),
                expected_project_sha256=args.expected_project_sha256,
                expected_archive_sha256=args.expected_archive_sha256,
                overwrite=args.overwrite, create_parent=args.create_parent,
            )
        else:
            result = read_archive_file(args.archive, expected_sha256=args.expected_archive_sha256)
        output = canonical_bytes(result.as_dict()).decode("ascii")
    except (SequenceError, AudioContractError, OSError) as exc:
        print(f"sample-bank-archive: {exc}", file=sys.stderr)
        return 2
    print(output, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
