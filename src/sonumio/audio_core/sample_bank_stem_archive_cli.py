"""Export sample-bank stem ZIPs or inspect/replay independently supplied archives."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .errors import AudioContractError
from .sample_bank_project import load_project
from .sample_bank_project_cli import parse_bindings
from .sample_bank_stem_archive import export_stem_archive, read_stem_archive_file
from .sample_bank_sequence import SequenceError
from .sample_bank_sequence_io import canonical_bytes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create")
    create.add_argument("project", type=Path)
    create.add_argument("archive", type=Path)
    create.add_argument("--source", action="append", required=True, metavar="ID=PATH")
    create.add_argument("--active-only", action="store_true")
    create.add_argument("--overwrite", action="store_true")
    create.add_argument("--create-parent", action="store_true")
    verify = commands.add_parser("verify")
    verify.add_argument("archive", type=Path)
    verify.add_argument("--project", type=Path)
    verify.add_argument("--source", action="append", metavar="ID=PATH")
    for command in (create, verify):
        command.add_argument("--expected-project-sha256")
        command.add_argument("--expected-archive-sha256")
    args = parser.parse_args(argv)
    try:
        if args.command == "create":
            result = export_stem_archive(
                args.project, args.archive, bindings=parse_bindings(args.source),
                expected_project_sha256=args.expected_project_sha256,
                expected_archive_sha256=args.expected_archive_sha256,
                include_silent=not args.active_only, overwrite=args.overwrite,
                create_parent=args.create_parent,
            )
        else:
            loaded = None
            if args.project is not None:
                loaded = load_project(args.project, bindings=parse_bindings(args.source),
                                      expected_sha256=args.expected_project_sha256)
            elif args.source is not None or args.expected_project_sha256 is not None:
                raise SequenceError("Replay bindings require an explicit project file")
            result = read_stem_archive_file(args.archive, expected_sha256=args.expected_archive_sha256,
                                            loaded=loaded)
        output = canonical_bytes(result.as_dict()).decode("ascii")
    except (SequenceError, AudioContractError, OSError) as exc:
        print(f"sample-bank-stem-archive: {exc}", file=sys.stderr)
        return 2
    print(output, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
