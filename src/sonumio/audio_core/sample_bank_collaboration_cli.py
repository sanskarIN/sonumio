"""Compare or merge sample-bank project declarations without opening audio."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .errors import AudioContractError
from .sample_bank_json_output import add_json_output, finish_json_output
from .sample_bank_collaboration import compare_projects, merge_projects
from .sample_bank_project import encode_project, parse_project
from .sample_bank_sequence import SequenceError
from .sample_bank_sequence_cli import read_plan_bytes
from .sample_bank_sequence_io import canonical_bytes


def _read(path):
    raw, _ = read_plan_bytes(path)
    return parse_project(raw)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    diff = sub.add_parser("diff")
    diff.add_argument("before", type=Path)
    diff.add_argument("after", type=Path)
    merge = sub.add_parser("merge")
    merge.add_argument("base", type=Path)
    merge.add_argument("left", type=Path)
    merge.add_argument("right", type=Path)
    for name in ("base", "left", "right", "result"):
        merge.add_argument(f"--expected-{name}-sha256")
    merge.add_argument("--project-only", action="store_true",
                       help="Emit a merged project only on a clean merge")
    add_json_output(diff)
    add_json_output(merge)
    args = parser.parse_args(argv)
    try:
        status = 0
        if args.command == "diff":
            result = compare_projects(_read(args.before), _read(args.after))
            output = canonical_bytes(result)
        else:
            result = merge_projects(_read(args.base), _read(args.left), _read(args.right),
                                    expected_base_sha256=args.expected_base_sha256,
                                    expected_left_sha256=args.expected_left_sha256,
                                    expected_right_sha256=args.expected_right_sha256,
                                    expected_result_sha256=args.expected_result_sha256)
            if not result.clean:
                status = 3
                if args.project_only:
                    print("sample-bank-merge: conflicts; no project produced", file=sys.stderr)
                    return status
            output = encode_project(result.project) if args.project_only else canonical_bytes(result.report)
        if status == 0:
            inputs = ((args.before, args.after) if args.command == "diff"
                      else (args.base, args.left, args.right))
            output = finish_json_output(args, output, inputs=inputs)
        elif args.output_json is not None:
            print("Merge conflicts; no output document published", file=sys.stderr)
    except (SequenceError, AudioContractError, OSError) as exc:
        print(f"sample-bank-collaboration: {exc}", file=sys.stderr)
        return 2
    print(output.decode("ascii"), end="")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
