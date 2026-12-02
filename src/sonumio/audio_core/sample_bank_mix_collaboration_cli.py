"""Compare mixer plans or merge independently edited plans."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .errors import AudioContractError
from .sample_bank_json_output import add_json_output, finish_json_output
from .sample_bank_mix_collaboration import compare_mix_plans, merge_mix_plans
from .sample_bank_mixer_io import encode_mix_plan, parse_mix_plan
from .sample_bank_sequence import SequenceError
from .sample_bank_sequence_cli import read_plan_bytes
from .sample_bank_sequence_io import canonical_bytes


def _plan(path):
    return parse_mix_plan(read_plan_bytes(path)[0])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    diff = commands.add_parser("diff")
    diff.add_argument("before", type=Path)
    diff.add_argument("after", type=Path)
    merge = commands.add_parser("merge")
    for name in ("base", "left", "right"):
        merge.add_argument(name, type=Path)
        merge.add_argument(f"--expected-{name}-sha256")
    merge.add_argument("--expected-result-sha256")
    merge.add_argument("--receipt", action="store_true")
    add_json_output(diff)
    add_json_output(merge)
    args = parser.parse_args(argv)
    try:
        status = 0
        if args.command == "diff":
            output = canonical_bytes(compare_mix_plans(_plan(args.before), _plan(args.after)))
        else:
            result = merge_mix_plans(
                _plan(args.base), _plan(args.left), _plan(args.right),
                expected_base_sha256=args.expected_base_sha256,
                expected_left_sha256=args.expected_left_sha256,
                expected_right_sha256=args.expected_right_sha256,
                expected_result_sha256=args.expected_result_sha256,
            )
            if result.plan is None:
                output = canonical_bytes(result.receipt)
                status = 3
            else:
                output = canonical_bytes(result.receipt) if args.receipt else encode_mix_plan(result.plan)
        if status == 0:
            inputs = ((args.before, args.after) if args.command == "diff"
                      else (args.base, args.left, args.right))
            output = finish_json_output(args, output, inputs=inputs)
        elif args.output_json is not None:
            print("Merge conflicts; no output document published", file=sys.stderr)
    except (SequenceError, AudioContractError, OSError) as exc:
        print(f"sample-bank-mix-collaboration: {exc}", file=sys.stderr)
        return 2
    print(output.decode("utf-8"), end="")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
