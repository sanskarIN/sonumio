"""Preview transactional sample-bank edits; emit a receipt or canonical project."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .errors import AudioContractError
from .sample_bank_json_output import add_json_output, finish_json_output
from .sample_bank_edit import MAX_EDIT_BYTES, apply_transaction, parse_transaction
from .sample_bank_project import encode_project, parse_project
from .sample_bank_sequence import SequenceError, SequenceLimitError
from .sample_bank_sequence_cli import read_plan_bytes
from .sample_bank_sequence_io import canonical_bytes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("transaction", type=Path)
    parser.add_argument("--expected-project-bytes-sha256")
    parser.add_argument("--expected-transaction-bytes-sha256")
    parser.add_argument("--project-only", action="store_true",
                        help="Emit the edited project instead of its receipt")
    add_json_output(parser)
    args = parser.parse_args(argv)
    try:
        raw, _ = read_plan_bytes(args.project, expected_sha256=args.expected_project_bytes_sha256)
        edits, _ = read_plan_bytes(args.transaction, expected_sha256=args.expected_transaction_bytes_sha256)
        if len(edits) > MAX_EDIT_BYTES:
            raise SequenceLimitError("Transaction exceeds edit byte limit")
        result = apply_transaction(parse_project(raw), parse_transaction(edits))
        output = encode_project(result.project) if args.project_only else canonical_bytes(result.report)
        output = finish_json_output(args, output, inputs=(args.project, args.transaction))
    except (SequenceError, AudioContractError, OSError) as exc:
        print(f"sample-bank-edit: {exc}", file=sys.stderr)
        return 2
    print(output.decode("ascii"), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
