"""Compile tick automation or transactionally edit a mixer plan."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .errors import AudioContractError
from .sample_bank_json_output import add_json_output, finish_json_output
from .sample_bank_mix_automation import compile_tick_automation, parse_tick_automation
from .sample_bank_mix_edit import apply_mix_edit, parse_mix_edit
from .sample_bank_mixer_io import encode_mix_plan, parse_mix_plan, mix_plan_sha256
from .sample_bank_sequence import SequenceError
from .sample_bank_sequence_cli import read_plan_bytes
from .sample_bank_sequence_io import canonical_bytes, validate_digest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("edit", "automation"):
        command = commands.add_parser(name)
        command.add_argument("plan", type=Path)
        command.add_argument("document", type=Path)
        command.add_argument("--expected-plan-bytes-sha256")
        command.add_argument("--expected-document-bytes-sha256")
        command.add_argument("--expected-result-sha256")
        command.add_argument("--receipt", action="store_true")
        add_json_output(command)
        if name == "automation":
            command.add_argument("--overwrite-curves", action="store_true")
    args = parser.parse_args(argv)
    try:
        raw, _ = read_plan_bytes(args.plan, expected_sha256=args.expected_plan_bytes_sha256)
        document, _ = read_plan_bytes(args.document, expected_sha256=args.expected_document_bytes_sha256)
        plan = parse_mix_plan(raw)
        if args.command == "edit":
            result = apply_mix_edit(plan, parse_mix_edit(document),
                                    expected_result_sha256=args.expected_result_sha256)
        else:
            result = compile_tick_automation(plan, parse_tick_automation(document),
                                             overwrite_curves=args.overwrite_curves)
            if args.expected_result_sha256 is not None and (
                mix_plan_sha256(result.plan) != validate_digest(args.expected_result_sha256)
            ):
                raise SequenceError("Compiled automation result SHA-256 mismatch")
        output = canonical_bytes(result.receipt()) if args.receipt else encode_mix_plan(result.plan)
        output = finish_json_output(args, output, inputs=(args.plan, args.document))
    except (SequenceError, AudioContractError, OSError) as exc:
        print(f"sample-bank-mix-edit: {exc}", file=sys.stderr)
        return 2
    print(output.decode("utf-8"), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
