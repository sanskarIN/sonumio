"""Create a pinned mixer template, inspect, render, or verify a remix."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .errors import AudioContractError
from .sample_bank_json_output import add_json_output, finish_json_output
from .sample_bank_mixer_wav import (
    export_mix_project, inspect_mix_project, load_mix_project,
    template_mix_plan, verify_mix_project_wav,
)
from .sample_bank_project import ExportFormat
from .sample_bank_sequence import SequenceError
from .sample_bank_sequence_io import canonical_bytes


def _pins(args):
    return {
        "expected_plan_bytes_sha256": args.expected_plan_bytes_sha256,
        "expected_plan_sha256": args.expected_plan_sha256,
        "expected_archive_sha256": args.expected_archive_sha256,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    template = commands.add_parser("template")
    template.add_argument("archive", type=Path)
    template.add_argument("--expected-archive-sha256")
    template.add_argument("--bits", type=int, choices=(8, 16, 24, 32))
    template.add_argument("--dither-seed", type=int)
    add_json_output(template)
    for name in ("inspect", "render", "verify"):
        command = commands.add_parser(name)
        command.add_argument("plan", type=Path)
        command.add_argument("archive", type=Path)
        command.add_argument("--expected-plan-bytes-sha256")
        command.add_argument("--expected-plan-sha256")
        command.add_argument("--expected-archive-sha256")
        if name != "inspect":
            command.add_argument("output", type=Path)
            command.add_argument("--expected-output-pcm-sha256")
            command.add_argument("--expected-wav-sha256")
        if name == "render":
            command.add_argument("--overwrite", action="store_true")
            command.add_argument("--create-parent", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "template":
            fmt = None
            if args.bits is not None or args.dither_seed is not None:
                fmt = ExportFormat(args.bits or 16, args.dither_seed)
            output = template_mix_plan(
                args.archive, expected_archive_sha256=args.expected_archive_sha256,
                format=fmt,
            )
            output = finish_json_output(args, output, inputs=(args.archive,))
        elif args.command == "inspect":
            loaded = load_mix_project(args.plan, args.archive, **_pins(args))
            output = canonical_bytes(inspect_mix_project(loaded))
        else:
            kwargs = {
                **_pins(args),
                "expected_output_pcm_sha256": args.expected_output_pcm_sha256,
                "expected_wav_sha256": args.expected_wav_sha256,
            }
            if args.command == "render":
                report = export_mix_project(
                    args.plan, args.archive, args.output, **kwargs,
                    overwrite=args.overwrite, create_parent=args.create_parent,
                )
            else:
                report = verify_mix_project_wav(
                    args.plan, args.archive, args.output, **kwargs,
                )
            output = canonical_bytes(report)
    except (SequenceError, AudioContractError, OSError) as exc:
        print(f"sample-bank-mixer: {exc}", file=sys.stderr)
        return 2
    print(output.decode("utf-8"), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
