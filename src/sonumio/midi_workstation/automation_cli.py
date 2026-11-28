"""Standalone source-verified performance automation CLI.

    python -m sonumio.midi_workstation.automation_cli inspect input.mid
    python -m sonumio.midi_workstation.automation_cli extract input.mid --output lanes.json
    python -m sonumio.midi_workstation.automation_cli plan input.mid --recipe lanes.json
    python -m sonumio.midi_workstation.automation_cli apply input.mid --recipe lanes.json --output changed.mid

No network, model inference, background tasks or automatic file overwrite.
All mutating operations go through the existing local atomic publisher.
"""
from __future__ import annotations

import argparse
from hashlib import sha256 as _sha256
import json
from pathlib import Path
import sys

from .automation_extract import AutomationExtractOptions, extract_automation
from .automation_lanes import decode_automation_plan, encode_automation_plan
from .automation_render import apply_automation
from .contracts import (
    MidiFormatError, MidiIntegrityError, MidiWorkstationError,
    read_regular_file,
)
from .publish import PublicationOptions, _distinct, publish_bytes
from .smf import read_smf


def _digest_input(parser):
    parser.add_argument("--expected-source-sha256", metavar="SHA256")


def _recipe(parser):
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--expected-recipe-sha256", metavar="SHA256")


def _output(parser):
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-output-sha256", metavar="SHA256")
    parser.add_argument("--expected-previous-sha256", metavar="SHA256")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--create-parent", action="store_true")


def _publication(args) -> PublicationOptions:
    return PublicationOptions(
        overwrite=args.overwrite,
        create_parent=args.create_parent,
        expected_sha256=args.expected_output_sha256,
        expected_previous_sha256=args.expected_previous_sha256,
    )


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sonumio-midi-automation",
        description="Exact-tick, source-pinned MIDI channel automation",
    )
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("inspect", "extract", "plan", "apply"):
        cmd = sub.add_parser(action)
        cmd.add_argument("source", type=Path)
        _digest_input(cmd)
        if action in ("plan", "apply"):
            _recipe(cmd)
        if action in ("extract", "apply"):
            _output(cmd)
        if action == "extract":
            cmd.add_argument("--channels", type=int, nargs="*", metavar="CH")
            cmd.add_argument("--controllers", type=int, nargs="*", metavar="CC")
            cmd.add_argument("--strict-stateful", action="store_true")
    return parser


def _load_recipe(args):
    source = read_regular_file(args.recipe,
                               expected_sha256=args.expected_recipe_sha256)
    plan = decode_automation_plan(source.content)
    return plan, source


def _inspect(args):
    snapshot = read_smf(args.source, expected_sha256=args.expected_source_sha256)
    plan, report = extract_automation(snapshot)
    return {
        "protocol": "sonumio-midi-automation-inspect-cli-v1",
        "source_sha256": snapshot.sha256,
        "source_bytes": snapshot.raw_bytes,
        "track_count": len(snapshot.midi.tracks),
        "source_event_count": len(snapshot.midi.events),
        "extract": report.as_dict(),
        "lanes": [] if plan is None else [lane.to_json_obj() for lane in plan.lanes],
        "file_published": False,
    }


def _extract(args):
    snapshot = read_smf(args.source, expected_sha256=args.expected_source_sha256)
    channels = None if args.channels is None else tuple(sorted(set(args.channels)))
    controllers = None if args.controllers is None else tuple(sorted(set(args.controllers)))
    options = AutomationExtractOptions(
        channel_filter=channels, controller_filter=controllers,
        skip_reserved_cc=not args.strict_stateful,
    )
    plan, report = extract_automation(snapshot, options)
    if plan is None:
        raise MidiWorkstationError("No supported MIDI controller lanes found")
    raw = encode_automation_plan(plan)
    _distinct(args.source, args.output)
    published = publish_bytes(args.output, raw, _publication(args),
                              input_path=args.source, expected_extension=".json")
    return {"protocol": "sonumio-midi-automation-extract-cli-v1",
            "extract": report.as_dict(),
            "plan_sha256": plan.sha256,
            "publication": published.as_dict()}


def _plan(args):
    snapshot = read_smf(args.source, expected_sha256=args.expected_source_sha256)
    plan, source = _load_recipe(args)
    if args.source.exists() and args.recipe.exists():
        _distinct(args.source, args.recipe)
    result = apply_automation(snapshot, plan)
    return {"protocol": "sonumio-midi-automation-preflight-v1",
            "source_sha256": snapshot.sha256,
            "recipe_sha256": source.sha256,
            "render": result.report.as_dict(),
            "output_bytes": len(result.binary),
            "file_published": False}


def _apply(args):
    snapshot = read_smf(args.source, expected_sha256=args.expected_source_sha256)
    plan, source = _load_recipe(args)
    _distinct(args.source, args.recipe)
    _distinct(args.recipe, args.output)
    result = apply_automation(snapshot, plan)
    published = publish_bytes(args.output, result.binary, _publication(args),
                              input_path=args.source, expected_extension=".mid")
    if published.output_sha256 != result.report.result_sha256:
        raise MidiIntegrityError("Published MIDI differs from rendered automation")
    return {"protocol": "sonumio-midi-automation-apply-cli-v1",
            "source_sha256": snapshot.sha256,
            "recipe_sha256": source.sha256,
            "render": result.report.as_dict(),
            "publication": published.as_dict()}


_ACTIONS = {"inspect": _inspect, "extract": _extract,
            "plan": _plan, "apply": _apply}


def main(argv: list[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    try:
        receipt = _ACTIONS[args.action](args)
        encoded = json.dumps(receipt, ensure_ascii=True, allow_nan=False, sort_keys=True)
    except (MidiWorkstationError, OSError, RecursionError, OverflowError) as exc:
        print(f"Sonumio MIDI automation: {exc}", file=sys.stderr)
        return 2
    print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
