"""Local-only per-note MIDI channel isolation and expression export.

Never opens a live MIDI port or configures an external instrument. The
receipts explicitly disclose that the target's pitch-bend range must be set
externally before the generated file can express the intended pitch motion.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .contracts import MidiIntegrityError, MidiWorkstationError, read_regular_file
from .per_note_expression import (
    MAX_EXPRESSION_BYTES, PerNotePlan, decode_per_note_plan,
    encode_per_note_plan, render_per_note_expression,
)
from .publish import PublicationOptions, _distinct, publish_bytes
from .score_io import load_score


def _input(parser):
    parser.add_argument("score", type=Path)
    parser.add_argument("--score-sha256", metavar="SHA256")


def _plan_input(parser):
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--recipe-sha256", metavar="SHA256")


def _publication(parser):
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-output-sha256", metavar="SHA256")
    parser.add_argument("--previous-output-sha256", metavar="SHA256")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--create-parent", action="store_true")


def _settings(args):
    return PublicationOptions(overwrite=args.overwrite,
            create_parent=args.create_parent,
            expected_sha256=args.expected_output_sha256,
            expected_previous_sha256=args.previous_output_sha256)


def make_parser():
    parser = argparse.ArgumentParser(
        prog="sonumio-per-note-expression",
        description="Original symbolic note expression with safe MIDI channel isolation",
    )
    actions = parser.add_subparsers(dest="action", required=True)
    template = actions.add_parser("template", help="Create source-SHA pinned editable recipe")
    _input(template)
    _publication(template)
    template.add_argument("--channels", type=int, nargs="+", default=None)
    template.add_argument("--skip-percussion", action="store_true")
    for command in ("plan", "render"):
        action = actions.add_parser(command,
                  help="Validate and estimate MIDI export" if command == "plan"
                       else "Publish source-verified MIDI export")
        _input(action)
        _plan_input(action)
        if command == "render":
            _publication(action)
    return parser


def _load_plan(args):
    source = load_score(args.score, expected_sha256=args.score_sha256)
    recipe = read_regular_file(args.recipe, limit=MAX_EXPRESSION_BYTES,
                               expected_sha256=args.recipe_sha256)
    _distinct(args.score, args.recipe)
    plan = decode_per_note_plan(recipe.content)
    if plan.score_sha256 != source.score.sha256:
        raise MidiIntegrityError("Per-note recipe is stale relative to current score")
    return source, recipe, plan


def _template(args):
    from .per_note_expression import DEFAULT_CHANNELS
    source = load_score(args.score, expected_sha256=args.score_sha256)
    channels = DEFAULT_CHANNELS if args.channels is None else tuple(args.channels)
    plan = PerNotePlan(source.score.sha256, (), member_channels=channels,
                       skip_percussion=args.skip_percussion)
    raw = encode_per_note_plan(plan)
    publication = publish_bytes(args.output, raw, _settings(args),
                                input_path=args.score, expected_extension=".json")
    return {
        "protocol": "sonumio-per-note-template-cli-v1",
        "score_sha256": source.score.sha256,
        "plan_sha256": plan.sha256,
        "publication": publication.as_dict(),
        "note_expression_entries": 0,
        "external_midi_device_configured": False,
    }


def _plan(args):
    source, recipe, plan = _load_plan(args)
    render = render_per_note_expression(source.score, plan)
    return {
        "protocol": "sonumio-per-note-plan-cli-v1",
        "score_sha256": source.score.sha256,
        "recipe_sha256": recipe.sha256,
        "result_sha256": render.receipt.output_midi_sha256,
        "result_bytes": len(render.encoded),
        "assignment_preview": [a.as_dict() for a in render.assignments[:128]],
        "assignments_omitted_from_preview": max(0, len(render.assignments)-128),
        "receipt": render.receipt.as_dict(),
        "file_published": False,
    }


def _render(args):
    source, recipe, plan = _load_plan(args)
    _distinct(args.recipe, args.output)
    result = render_per_note_expression(source.score, plan)
    published = publish_bytes(args.output, result.encoded, _settings(args),
                              input_path=args.score, expected_extension=".mid")
    if published.output_sha256 != result.receipt.output_midi_sha256:
        raise MidiIntegrityError("Published per-note MIDI differs from planned output")
    return {
        "protocol": "sonumio-per-note-render-cli-v1",
        "score_sha256": source.score.sha256,
        "recipe_sha256": recipe.sha256,
        "receipt": result.receipt.as_dict(),
        "publication": published.as_dict(),
        "source_score_unchanged": True,
    }


_DISPATCH = {"template": _template, "plan": _plan, "render": _render}


def main(argv: list[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    try:
        result = _DISPATCH[args.action](args)
        encoded = json.dumps(result, ensure_ascii=True, sort_keys=True,
                             allow_nan=False)
    except (MidiWorkstationError, OSError, RecursionError, OverflowError) as exc:
        print(f"Sonumio per-note MIDI: {exc}", file=sys.stderr)
        return 2
    print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
