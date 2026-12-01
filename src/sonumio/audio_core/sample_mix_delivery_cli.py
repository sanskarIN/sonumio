"""Local preset, lossless freeze, thaw and delivery-policy commands."""
from __future__ import annotations

import argparse
from pathlib import Path

from .sample_mix_cli import _expect, _options, _output, _settings
from .sample_mix_freeze import (FreezeSelection, publish_freeze, read_freeze,
                                preflight_freeze)
from .sample_mix_io import MAX_MIX_JSON, parse_recipe
from .sample_mix_presets import (MAX_BANK_BYTES, MAX_PRESET_BYTES, PresetBank, apply_presets,
    capture_preset, parse_preset, parse_preset_application, parse_preset_bank)
from .sample_mix_quality import (MAX_POLICY_BYTES, inspect_mix_quality, parse_quality_policy,
                                 publish_checked_mix)
from .sample_mix_thaw import MAX_PLAN_BYTES, parse_thaw_plan, publish_thaw, thaw_mix
from .sample_sequence import SequenceError
from .sample_sequence_bundle import _atomic_publish, _read_local_bytes, read_bundle


def _inputs(args: argparse.Namespace):
    bundle = read_bundle(args.bundle, expected_sha256=args.expected_sha256)
    recipe = parse_recipe(_read_local_bytes(args.recipe, MAX_MIX_JSON))
    return bundle, recipe


def _publish_json(args: argparse.Namespace, raw: bytes, digest: str) -> None:
    _expect(digest, args.expected_output_sha256)
    _atomic_publish(args.output, raw, suffix=".json", overwrite=args.overwrite)


def _capture(args: argparse.Namespace) -> dict:
    from .sample_project_cli import _different_destination
    _different_destination(args.output, [args.bundle, args.recipe])
    bundle, recipe = _inputs(args)
    preset = capture_preset(bundle, recipe, args.node, args.name, include_fader=args.include_fader,
                            description=args.description)
    _publish_json(args, preset.encode(), preset.sha256)
    return {"protocol": "sonumio-mix-preset-capture-v1", "preset": preset.as_object(),
            "sha256": preset.sha256, "source_recipe_sha256": recipe.sha256, "output": str(args.output)}


def _bank(args: argparse.Namespace) -> dict:
    from .sample_project_cli import _different_destination
    _different_destination(args.output, args.presets)
    if not 1 <= len(args.presets) <= 64:
        raise SequenceError("preset bank needs 1 to 64 preset files")
    presets = []
    total = 0
    for path in args.presets:
        raw = _read_local_bytes(path, MAX_PRESET_BYTES)
        total += len(raw)
        if total > MAX_BANK_BYTES:
            raise SequenceError("preset input files exceed aggregate byte budget")
        presets.append(parse_preset(raw))
    bank = PresetBank(tuple(presets))
    _publish_json(args, bank.encode(), bank.sha256)
    return {"protocol": "sonumio-mix-preset-bank-created-v1", "sha256": bank.sha256,
            "presets": [{"name": item.name, "sha256": item.sha256} for item in bank.presets],
            "output": str(args.output)}


def _apply(args: argparse.Namespace) -> dict:
    from .sample_project_cli import _different_destination
    _different_destination(args.output, [args.bundle, args.recipe, args.bank, args.application])
    bundle, recipe = _inputs(args)
    bank = parse_preset_bank(_read_local_bytes(args.bank, MAX_BANK_BYTES))
    application = parse_preset_application(_read_local_bytes(args.application, MAX_PRESET_BYTES))
    result = apply_presets(bundle, recipe, bank, application)
    _publish_json(args, result.encode(), result.sha256)
    return {"protocol": "sonumio-mix-presets-applied-v1", "previous_sha256": recipe.sha256,
            "recipe_sha256": result.sha256, "bank_sha256": bank.sha256,
            "applied_nodes": [item.node for item in application.placements], "output": str(args.output)}


def _selection_values(values: list[str]) -> tuple[FreezeSelection, ...]:
    result = []
    for raw in values:
        if raw.count("=") != 1:
            raise SequenceError("freeze selection must be NAME=NODE or NAME=@master")
        name, node = raw.split("=", 1)
        result.append(FreezeSelection(name, None if node == "@master" else node))
    return tuple(result)


def _freeze(args: argparse.Namespace) -> dict:
    from .sample_project_cli import _different_destination
    if args.estimate_only and (args.output is not None or args.expected_output_sha256 is not None or args.overwrite):
        raise SequenceError("estimate-only cannot publish freeze output")
    if args.output is None and not args.estimate_only:
        raise SequenceError("freeze requires --output or --estimate-only")
    if args.output is not None:
        _different_destination(args.output, [args.bundle, args.recipe])
    bundle, recipe = _inputs(args)
    selections = _selection_values(args.select)
    if args.estimate_only:
        return preflight_freeze(bundle, recipe, selections)
    checked = publish_freeze(args.output, bundle, recipe, selections,
                             expected_sha256=args.expected_output_sha256, overwrite=args.overwrite)
    return {**checked.summary(), "output": str(args.output)}


def _verify_freeze(args: argparse.Namespace) -> dict:
    if args.project is None and args.expected_project_sha256 is not None:
        raise SequenceError("expected project digest requires replay project")
    bundle = read_bundle(args.project, expected_sha256=args.expected_project_sha256) if args.project else None
    return read_freeze(args.archive, expected_sha256=args.expected_sha256, replay_bundle=bundle).summary()


def _thaw(args: argparse.Namespace) -> dict:
    from .sample_project_cli import _different_destination
    if args.estimate_only and (args.output is not None or args.expected_output_sha256 is not None or args.overwrite):
        raise SequenceError("estimate-only cannot publish thaw output")
    if args.output is None and not args.estimate_only:
        raise SequenceError("thaw requires --output or --estimate-only")
    if args.output is not None:
        _different_destination(args.output, [args.archive, args.plan])
    freeze = read_freeze(args.archive, expected_sha256=args.expected_sha256)
    plan = parse_thaw_plan(_read_local_bytes(args.plan, MAX_PLAN_BYTES))
    if args.estimate_only:
        return thaw_mix(freeze, plan).summary()
    result = publish_thaw(args.output, freeze, plan, expected_sha256=args.expected_output_sha256,
                          overwrite=args.overwrite)
    return {**result.summary(), "freeze_sha256": freeze.archive_sha256, "plan_sha256": plan.sha256,
            "playback_verified": True, "output": str(args.output)}


def _quality(args: argparse.Namespace) -> dict:
    bundle, recipe = _inputs(args)
    policy = parse_quality_policy(_read_local_bytes(args.policy, MAX_POLICY_BYTES))
    return inspect_mix_quality(bundle, recipe, policy).as_dict(include_bins=args.include_bins)


def _checked_export(args: argparse.Namespace) -> dict:
    from .sample_project_cli import _different_destination
    _different_destination(args.output, [args.bundle, args.recipe, args.policy])
    bundle, recipe = _inputs(args)
    policy = parse_quality_policy(_read_local_bytes(args.policy, MAX_POLICY_BYTES))
    result = publish_checked_mix(args.output, bundle, recipe, policy, _settings(args),
                                 expected_sha256=args.expected_output_sha256, overwrite=args.overwrite)
    return {**result.as_dict(), "output": str(args.output)}


def _source_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("bundle", type=Path)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("--expected-sha256")


def _optional_output(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--estimate-only", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--expected-output-sha256")
    parser.add_argument("--overwrite", action="store_true")


def add_delivery_commands(commands) -> None:
    capture = commands.add_parser("mix-preset-capture", help="capture a source-neutral insert chain")
    _source_args(capture)
    capture.add_argument("node")
    capture.add_argument("name")
    capture.add_argument("--include-fader", action="store_true")
    capture.add_argument("--description", default="")
    _output(capture)
    capture.set_defaults(handler=_capture)
    bank = commands.add_parser("mix-preset-bank", help="assemble a digest-bound preset library")
    bank.add_argument("presets", type=Path, nargs="+")
    _output(bank)
    bank.set_defaults(handler=_bank)
    apply = commands.add_parser("mix-preset-apply", help="apply bank presets in one validated transaction")
    _source_args(apply)
    apply.add_argument("bank", type=Path)
    apply.add_argument("application", type=Path)
    _output(apply)
    apply.set_defaults(handler=_apply)
    freeze = commands.add_parser("mix-freeze", help="freeze selected streams as exact float32 assets")
    _source_args(freeze)
    freeze.add_argument("--select", action="append", required=True, metavar="NAME=NODE")
    _optional_output(freeze)
    freeze.set_defaults(handler=_freeze)
    verify = commands.add_parser("mix-freeze-verify", help="verify frozen PCM and optionally replay exact mix")
    verify.add_argument("archive", type=Path)
    verify.add_argument("--expected-sha256")
    verify.add_argument("--project", type=Path)
    verify.add_argument("--expected-project-sha256")
    verify.set_defaults(handler=_verify_freeze)
    thaw = commands.add_parser("mix-thaw", help="create an editable sample project from frozen mix assets")
    thaw.add_argument("archive", type=Path)
    thaw.add_argument("plan", type=Path)
    thaw.add_argument("--expected-sha256")
    _optional_output(thaw)
    thaw.set_defaults(handler=_thaw)
    quality = commands.add_parser("mix-quality", help="inspect pre-encoding numerical delivery policy")
    _source_args(quality)
    quality.add_argument("policy", type=Path)
    quality.add_argument("--include-bins", action="store_true")
    quality.set_defaults(handler=_quality)
    checked = commands.add_parser("mix-checked-export", help="publish WAV archive only after quality gate passes")
    _source_args(checked)
    checked.add_argument("policy", type=Path)
    _output(checked)
    _options(checked)
    checked.set_defaults(handler=_checked_export)
    bank_edit = commands.add_parser("mix-preset-bank-edit", help="edit a preset library with per-entry digest guards")
    bank_edit.add_argument("bank", type=Path)
    bank_edit.add_argument("transaction", type=Path)
    bank_edit.add_argument("--donor", type=Path)
    _output(bank_edit)
    bank_edit.set_defaults(handler=_edit_bank)
    compare = commands.add_parser("mix-freeze-compare", help="compare explicitly aligned verified frozen PCM ranges")
    compare.add_argument("before", type=Path)
    compare.add_argument("after", type=Path)
    compare.add_argument("plan", type=Path)
    compare.add_argument("--packet-frames", type=int, default=8192)
    compare.set_defaults(handler=_compare_freeze)


def _edit_bank(args: argparse.Namespace) -> dict:
    from .sample_project_cli import _different_destination
    from .sample_mix_preset_edit import MAX_EDIT_BYTES, edit_bank, parse_bank_edit
    inputs = [args.bank, args.transaction]
    if args.donor is not None:
        inputs.append(args.donor)
    _different_destination(args.output, inputs)
    bank = parse_preset_bank(_read_local_bytes(args.bank, MAX_BANK_BYTES))
    transaction = parse_bank_edit(_read_local_bytes(args.transaction, MAX_EDIT_BYTES))
    donor = parse_preset_bank(_read_local_bytes(args.donor, MAX_BANK_BYTES)) if args.donor is not None else None
    result = edit_bank(bank, transaction, donor)
    _publish_json(args, result.bank.encode(), result.bank.sha256)
    return {**result.as_dict(), "output": str(args.output)}


def _compare_freeze(args: argparse.Namespace) -> dict:
    from .sample_mix_freeze_compare import MAX_PLAN_BYTES, compare_frozen_mixes, parse_freeze_compare
    plan = parse_freeze_compare(_read_local_bytes(args.plan, MAX_PLAN_BYTES))
    before = read_freeze(args.before, expected_sha256=plan.before_sha256)
    after = read_freeze(args.after, expected_sha256=plan.after_sha256)
    return compare_frozen_mixes(before, after, plan, packet_frames=args.packet_frames).as_dict()
