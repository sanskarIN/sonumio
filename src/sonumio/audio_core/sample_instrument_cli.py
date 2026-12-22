"""Local CLI for source-verified sample instruments and original sample authoring.

Every output is explicit and checked before publication. Commands never
upload audio, execute external synthesizers or infer recording permission.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from .errors import AudioContractError, AudioIntegrityError, AudioLimitError
from .sample_instrument_archive import (MAX_ARCHIVE_BYTES, InstrumentArchiveOptions, publish_instrument_render_archive,
    read_instrument_render_archive, select_instrument_payload)
from .sample_instrument_assets import deduplicate_instrument_assets, rename_instrument_asset, trim_unused_pcm
from .sample_instrument_authoring import inspect_program_coverage, inspect_zone_pitch_ranges
from .sample_instrument_authoring_io import MAX_AUTHORING_BYTES, parse_instrument_authoring
from .sample_instrument_bundle import read_instrument_bundle, publish_instrument_bundle
from .sample_instrument_delivery import FlattenPlan, FlattenTrack, publish_flattened, stream_instrument_wav
from .sample_instrument_edit import MAX_EDIT_BYTES, publish_instrument_edits
from .sample_instrument_generate import MAX_GENERATION_JSON, generate_program, inspect_generated_program, parse_generation_plan
from .sample_instrument_io import InstrumentProject, MAX_INSTRUMENT_JSON, MAX_SCORE_JSON, parse_instrument_project, parse_score
from .sample_instrument_model import MAX_INSTRUMENT_ASSET_BYTES, InstrumentRenderOptions
from .sample_preview_export import ExportSettings
from .sample_project_cli import _bindings, _different_destination, _read_source
from .sample_sequence import SequenceError
from .sample_sequence_bundle import _atomic_publish, _read_local_bytes
from .sample_sequence_preview import FrameRegion
from .sample_sequence_project import SourceIdentity, _sha


def _publication(args: argparse.Namespace, checked, **additional) -> dict:
    return {**checked.summary(), "output": str(args.output), **additional}


def _inspect_source(args: argparse.Namespace) -> dict:
    return {"protocol": "sonumio-instrument-source-v1", "source": asdict(SourceIdentity.from_audio(args.name, _read_source(args.wav))),
            "identity_is_decoded_pcm": True, "rights_verified": False}


def _pack(args: argparse.Namespace) -> dict:
    project = parse_instrument_project(_read_local_bytes(args.manifest, MAX_INSTRUMENT_JSON))
    bindings = _bindings(args.source, {source.name for source in project.bank.assets})
    _different_destination(args.output, [args.manifest, *bindings.values()])
    sources = {source.name: _read_source(bindings[source.name], source) for source in project.bank.assets}
    checked = publish_instrument_bundle(args.output, project, sources, expected_sha256=args.expected_output_sha256, overwrite=args.overwrite)
    return _publication(args, checked)


def _bundle(args: argparse.Namespace):
    return read_instrument_bundle(args.bundle, expected_sha256=args.expected_sha256)


def _verify(args: argparse.Namespace) -> dict:
    checked = _bundle(args)
    summary = checked.summary(include_voices=args.voices)
    if args.render:
        summary["render"] = checked.prepare().render(block_frames=args.block_frames).summary()
    return summary


def _region(args: argparse.Namespace) -> FrameRegion | None:
    if args.start is None and args.stop is None:
        return None
    if args.start is None or args.stop is None:
        raise SequenceError("both --start and --stop are required for a render region")
    return FrameRegion(args.start, args.stop)


def _settings(args: argparse.Namespace) -> ExportSettings:
    return ExportSettings(args.bits, args.headroom_db, args.allow_clipping, args.dither_seed)


def _render(args: argparse.Namespace) -> dict:
    _different_destination(args.output, [args.bundle])
    checked = _bundle(args)
    return stream_instrument_wav(args.output, checked, region=_region(args), part=args.part,
        block_frames=args.block_frames, settings=_settings(args), expected_sha256=args.expected_output_sha256,
        overwrite=args.overwrite).as_dict()


def _archive(args: argparse.Namespace) -> dict:
    _different_destination(args.output, [args.bundle])
    checked = _bundle(args)
    region = _region(args) or FrameRegion(0, checked.prepare().compiled.frames)
    options = InstrumentArchiveOptions(region, tuple(sorted(args.part)), args.encoding, _settings(args))
    rendered = publish_instrument_render_archive(args.output, checked, options, block_frames=args.block_frames,
        expected_sha256=args.expected_output_sha256, overwrite=args.overwrite)
    return _publication(args, rendered)


def _verify_archive(args: argparse.Namespace) -> dict:
    if args.bundle is None and args.expected_source_sha256 is not None:
        raise SequenceError("expected source checksum requires --bundle")
    replay = read_instrument_bundle(args.bundle, expected_sha256=args.expected_source_sha256) if args.bundle else None
    return read_instrument_render_archive(args.archive, expected_sha256=args.expected_sha256, replay_bundle=replay).summary()


def _select(args: argparse.Namespace) -> dict:
    _different_destination(args.output, [args.archive])
    payload, record = select_instrument_payload(_read_local_bytes(args.archive, MAX_ARCHIVE_BYTES), part=args.part,
        expected_sha256=args.expected_sha256)
    if args.expected_output_sha256 is not None:
        _sha(args.expected_output_sha256)
        if record.sha256 != args.expected_output_sha256:
            raise AudioIntegrityError("selected instrument payload checksum mismatch")
    _atomic_publish(args.output, payload, suffix=".wav" if record.member.endswith(".wav") else ".f32le", overwrite=args.overwrite)
    return {"protocol": "sonumio-instrument-payload-selection-v1", "output": str(args.output), "record": asdict(record),
            "payload_verified": True, "model_inference": False}


def _edit(args: argparse.Namespace) -> dict:
    _different_destination(args.output, [args.bundle, args.edits])
    result, checked = publish_instrument_edits(args.output, _bundle(args), _read_local_bytes(args.edits, MAX_EDIT_BYTES),
        expected_sha256=args.expected_output_sha256, overwrite=args.overwrite)
    return _publication(args, checked, edit=result.as_dict())


def _coverage(args: argparse.Namespace) -> dict:
    checked = _bundle(args)
    bank = checked.project.bank
    programs = tuple(p for p in bank.programs if args.program is None or p.name == args.program)
    if not programs:
        raise SequenceError("unknown program for coverage analysis")
    rows = []
    for program in programs:
        coverage = inspect_program_coverage(program, key_low=args.key_low, key_high=args.key_high,
            velocity_low=args.velocity_low, velocity_high=args.velocity_high)
        rows.append({**coverage.as_dict(include_spans=args.spans), "pitch_ranges": [asdict(row) for row in
            inspect_zone_pitch_ranges(bank, program.name, checked.project.options.sample_rate)]})
    return {"protocol": "sonumio-instrument-coverage-v1", "archive_sha256": checked.archive_sha256, "programs": rows}


def _render_options(args: argparse.Namespace) -> InstrumentRenderOptions:
    return InstrumentRenderOptions(args.sample_rate, args.channels, args.master_gain, args.allow_unmapped)


def _author(args: argparse.Namespace) -> dict:
    plan = parse_instrument_authoring(_read_local_bytes(args.plan, MAX_AUTHORING_BYTES))
    score = parse_score(_read_local_bytes(args.score, MAX_SCORE_JSON))
    bindings = _bindings(args.source, set(plan.source_names))
    _different_destination(args.output, [args.plan, args.score, *bindings.values()])
    sources = {}
    remaining = MAX_INSTRUMENT_ASSET_BYTES
    for name, path in sorted(bindings.items()):
        audio = _read_source(path, maximum_pcm_bytes=remaining)
        sources[name] = audio
        remaining -= audio.spec.byte_count
    project = plan.project(score, sources, _render_options(args))
    checked = publish_instrument_bundle(args.output, project, sources, expected_sha256=args.expected_output_sha256, overwrite=args.overwrite)
    return _publication(args, checked)


def _inspect_generation(args: argparse.Namespace) -> dict:
    plan = parse_generation_plan(_read_local_bytes(args.plan, MAX_GENERATION_JSON))
    return {"protocol": "sonumio-generated-instrument-preflight-v1", "captures": [asdict(row) for row in inspect_generated_program(plan)],
            "pcm_generated": False, "model_inference": False}


def _generate(args: argparse.Namespace) -> dict:
    _different_destination(args.output, [args.plan, args.score])
    plan = parse_generation_plan(_read_local_bytes(args.plan, MAX_GENERATION_JSON))
    score = parse_score(_read_local_bytes(args.score, MAX_SCORE_JSON))
    generated = generate_program(plan)
    project = generated.project(score, channels=args.channels, master_gain=args.master_gain, allow_unmapped=args.allow_unmapped)
    checked = publish_instrument_bundle(args.output, project, generated.sources, expected_sha256=args.expected_output_sha256, overwrite=args.overwrite)
    return _publication(args, checked, generation=generated.summary())


def _asset_edit(args: argparse.Namespace) -> dict:
    _different_destination(args.output, [args.bundle])
    checked = _bundle(args)
    if args.operation == "trim":
        if args.destination_name is not None or args.expected_asset_sha256 is not None:
            raise SequenceError("rename options do not apply to trim")
        result = trim_unused_pcm(checked.project.bank, checked.sources, retain_padding=args.padding,
                                  selected=tuple(args.source_name) if args.source_name else None)
    elif args.operation == "deduplicate":
        if args.source_name or args.destination_name is not None or args.expected_asset_sha256 is not None or args.padding:
            raise SequenceError("asset selection and rename options do not apply to deduplication")
        result = deduplicate_instrument_assets(checked.project.bank, checked.sources)
    else:
        if len(args.source_name) != 1 or args.destination_name is None or args.expected_asset_sha256 is None or args.padding:
            raise SequenceError("asset rename requires one --source-name, --destination-name and --expected-asset-sha256")
        result = rename_instrument_asset(checked.project.bank, checked.sources, args.source_name[0], args.destination_name,
                                         expected_sha256=args.expected_asset_sha256)
    project = InstrumentProject(result.bank, checked.project.score, checked.project.options)
    published = publish_instrument_bundle(args.output, project, result.sources, expected_sha256=args.expected_output_sha256,
                                           overwrite=args.overwrite)
    return _publication(args, published, previous_archive_sha256=checked.archive_sha256,
                        transforms=[asdict(row) for row in result.transforms])


def _flatten(args: argparse.Namespace) -> dict:
    _different_destination(args.output, [args.bundle])
    checked = _bundle(args)
    tracks = []
    for value in args.track:
        name, equals, part = value.partition("=")
        if not equals:
            raise SequenceError("flatten track must be name=part or name= (master)")
        tracks.append(FlattenTrack(name, part or None))
    plan = FlattenPlan(checked.archive_sha256, tuple(tracks), _region(args), args.block_frames, args.master_gain)
    published = publish_flattened(args.output, checked, plan, expected_sha256=args.expected_output_sha256, overwrite=args.overwrite)
    return _publication(args, published, original_instrument_archive_sha256=checked.archive_sha256,
                        original_note_structure_preserved=False)


def _compile_patterns(args: argparse.Namespace) -> dict:
    from hashlib import sha256
    from .sample_instrument_pattern import compile_instrument_patterns
    from .sample_instrument_pattern_io import MAX_PATTERN_JSON, parse_instrument_patterns
    from .sample_instrument_io import encode_score
    _different_destination(args.output, [args.plan])
    result = compile_instrument_patterns(parse_instrument_patterns(_read_local_bytes(args.plan, MAX_PATTERN_JSON)))
    data = encode_score(result.score)
    digest = sha256(data).hexdigest()
    if args.expected_output_sha256 is not None:
        _sha(args.expected_output_sha256)
        if digest != args.expected_output_sha256:
            raise AudioIntegrityError("compiled pattern score checksum mismatch")
    _atomic_publish(args.output, data, suffix=".json", overwrite=args.overwrite)
    return {**result.summary(include_origins=args.origins), "output": str(args.output), "score_sha256": digest}


def _midi_export(args: argparse.Namespace) -> dict:
    from .sample_instrument_midi_io import MAX_MAPPING_BYTES, parse_midi_export_options, publish_instrument_midi
    _different_destination(args.output, [args.bundle,args.mapping])
    result = publish_instrument_midi(args.output, _bundle(args),
        parse_midi_export_options(_read_local_bytes(args.mapping, MAX_MAPPING_BYTES)),
        expected_sha256=args.expected_output_sha256, overwrite=args.overwrite)
    return {**result.summary(), "output": str(args.output), "wire_verified": True}


def _midi_import(args: argparse.Namespace) -> dict:
    from ..midi_wire import MAX_MIDI_BYTES
    from .sample_instrument_midi_io import MAX_MAPPING_BYTES, parse_midi_import_options, publish_imported_midi
    _different_destination(args.output, [args.bundle,args.midi,args.mapping])
    result, checked = publish_imported_midi(args.output, _bundle(args), _read_local_bytes(args.midi, MAX_MIDI_BYTES),
        parse_midi_import_options(_read_local_bytes(args.mapping, MAX_MAPPING_BYTES)),
        expected_midi_sha256=args.expected_midi_sha256, expected_sha256=args.expected_output_sha256, overwrite=args.overwrite)
    return _publication(args, checked, midi=result.summary())


def _output(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-output-sha256")
    parser.add_argument("--overwrite", action="store_true")


def _input(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--expected-sha256")


def _geometry(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--start", type=int)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--block-frames", type=int, default=4096)


def _quantization(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--bits", type=int, choices=(8, 16, 24, 32), default=24)
    parser.add_argument("--headroom-db", type=float, default=0.)
    parser.add_argument("--allow-clipping", action="store_true")
    parser.add_argument("--dither-seed", type=int)


def _performance(parser: argparse.ArgumentParser, *, include_rate: bool) -> None:
    if include_rate:
        parser.add_argument("--sample-rate", type=int, default=24000)
    parser.add_argument("--channels", type=int, choices=(1, 2), default=2)
    parser.add_argument("--master-gain", type=float, default=.5)
    parser.add_argument("--allow-unmapped", action="store_true")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sonumio-sample-instrument", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect-source", help="identify decoded WAV PCM")
    inspect.add_argument("wav", type=Path); inspect.add_argument("--name", required=True)
    inspect.set_defaults(handler=_inspect_source)
    pack = commands.add_parser("pack", help="bind a project manifest to WAV inputs")
    pack.add_argument("manifest", type=Path); pack.add_argument("--source", action="append", default=[])
    _output(pack); pack.set_defaults(handler=_pack)
    verify = commands.add_parser("verify", help="validate project and compile note geometry")
    _input(verify); verify.add_argument("--voices", action="store_true"); verify.add_argument("--render", action="store_true")
    verify.add_argument("--block-frames", type=int, default=4096); verify.set_defaults(handler=_verify)
    render = commands.add_parser("render", help="stream master or part to verified WAV")
    _input(render); _output(render); _geometry(render); _quantization(render); render.add_argument("--part")
    render.set_defaults(handler=_render)
    archive = commands.add_parser("archive", help="render lossless or WAV master and named stems")
    _input(archive); _output(archive); _geometry(archive); _quantization(archive)
    archive.add_argument("--part", action="append", default=[]); archive.add_argument("--encoding", choices=("wav", "float32"), default="wav")
    archive.set_defaults(handler=_archive)
    verify_archive = commands.add_parser("verify-archive", help="verify rendered payloads, optionally replay source bundle")
    verify_archive.add_argument("archive", type=Path); verify_archive.add_argument("--expected-sha256")
    verify_archive.add_argument("--bundle", type=Path); verify_archive.add_argument("--expected-source-sha256")
    verify_archive.set_defaults(handler=_verify_archive)
    select = commands.add_parser("select", help="publish one explicitly selected verified render payload")
    select.add_argument("archive", type=Path); select.add_argument("--expected-sha256"); select.add_argument("--part")
    _output(select); select.set_defaults(handler=_select)
    edit = commands.add_parser("edit", help="apply a checksum-guarded metadata transaction")
    _input(edit); _output(edit); edit.add_argument("edits", type=Path); edit.set_defaults(handler=_edit)
    coverage = commands.add_parser("coverage", help="inspect velocity/key coverage and playback ratios")
    _input(coverage); coverage.add_argument("--program"); coverage.add_argument("--key-low", type=int, default=0)
    coverage.add_argument("--key-high", type=int, default=127); coverage.add_argument("--velocity-low", type=int, default=1)
    coverage.add_argument("--velocity-high", type=int, default=127); coverage.add_argument("--spans", action="store_true")
    coverage.set_defaults(handler=_coverage)
    author = commands.add_parser("author", help="author a portable bank from explicit capture metadata and WAV sources")
    author.add_argument("plan", type=Path); author.add_argument("score", type=Path); author.add_argument("--source", action="append", default=[])
    _performance(author, include_rate=True); _output(author); author.set_defaults(handler=_author)
    preflight = commands.add_parser("inspect-generation", help="inspect original sample synthesis geometry before allocation")
    preflight.add_argument("plan", type=Path); preflight.set_defaults(handler=_inspect_generation)
    generate = commands.add_parser("generate", help="author a playable instrument from original synthesis recipes")
    generate.add_argument("plan", type=Path); generate.add_argument("score", type=Path)
    _performance(generate, include_rate=False); _output(generate); generate.set_defaults(handler=_generate)
    asset = commands.add_parser("asset-edit", help="lossless trim, rename or deduplicate source PCM")
    _input(asset); _output(asset); asset.add_argument("operation", choices=("trim", "rename", "deduplicate"))
    asset.add_argument("--padding", type=int, default=0); asset.add_argument("--source-name", action="append", default=[])
    asset.add_argument("--destination-name"); asset.add_argument("--expected-asset-sha256"); asset.set_defaults(handler=_asset_edit)
    flatten = commands.add_parser("flatten", help="bridge rendered stems into existing editable sequencer/mixer projects")
    _input(flatten); _output(flatten); _geometry(flatten); flatten.add_argument("--track", action="append", required=True)
    flatten.add_argument("--master-gain", type=float, default=1.); flatten.set_defaults(handler=_flatten)
    patterns = commands.add_parser("compile-patterns", help="expand reusable note patterns into a portable instrument score")
    patterns.add_argument("plan", type=Path); patterns.add_argument("--origins", action="store_true")
    _output(patterns); patterns.set_defaults(handler=_compile_patterns)
    midi_export = commands.add_parser("midi-export", help="export mapped instrument performance to verified MIDI")
    _input(midi_export); _output(midi_export); midi_export.add_argument("mapping", type=Path)
    midi_export.set_defaults(handler=_midi_export)
    midi_import = commands.add_parser("midi-import", help="map MIDI notes/controllers to an existing verified sample bank")
    _input(midi_import); _output(midi_import); midi_import.add_argument("midi", type=Path); midi_import.add_argument("mapping", type=Path)
    midi_import.add_argument("--expected-midi-sha256"); midi_import.set_defaults(handler=_midi_import)
    from .sample_instrument_workflow_cli import register_workflow_commands
    register_workflow_commands(commands, _input, _output, _quantization)
    from .polyphonic_synthesis_io import register_polyphonic_command
    register_polyphonic_command(commands, _output)
    args = parser.parse_args(argv)
    try:
        result = args.handler(args)
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        if args.command == "history-merge" and result.get("status") == "conflict":
            return 1
        if args.command == "merge" and not result["ready"]:
            return 1
        if args.command in ("quality-inspect", "bank-audit", "bank-audition") and not result["passed"]:
            return 1
        if args.command == "bank-audition-project" and not result["published"]:
            return 1
        return 0
    except (OSError, SequenceError, AudioContractError) as exc:
        print(f"sample instrument failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
