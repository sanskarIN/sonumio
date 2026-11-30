"""Mixer workflow commands registered by the portable project CLI."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from .errors import AudioIntegrityError
from .sample_mix_archive import (
    preflight_mix_archive, publish_mix_archive, read_mix_archive, select_mix_wav,
)
from .sample_mix_graph import MixGraph
from .sample_mix_io import MAX_MIX_JSON, MixRecipe, parse_recipe
from .sample_mix_render import MixRenderOptions
from .sample_preview_export import ExportSettings, MAX_EXPORT_BYTES
from .sample_sequence import SequenceError, compile_sequence
from .sample_sequence_bundle import _atomic_publish, _read_local_bytes, read_bundle
from .sample_sequence_preview import FrameRegion
from .sample_sequence_project import _sha


def _settings(args: argparse.Namespace) -> ExportSettings:
    return ExportSettings(args.bits, args.headroom_db, args.allow_clipping, args.dither_seed)


def _options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--bits", type=int, choices=(8, 16, 24, 32), default=24)
    parser.add_argument("--headroom-db", type=float, default=0.)
    parser.add_argument("--dither-seed", type=int)
    parser.add_argument("--allow-clipping", action="store_true")


def _output(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-output-sha256")
    parser.add_argument("--overwrite", action="store_true")


def _expect(digest: str, expected: str | None) -> None:
    if expected is not None:
        _sha(expected)
        if digest != expected:
            raise AudioIntegrityError("expected mix output digest mismatch")


def _direct(args: argparse.Namespace) -> dict:
    from .sample_project_cli import _different_destination
    _different_destination(args.output, [args.bundle])
    bundle = read_bundle(args.bundle, expected_sha256=args.expected_sha256)
    project = bundle.project
    full = compile_sequence(project.sequence, project.sample_rate, tail_frames=project.tail_frames).frames
    region = FrameRegion(*(args.region or (0, full)))
    graph = MixGraph.direct(tuple(track.name for track in project.tracks), gain=project.gain)
    retain = tuple(node.name for node in graph.nodes if node.track is not None) if args.retain_tracks else ()
    recipe = MixRecipe(bundle.archive_sha256, graph, MixRenderOptions(region, args.block_frames, retain))
    report = preflight_mix_archive(bundle, recipe, ExportSettings())
    _expect(recipe.sha256, args.expected_output_sha256)
    _atomic_publish(args.output, recipe.encode(), suffix=".json", overwrite=args.overwrite)
    return {**report, "output": str(args.output)}


def _render(args: argparse.Namespace) -> dict:
    from .sample_project_cli import _different_destination
    if args.output is None and not args.estimate_only:
        raise SequenceError("mix render requires --output or --estimate-only")
    if args.estimate_only and (args.output is not None or args.overwrite or args.expected_output_sha256 is not None):
        raise SequenceError("estimate-only cannot publish output")
    if args.output is not None:
        _different_destination(args.output, [args.bundle, args.recipe])
    bundle = read_bundle(args.bundle, expected_sha256=args.expected_sha256)
    recipe = parse_recipe(_read_local_bytes(args.recipe, MAX_MIX_JSON))
    settings = _settings(args)
    if args.estimate_only:
        return preflight_mix_archive(bundle, recipe, settings)
    result = publish_mix_archive(args.output, bundle, recipe, settings,
                                 expected_sha256=args.expected_output_sha256, overwrite=args.overwrite)
    return result.summary()


def _verify(args: argparse.Namespace) -> dict:
    if args.expected_project_sha256 is not None and args.project is None:
        raise SequenceError("expected project digest requires a replay project")
    bundle = (read_bundle(args.project, expected_sha256=args.expected_project_sha256)
              if args.project is not None else None)
    return read_mix_archive(args.archive, expected_sha256=args.expected_sha256, replay_bundle=bundle).summary()


def _select(args: argparse.Namespace) -> dict:
    from .sample_project_cli import _different_destination
    _different_destination(args.output, [args.archive])
    record, data = select_mix_wav(_read_local_bytes(args.archive, MAX_EXPORT_BYTES),
                                  node=args.node, expected_sha256=args.expected_sha256)
    _expect(record.sha256, args.expected_output_sha256)
    _atomic_publish(args.output, data, suffix=".wav", overwrite=args.overwrite)
    return {"protocol": "sonumio-mix-wav-selection-v1", "output": str(args.output), "record": asdict(record)}


def _edit(args: argparse.Namespace) -> dict:
    from .sample_mix_edit import MAX_EDIT_BYTES, apply_mix_edits
    from .sample_project_cli import _different_destination
    _different_destination(args.output, [args.bundle, args.recipe, args.edits])
    bundle = read_bundle(args.bundle, expected_sha256=args.expected_sha256)
    recipe = parse_recipe(_read_local_bytes(args.recipe, MAX_MIX_JSON))
    result = apply_mix_edits(recipe, _read_local_bytes(args.edits, MAX_EDIT_BYTES), bundle=bundle)
    _expect(result.recipe.sha256, args.expected_output_sha256)
    _atomic_publish(args.output, result.recipe.encode(), suffix=".json", overwrite=args.overwrite)
    return {**result.summary(), "output": str(args.output)}


def _response(args: argparse.Namespace) -> dict:
    from .sample_mix_response import ResponsePlan, analyze_graph_response, frequency_grid
    from .sample_mix_render import inspect_mix
    bundle = read_bundle(args.bundle, expected_sha256=args.expected_sha256)
    recipe = parse_recipe(_read_local_bytes(args.recipe, MAX_MIX_JSON))
    if bundle.archive_sha256 != recipe.bundle_sha256:
        raise AudioIntegrityError("mix response source bundle mismatch")
    project = bundle.project
    inspect_mix(project, recipe.graph, recipe.options)
    frequencies = frequency_grid(project.sample_rate, args.points, minimum_hz=args.minimum_hz,
                                 maximum_hz=args.maximum_hz, spacing=args.spacing)
    result = analyze_graph_response(recipe.graph, ResponsePlan(frequencies, tuple(args.node)),
                                    project.channels, project.sample_rate)
    return {**result.as_dict(), "recipe_sha256": recipe.sha256}


def _stream(args: argparse.Namespace) -> dict:
    from .sample_mix_stream import stream_mix_wav
    from .sample_project_cli import _different_destination
    _different_destination(args.output, [args.bundle, args.recipe])
    bundle = read_bundle(args.bundle, expected_sha256=args.expected_sha256)
    recipe = parse_recipe(_read_local_bytes(args.recipe, MAX_MIX_JSON))
    result = stream_mix_wav(args.output, bundle, recipe, _settings(args), node=args.node,
                            expected_sha256=args.expected_output_sha256, overwrite=args.overwrite)
    return result.as_dict()


def _waveforms(args: argparse.Namespace) -> dict:
    from .sample_mix_stream import inspect_mix_waveforms
    bundle = read_bundle(args.bundle, expected_sha256=args.expected_sha256)
    recipe = parse_recipe(_read_local_bytes(args.recipe, MAX_MIX_JSON))
    return inspect_mix_waveforms(bundle, recipe, args.bins).as_dict(include_bins=not args.summary_only)


def _compare(args: argparse.Namespace) -> dict:
    from .sample_mix_compare import compare_mix_manifests, compare_mix_audio
    before = parse_recipe(_read_local_bytes(args.before, MAX_MIX_JSON))
    after = parse_recipe(_read_local_bytes(args.after, MAX_MIX_JSON))
    if args.bundle is None:
        if args.region is not None or args.node or args.expected_sha256 is not None or args.block_frames != 4096:
            raise SequenceError("audio comparison options require a verified bundle")
        return {"protocol": "sonumio-mix-manifest-comparison-v1",
                **compare_mix_manifests(before, after).as_dict(details=args.details), "audio_compared": False}
    bundle = read_bundle(args.bundle, expected_sha256=args.expected_sha256)
    region = FrameRegion(*args.region) if args.region is not None else None
    return compare_mix_audio(bundle, before, after, region=region, nodes=tuple(args.node),
                             block_frames=args.block_frames).as_dict(details=args.details)


def _automate(args: argparse.Namespace) -> dict:
    from .sample_mix_automation import MAX_AUTOMATION_BYTES, parse_automation, apply_automation
    from .sample_project_cli import _different_destination
    _different_destination(args.output, [args.bundle, args.recipe, args.score])
    bundle = read_bundle(args.bundle, expected_sha256=args.expected_sha256)
    recipe = parse_recipe(_read_local_bytes(args.recipe, MAX_MIX_JSON))
    score = parse_automation(_read_local_bytes(args.score, MAX_AUTOMATION_BYTES), ppq=bundle.project.sequence.tempo.ppq)
    result = apply_automation(bundle, recipe, score)
    _expect(result.recipe.sha256, args.expected_output_sha256)
    _atomic_publish(args.output, result.recipe.encode(), suffix=".json", overwrite=args.overwrite)
    return {**result.as_dict(), "output": str(args.output)}


def _rebind(args: argparse.Namespace) -> dict:
    from .sample_mix_rebind import MAX_REBIND_BYTES, migrate_recipe, parse_rebind
    from .sample_project_cli import _different_destination
    _different_destination(args.output, [args.before, args.after, args.recipe, args.plan])
    before = read_bundle(args.before, expected_sha256=args.expected_before_sha256)
    after = read_bundle(args.after, expected_sha256=args.expected_after_sha256)
    recipe = parse_recipe(_read_local_bytes(args.recipe, MAX_MIX_JSON))
    plan = parse_rebind(_read_local_bytes(args.plan, MAX_REBIND_BYTES))
    result = migrate_recipe(before, after, recipe, plan)
    _expect(result.recipe.sha256, args.expected_output_sha256)
    _atomic_publish(args.output, result.recipe.encode(), suffix=".json", overwrite=args.overwrite)
    return {**result.as_dict(), "output": str(args.output)}


def _batch(args: argparse.Namespace) -> dict:
    from .sample_mix_batch import MAX_PLAN_BYTES, estimate_mix_batch, parse_mix_batch, publish_mix_batch
    from .sample_project_cli import _different_destination
    if args.estimate_only:
        if args.output is not None or args.overwrite or args.expected_output_sha256 is not None:
            raise SequenceError("estimate-only cannot publish output")
    elif args.output is None:
        raise SequenceError("mix batch requires --output or --estimate-only")
    else:
        _different_destination(args.output, [args.bundle, args.plan])
    bundle = read_bundle(args.bundle, expected_sha256=args.expected_sha256)
    plan = parse_mix_batch(_read_local_bytes(args.plan, MAX_PLAN_BYTES))
    if args.estimate_only:
        return estimate_mix_batch(bundle, plan).as_dict()
    return publish_mix_batch(args.output, bundle, plan, expected_sha256=args.expected_output_sha256,
                             overwrite=args.overwrite).summary()


def _batch_verify(args: argparse.Namespace) -> dict:
    from .sample_mix_batch import read_mix_batch
    if args.expected_project_sha256 is not None and args.project is None:
        raise SequenceError("expected project digest requires replay project")
    bundle = read_bundle(args.project, expected_sha256=args.expected_project_sha256) if args.project else None
    return read_mix_batch(args.archive, expected_sha256=args.expected_sha256, replay_bundle=bundle).summary()


def _batch_select(args: argparse.Namespace) -> dict:
    from .sample_mix_batch import MAX_BATCH_BYTES, select_mix_job
    from .sample_project_cli import _different_destination
    _different_destination(args.output, [args.archive])
    record, data = select_mix_job(_read_local_bytes(args.archive, MAX_BATCH_BYTES), args.job, expected_sha256=args.expected_sha256)
    _expect(record.sha256, args.expected_output_sha256)
    _atomic_publish(args.output, data, suffix=".zip", overwrite=args.overwrite)
    return {"protocol": "sonumio-mix-batch-selection-v1", "output": str(args.output), "record": asdict(record)}


def _spectrum(args: argparse.Namespace) -> dict:
    from .sample_mix_spectrum import SpectrumPlan, inspect_mix_spectra
    bundle = read_bundle(args.bundle, expected_sha256=args.expected_sha256)
    recipe = parse_recipe(_read_local_bytes(args.recipe, MAX_MIX_JSON))
    plan = SpectrumPlan(recipe.options.region, args.fft_frames, args.hop_frames, args.window,
                        not args.drop_tail, tuple(args.band_edge))
    return inspect_mix_spectra(bundle, recipe, plan).as_dict(include_bins=args.include_bins)


def _gain_stage(args: argparse.Namespace) -> dict:
    from .sample_mix_gain_stage import MAX_GAIN_PLAN_BYTES, parse_gain_stage, stage_master_gain
    from .sample_project_cli import _different_destination
    if args.output is None and not args.estimate_only:
        raise SequenceError("gain staging requires --output or --estimate-only")
    if args.estimate_only and (args.output is not None or args.overwrite or args.expected_output_sha256 is not None):
        raise SequenceError("estimate-only cannot publish output")
    if args.output is not None:
        _different_destination(args.output, [args.bundle, args.recipe, args.policy])
    bundle = read_bundle(args.bundle, expected_sha256=args.expected_sha256)
    recipe = parse_recipe(_read_local_bytes(args.recipe, MAX_MIX_JSON))
    policy = parse_gain_stage(_read_local_bytes(args.policy, MAX_GAIN_PLAN_BYTES))
    result = stage_master_gain(bundle, recipe, policy)
    if args.output is not None:
        _expect(result.recipe.sha256, args.expected_output_sha256)
        _atomic_publish(args.output, result.recipe.encode(), suffix=".json", overwrite=args.overwrite)
    return {**result.as_dict(), "output": str(args.output) if args.output else None}


def _align(args: argparse.Namespace) -> dict:
    from .sample_mix_alignment import align_recipe
    from .sample_project_cli import _different_destination
    if args.output is None and not args.estimate_only:
        raise SequenceError("latency alignment requires --output or --estimate-only")
    if args.estimate_only and (args.output is not None or args.overwrite or args.expected_output_sha256 is not None):
        raise SequenceError("estimate-only cannot publish output")
    if args.output is not None:
        _different_destination(args.output, [args.bundle, args.recipe])
    bundle = read_bundle(args.bundle, expected_sha256=args.expected_sha256)
    recipe = parse_recipe(_read_local_bytes(args.recipe, MAX_MIX_JSON))
    result = align_recipe(bundle, recipe, expected_recipe_sha256=args.expected_recipe_sha256,
                          expected_result_sha256=args.expected_output_sha256)
    if args.output is not None:
        _atomic_publish(args.output, result.recipe.encode(), suffix=".json", overwrite=args.overwrite)
    return {**result.as_dict(), "output": str(args.output) if args.output else None}


def add_mix_commands(commands) -> None:
    direct = commands.add_parser("mix-direct", help="create a source-bound direct mixer recipe")
    direct.add_argument("bundle", type=Path)
    direct.add_argument("--expected-sha256")
    direct.add_argument("--region", nargs=2, type=int, metavar=("START_FRAME", "STOP_FRAME"))
    direct.add_argument("--block-frames", type=int, default=4096)
    direct.add_argument("--retain-tracks", action="store_true")
    _output(direct)
    direct.set_defaults(handler=_direct)
    mix = commands.add_parser("mix-render", help="estimate or export causal mixer graph to verified WAV archive")
    mix.add_argument("bundle", type=Path)
    mix.add_argument("recipe", type=Path)
    mix.add_argument("--expected-sha256")
    mix.add_argument("--estimate-only", action="store_true")
    mix.add_argument("--output", type=Path)
    mix.add_argument("--expected-output-sha256")
    mix.add_argument("--overwrite", action="store_true")
    _options(mix)
    mix.set_defaults(handler=_render)
    verify = commands.add_parser("mix-verify", help="verify mixer WAV archive and optionally replay exact bytes")
    verify.add_argument("archive", type=Path)
    verify.add_argument("--expected-sha256")
    verify.add_argument("--project", type=Path)
    verify.add_argument("--expected-project-sha256")
    verify.set_defaults(handler=_verify)
    select = commands.add_parser("mix-select", help="publish one verified mixer master or node WAV")
    select.add_argument("archive", type=Path)
    select.add_argument("--expected-sha256")
    select.add_argument("--node", help="retained node name; omit to select master")
    _output(select)
    select.set_defaults(handler=_select)
    edit = commands.add_parser("mix-edit", help="atomically apply a checksum-guarded mixer edit transaction")
    edit.add_argument("bundle", type=Path)
    edit.add_argument("recipe", type=Path)
    edit.add_argument("edits", type=Path)
    edit.add_argument("--expected-sha256")
    _output(edit)
    edit.set_defaults(handler=_edit)
    response = commands.add_parser("mix-response", help="inspect exact linear graph transfer matrices")
    response.add_argument("bundle", type=Path)
    response.add_argument("recipe", type=Path)
    response.add_argument("--expected-sha256")
    response.add_argument("--points", type=int, default=128)
    response.add_argument("--minimum-hz", type=float, default=20.)
    response.add_argument("--maximum-hz", type=float)
    response.add_argument("--spacing", choices=("log", "linear"), default="log")
    response.add_argument("--node", action="append", default=[])
    response.set_defaults(handler=_response)
    stream = commands.add_parser("mix-stream", help="write bounded graph blocks to atomic PCM WAV")
    stream.add_argument("bundle", type=Path)
    stream.add_argument("recipe", type=Path)
    stream.add_argument("--expected-sha256")
    stream.add_argument("--node", help="retained node name; omit to render master")
    _output(stream)
    _options(stream)
    stream.set_defaults(handler=_stream)
    waveforms = commands.add_parser("mix-waveforms", help="measure bounded master and retained node waveforms")
    waveforms.add_argument("bundle", type=Path)
    waveforms.add_argument("recipe", type=Path)
    waveforms.add_argument("--expected-sha256")
    waveforms.add_argument("--bins", type=int, default=256)
    waveforms.add_argument("--summary-only", action="store_true")
    waveforms.set_defaults(handler=_waveforms)
    compare = commands.add_parser("mix-compare", help="compare recipe topology and optionally aligned PCM")
    compare.add_argument("before", type=Path)
    compare.add_argument("after", type=Path)
    compare.add_argument("--bundle", type=Path)
    compare.add_argument("--expected-sha256")
    compare.add_argument("--region", nargs=2, type=int, metavar=("START_FRAME", "STOP_FRAME"))
    compare.add_argument("--node", action="append", default=[])
    compare.add_argument("--block-frames", type=int, default=4096)
    compare.add_argument("--details", action="store_true")
    compare.set_defaults(handler=_compare)
    automate = commands.add_parser("mix-automate", help="compile tick or meter-addressed gain automation into a mixer recipe")
    automate.add_argument("bundle", type=Path)
    automate.add_argument("recipe", type=Path)
    automate.add_argument("score", type=Path)
    automate.add_argument("--expected-sha256")
    _output(automate)
    automate.set_defaults(handler=_automate)
    rebind = commands.add_parser("mix-rebind", help="explicitly migrate a recipe between verified project revisions")
    rebind.add_argument("before", type=Path)
    rebind.add_argument("after", type=Path)
    rebind.add_argument("recipe", type=Path)
    rebind.add_argument("plan", type=Path)
    rebind.add_argument("--expected-before-sha256")
    rebind.add_argument("--expected-after-sha256")
    _output(rebind)
    rebind.set_defaults(handler=_rebind)
    batch = commands.add_parser("mix-batch", help="preflight or publish multiple alternate mixes atomically")
    batch.add_argument("bundle", type=Path)
    batch.add_argument("plan", type=Path)
    batch.add_argument("--expected-sha256")
    batch.add_argument("--estimate-only", action="store_true")
    batch.add_argument("--output", type=Path)
    batch.add_argument("--expected-output-sha256")
    batch.add_argument("--overwrite", action="store_true")
    batch.set_defaults(handler=_batch)
    batch_verify = commands.add_parser("mix-batch-verify", help="verify nested mix checksums or replay all jobs")
    batch_verify.add_argument("archive", type=Path)
    batch_verify.add_argument("--expected-sha256")
    batch_verify.add_argument("--project", type=Path)
    batch_verify.add_argument("--expected-project-sha256")
    batch_verify.set_defaults(handler=_batch_verify)
    batch_select = commands.add_parser("mix-batch-select", help="publish one verified nested mix archive")
    batch_select.add_argument("archive", type=Path)
    batch_select.add_argument("job")
    batch_select.add_argument("--expected-sha256")
    _output(batch_select)
    batch_select.set_defaults(handler=_batch_select)
    spectrum = commands.add_parser("mix-spectrum", help="inspect bounded average spectra and stereo coherence")
    spectrum.add_argument("bundle", type=Path)
    spectrum.add_argument("recipe", type=Path)
    spectrum.add_argument("--expected-sha256")
    spectrum.add_argument("--fft-frames", type=int, default=1024)
    spectrum.add_argument("--hop-frames", type=int, default=512)
    spectrum.add_argument("--window", choices=("hann", "rectangular"), default="hann")
    spectrum.add_argument("--drop-tail", action="store_true")
    spectrum.add_argument("--band-edge", type=float, action="append", default=[])
    spectrum.add_argument("--include-bins", action="store_true")
    spectrum.set_defaults(handler=_spectrum)
    stage = commands.add_parser("mix-gain-stage", help="two-pass measured master gain with a strict sample peak ceiling")
    stage.add_argument("bundle", type=Path)
    stage.add_argument("recipe", type=Path)
    stage.add_argument("policy", type=Path)
    stage.add_argument("--expected-sha256")
    stage.add_argument("--estimate-only", action="store_true")
    stage.add_argument("--output", type=Path)
    stage.add_argument("--expected-output-sha256")
    stage.add_argument("--overwrite", action="store_true")
    stage.set_defaults(handler=_gain_stage)
    align = commands.add_parser("mix-align-latency", help="compensate explicitly declared parallel-path latency")
    align.add_argument("bundle", type=Path)
    align.add_argument("recipe", type=Path)
    align.add_argument("--expected-sha256")
    align.add_argument("--expected-recipe-sha256", required=True)
    align.add_argument("--estimate-only", action="store_true")
    align.add_argument("--output", type=Path)
    align.add_argument("--expected-output-sha256")
    align.add_argument("--overwrite", action="store_true")
    align.set_defaults(handler=_align)
    audition = commands.add_parser("mix-audition", help="run a bounded offline seek and loop audition script")
    audition.add_argument("bundle", type=Path)
    audition.add_argument("recipe", type=Path)
    audition.add_argument("script", type=Path)
    audition.add_argument("--expected-sha256")
    audition.add_argument("--output", type=Path)
    audition.add_argument("--node")
    audition.add_argument("--expected-output-sha256")
    audition.add_argument("--overwrite", action="store_true")
    _options(audition)
    audition.set_defaults(handler=_audition)
    from .sample_mix_delivery_cli import add_delivery_commands
    add_delivery_commands(commands)


def _audition(args: argparse.Namespace) -> dict:
    from hashlib import sha256
    from .sample_mix_transport import parse_mix_audition, run_mix_audition
    from .sample_transport_script import MAX_SCRIPT_BYTES
    from .sample_project_cli import _different_destination
    from .sample_sequence_preview import signal_stats
    from .waveio import encode_wav_bytes
    if args.output is not None:
        _different_destination(args.output, [args.bundle, args.recipe, args.script])
    elif args.node is not None or args.expected_output_sha256 is not None:
        raise SequenceError("audition WAV options require --output")
    bundle = read_bundle(args.bundle, expected_sha256=args.expected_sha256)
    recipe = parse_recipe(_read_local_bytes(args.recipe, MAX_MIX_JSON))
    script = parse_mix_audition(_read_local_bytes(args.script, MAX_SCRIPT_BYTES))
    result = run_mix_audition(bundle, recipe, script)
    report = result.as_dict()
    if args.output is not None:
        audio = result.audio if args.node is None else next((s.audio for s in result.stems if s.name == args.node), None)
        if audio is None:
            raise SequenceError("audition emitted no selected PCM")
        settings = _settings(args)
        if signal_stats(audio).peak * 10 ** (settings.headroom_db / 20) > 1 and not settings.allow_clipping:
            raise SequenceError("audition WAV exceeds normalized PCM")
        encoded = encode_wav_bytes(audio, settings=settings.quantization(0))
        digest = sha256(encoded).hexdigest()
        _expect(digest, args.expected_output_sha256)
        _atomic_publish(args.output, encoded, suffix=".wav", overwrite=args.overwrite)
        report["wav"] = {"output": str(args.output), "sha256": digest, "node": args.node}
    return report
