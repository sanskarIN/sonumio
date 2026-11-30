"""Local portable sequencer project creation, verification, and rendering.

Assets must be explicitly supplied as canonical integer WAV files. The
project manifest binds the decoded PCM geometry and checksum, and the
resulting bundle can be opened without the original WAV files.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

from .errors import AudioContractError, AudioFormatError, AudioIntegrityError, AudioLimitError
from .sample_sequence import SequenceError, compile_sequence
from .sample_sequence_bundle import _atomic_publish, _read_local_bytes, publish_bundle, read_bundle
from .sample_sequence_project import MAX_ASSET_BYTES, MAX_PROJECT_JSON, SourceIdentity, parse_project


def _read_source(path: Path, expected: SourceIdentity | None = None, *, maximum_pcm_bytes: int = MAX_ASSET_BYTES):
    from .waveio import decode_wav_bytes, inspect_wav_bytes
    # Allow bounded metadata overhead while validating decoded geometry
    # before the WAV decoder allocates its larger intermediate arrays.
    max_pcm = min(maximum_pcm_bytes, expected.spec.byte_count if expected else MAX_ASSET_BYTES)
    if max_pcm < 4:
        raise AudioLimitError("insufficient remaining source PCM budget")
    payload = _read_local_bytes(path, max_pcm + 1024 * 1024)
    info, _ = inspect_wav_bytes(payload)
    if info.channels not in (1, 2) or info.channels * info.frames * 4 > max_pcm:
        raise AudioLimitError("WAV source exceeds project PCM geometry budget")
    if expected and (info.sample_rate, info.channels, info.frames) != (
            expected.sample_rate, expected.channels, expected.frames):
        raise AudioIntegrityError("WAV source geometry differs from manifest")
    audio = decode_wav_bytes(payload, source_note=path.name)
    if expected:
        expected.verify(audio)
    return audio


def _bindings(values: list[str], expected: set[str]) -> dict[str, Path]:
    result = {}
    for value in values:
        name, separator, path = value.partition("=")
        if not separator or not path or name not in expected or name in result:
            raise SequenceError("each --source must bind a unique declared name=path")
        result[name] = Path(path)
    if set(result) != expected:
        raise SequenceError("all project sources must be explicitly bound")
    return result


def _different_destination(dest: Path, inputs: list[Path]) -> None:
    for path in inputs:
        if dest.resolve() == path.resolve() or (dest.exists() and path.exists() and os.path.samefile(dest, path)):
            raise AudioFormatError("destination must not alias an input")


def _inspect_source(args: argparse.Namespace) -> dict:
    audio = _read_source(args.wav)
    identity = SourceIdentity.from_audio(args.name, audio)
    return {"protocol": "sonumio-project-source-v1", "source": asdict(identity),
            "identity_is_decoded_pcm": True, "rights_verified": False}


def _pack(args: argparse.Namespace) -> dict:
    project = parse_project(_read_local_bytes(args.manifest, MAX_PROJECT_JSON))
    bindings = _bindings(args.source, {source.name for source in project.sources})
    _different_destination(args.output, [args.manifest, *bindings.values()])
    # Validate every decoded identity before accepting a new archive.
    sources = {}
    for source in project.sources:
        audio = _read_source(bindings[source.name], source)
        sources[source.name] = audio
    published = publish_bundle(args.output, project, sources, overwrite=args.overwrite,
                               expected_sha256=args.expected_output_sha256)
    return {"protocol": "sonumio-project-publication-v1", "output": str(published.path),
            "sha256": published.sha256, "bytes_written": published.bytes_written,
            "source_count": len(sources), "rights_verified": False}


def _verify(args: argparse.Namespace) -> dict:
    bundle = read_bundle(args.bundle, expected_sha256=args.expected_sha256)
    summary = bundle.summary()
    from .sample_project_edit import project_digest
    summary["manifest_sha256"] = project_digest(bundle.project)
    if args.compile or args.render:
        project = bundle.project
        compiled = compile_sequence(project.sequence, project.sample_rate,
                                    tail_frames=project.tail_frames)
        summary["compiled"] = {"frames": compiled.frames, "events": len(compiled.events),
                               "skipped": compiled.skipped_count}
    if args.timeline or args.voices:
        summary["timeline"] = bundle.project.inspect(bundle.sources).as_dict(include_voices=args.voices)
    if args.render:
        summary["render"] = bundle.render().report.as_dict()
    return summary


def _edit(args: argparse.Namespace) -> dict:
    from .sample_project_edit import MAX_EDIT_BYTES, apply_project_edits
    _different_destination(args.output, [args.bundle, args.edits])
    bundle = read_bundle(args.bundle, expected_sha256=args.expected_sha256)
    result = apply_project_edits(bundle.project, _read_local_bytes(args.edits, MAX_EDIT_BYTES))
    # Refuse to publish a transaction that cannot compile and render under
    # the current bounded DSP contract. The archive is unchanged on failure.
    render = result.project.render(bundle.sources)
    published = publish_bundle(args.output, result.project, bundle.sources,
                               expected_sha256=args.expected_output_sha256, overwrite=args.overwrite)
    return {"protocol": "sonumio-project-edit-result-v1", "output": str(published.path),
            "previous_archive_sha256": bundle.archive_sha256,
            "archive_sha256": published.sha256, "previous_manifest_sha256": result.previous_sha256,
            "manifest_sha256": result.project_sha256, "changed": result.changed,
            "operations": result.operation_count, "source_pcm_unchanged": True,
            "frames": render.audio.frames, "event_count": render.report.event_count}


def _render(args: argparse.Namespace) -> dict:
    from .dither import QuantizationSettings
    from .waveio import encode_wav_bytes, inspect_wav_bytes
    _different_destination(args.output, [args.bundle])
    settings = QuantizationSettings(bits=args.bits, dither=args.dither_seed is not None,
                                    seed=args.dither_seed, headroom_db=args.headroom_db)
    bundle = read_bundle(args.bundle, expected_sha256=args.expected_sha256)
    result = bundle.render()
    effective_peak = result.report.output_peak * (10 ** (settings.headroom_db / 20))
    if effective_peak > 1. and not args.allow_clipping:
        raise AudioContractError("render exceeds normalized PCM; reduce gain or explicitly allow clipping")
    # Encode once, then publish precisely the bytes whose digest was checked.
    encoded = encode_wav_bytes(result.audio, settings=settings)
    digest = sha256(encoded).hexdigest()
    if args.expected_output_sha256 is not None:
        from .sample_sequence_project import _sha
        _sha(args.expected_output_sha256)
        if digest != args.expected_output_sha256:
            raise AudioIntegrityError("expected WAV output digest mismatch")
    info, _ = inspect_wav_bytes(encoded)
    if (info.sample_rate, info.channels, info.frames, info.bits_per_sample) != (
            result.audio.sample_rate, result.audio.channels, result.audio.frames, settings.bits):
        raise AudioIntegrityError("encoded WAV geometry differs from render")
    _atomic_publish(args.output, encoded, suffix=".wav", overwrite=args.overwrite)
    return {"protocol": "sonumio-project-render-v1", "output": str(args.output),
            "bundle_sha256": bundle.archive_sha256, "wav_sha256": digest,
            "bits_per_sample": settings.bits, "dither_seed": settings.seed,
            "headroom_db": settings.headroom_db, "clipping_allowed": args.allow_clipping,
            "effective_peak": effective_peak, "render": result.report.as_dict()}


def _audition_wav(args: argparse.Namespace, audio, inputs: list[Path]) -> dict:
    """Publish only the checked encoded bytes; never overwrite an input."""
    from .dither import QuantizationSettings
    from .sample_sequence_preview import signal_stats
    from .sample_sequence_project import _sha
    from .waveio import encode_wav_bytes, inspect_wav_bytes
    _different_destination(args.output, inputs)
    settings = QuantizationSettings(bits=args.bits, dither=args.dither_seed is not None,
                                    seed=args.dither_seed, headroom_db=args.headroom_db)
    peak = signal_stats(audio).peak * 10 ** (settings.headroom_db / 20)
    if peak > 1. and not args.allow_clipping:
        raise AudioContractError("audition exceeds normalized PCM; reduce gain or explicitly allow clipping")
    encoded = encode_wav_bytes(audio, settings=settings)
    digest = sha256(encoded).hexdigest()
    if args.expected_output_sha256 is not None:
        _sha(args.expected_output_sha256)
        if digest != args.expected_output_sha256:
            raise AudioIntegrityError("expected audition WAV digest mismatch")
    info, _ = inspect_wav_bytes(encoded)
    if (info.frames, info.channels, info.sample_rate, info.bits_per_sample) != (
            audio.frames, audio.channels, audio.sample_rate, settings.bits):
        raise AudioIntegrityError("audition WAV geometry differs from rendered PCM")
    _atomic_publish(args.output, encoded, suffix=".wav", overwrite=args.overwrite)
    return {"output": str(args.output), "wav_sha256": digest, "bytes_written": len(encoded),
            "frames": info.frames, "channels": info.channels, "sample_rate": info.sample_rate,
            "bits_per_sample": settings.bits, "headroom_db": settings.headroom_db,
            "dither_seed": settings.seed, "clipping_allowed": args.allow_clipping,
            "effective_peak": peak}


def _audition_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output", type=Path)
    parser.add_argument("--expected-output-sha256")
    parser.add_argument("--bits", type=int, choices=(8,16,24,32), default=24)
    parser.add_argument("--headroom-db", type=float, default=0.)
    parser.add_argument("--dither-seed", type=int)
    parser.add_argument("--allow-clipping", action="store_true")
    parser.add_argument("--overwrite", action="store_true")


def _audition_output_requested(args: argparse.Namespace) -> bool:
    if args.output is None and (args.expected_output_sha256 is not None or args.overwrite
            or args.dither_seed is not None or args.allow_clipping or args.headroom_db != 0. or args.bits != 24):
        raise SequenceError("WAV export options require --output")
    return args.output is not None


def _transport(args: argparse.Namespace) -> dict:
    from .sample_preview_io import MAX_PREVIEW_JSON, parse_preview_options
    from .sample_transport_script import MAX_SCRIPT_BYTES, parse_transport_script, run_transport_script
    export = _audition_output_requested(args)
    if export:
        _different_destination(args.output, [args.bundle,args.options,args.script])
    bundle = read_bundle(args.bundle, expected_sha256=args.expected_sha256)
    options = parse_preview_options(_read_local_bytes(args.options, MAX_PREVIEW_JSON))
    script = parse_transport_script(_read_local_bytes(args.script, MAX_SCRIPT_BYTES))
    result = run_transport_script(bundle, options, script)
    report = result.as_dict()
    if export:
        if result.audio is None:
            raise SequenceError("cannot export an audition script that emitted no PCM")
        report["wav"] = _audition_wav(args, result.audio, [args.bundle,args.options,args.script])
    return report


def _metronome(args: argparse.Namespace) -> dict:
    from .sample_musical_grid import MAX_SCORE_BYTES, parse_grid_score
    from .sample_metronome import MAX_OPTIONS_BYTES, MetronomeOptions, PreparedMetronome, parse_metronome_options
    from .sample_sequence_preview import FrameRegion
    export = _audition_output_requested(args)
    if args.schedule_only and export:
        raise SequenceError("schedule-only metronome cannot export WAV")
    inputs = [args.score] + ([args.options] if args.options else [])
    if export:
        _different_destination(args.output, inputs)
    score = parse_grid_score(_read_local_bytes(args.score, MAX_SCORE_BYTES))
    options = parse_metronome_options(_read_local_bytes(args.options, MAX_OPTIONS_BYTES)) if args.options else MetronomeOptions()
    prepared = PreparedMetronome(score, args.sample_rate, options)
    report = prepared.schedule.as_dict(include_events=args.events)
    if args.schedule_only:
        if args.region is not None:
            raise SequenceError("schedule-only does not accept a render region")
        return report
    region = FrameRegion(*args.region) if args.region is not None else None
    rendered = prepared.render(region)
    report["render"] = rendered.as_dict()
    if export:
        report["wav"] = _audition_wav(args,rendered.audio,inputs)
    return report


def _waveform(args: argparse.Namespace) -> dict:
    from .sample_preview_io import MAX_PREVIEW_JSON, parse_preview_options
    from .sample_preview_waveform import inspect_project_waveforms
    bundle = read_bundle(args.bundle, expected_sha256=args.expected_sha256)
    options = parse_preview_options(_read_local_bytes(args.options, MAX_PREVIEW_JSON))
    report = inspect_project_waveforms(bundle, options, args.bins, block_frames=args.block_frames)
    return report.as_dict(include_bins=not args.summary_only)


def _batch_preview(args: argparse.Namespace) -> dict:
    from .sample_preview_batch import MAX_PLAN_BYTES, estimate_batch, parse_batch_plan, publish_batch_archive
    bundle = read_bundle(args.bundle, expected_sha256=args.expected_sha256)
    plan = parse_batch_plan(_read_local_bytes(args.plan, MAX_PLAN_BYTES))
    if args.estimate_only:
        if args.output is not None:
            raise SequenceError("estimate-only batch does not accept an output path")
        return {"protocol": "sonumio-batch-estimate-v1", **asdict(estimate_batch(bundle, plan)), "rendered": False}
    if args.output is None:
        raise SequenceError("batch export requires --output")
    _different_destination(args.output, [args.bundle, args.plan])
    result = publish_batch_archive(args.output, bundle, plan, expected_sha256=args.expected_output_sha256,
                                   overwrite=args.overwrite)
    return {**result.summary(), "output": str(args.output)}


def _verify_batch(args: argparse.Namespace) -> dict:
    from .sample_preview_batch import read_batch_archive
    if args.expected_project_sha256 is not None and args.project is None:
        raise SequenceError("expected project checksum requires --project")
    bundle = read_bundle(args.project, expected_sha256=args.expected_project_sha256) if args.project else None
    return read_batch_archive(args.archive, expected_sha256=args.expected_sha256, replay_bundle=bundle).summary()


def _select_batch(args: argparse.Namespace) -> dict:
    from .sample_preview_batch import MAX_BATCH_BYTES, select_batch_job
    from .sample_sequence_project import _sha
    _different_destination(args.output, [args.archive])
    data = select_batch_job(_read_local_bytes(args.archive, MAX_BATCH_BYTES), args.job,
                            expected_sha256=args.expected_sha256)
    digest = sha256(data).hexdigest()
    if args.expected_output_sha256 is not None:
        _sha(args.expected_output_sha256)
        if args.expected_output_sha256 != digest:
            raise AudioIntegrityError("selected preview output digest mismatch")
    _atomic_publish(args.output, data, suffix=".zip", overwrite=args.overwrite)
    return {"protocol": "sonumio-batch-selection-v1", "job": args.job, "output": str(args.output),
            "sha256": digest, "bytes_written": len(data)}


def _history_init(args: argparse.Namespace) -> dict:
    from .sample_project_history import init_history
    from .sample_project_history_io import publish_history_archive
    _different_destination(args.output, [args.bundle])
    bundle = read_bundle(args.bundle, expected_sha256=args.expected_sha256)
    history = init_history(bundle, args.note)
    result = publish_history_archive(args.output, history, expected_sha256=args.expected_output_sha256,
                                     overwrite=args.overwrite)
    return {**result.summary(), "output": str(args.output)}


def _history_commit(args: argparse.Namespace) -> dict:
    from .sample_project_history import commit_revision
    from .sample_project_history_io import publish_history_archive, read_history_archive
    _different_destination(args.output, [args.history, args.bundle])
    history = read_history_archive(args.history, expected_sha256=args.expected_sha256).history
    bundle = read_bundle(args.bundle, expected_sha256=args.expected_bundle_sha256)
    updated = commit_revision(history, bundle, args.note, expected_head=args.expected_head)
    result = publish_history_archive(args.output, updated, expected_sha256=args.expected_output_sha256,
                                     overwrite=args.overwrite)
    return {**result.summary(), "output": str(args.output)}


def _history_switch(args: argparse.Namespace) -> dict:
    from .sample_project_history import checkout_revision, redo_revision, undo_revision, revert_revision
    from .sample_project_history_io import publish_history_archive, read_history_archive
    _different_destination(args.output, [args.history])
    history = read_history_archive(args.history, expected_sha256=args.expected_sha256).history
    if args.undo:
        updated = undo_revision(history, expected_head=args.expected_head)
    elif args.redo is not None:
        updated = redo_revision(history, None if args.redo == "auto" else args.redo, expected_head=args.expected_head)
    elif args.revert is not None:
        updated = revert_revision(history, args.revert, args.note, expected_head=args.expected_head)
    else:
        updated = checkout_revision(history, args.revision, expected_head=args.expected_head)
    result = publish_history_archive(args.output, updated, expected_sha256=args.expected_output_sha256,
                                     overwrite=args.overwrite)
    return {**result.summary(), "output": str(args.output), "previous_head": history.head}


def _history_log(args: argparse.Namespace) -> dict:
    from .sample_project_history_io import read_history_archive
    return read_history_archive(args.history, expected_sha256=args.expected_sha256).summary(include_revisions=True)


def _history_export(args: argparse.Namespace) -> dict:
    from .sample_project_history_io import read_history_archive
    _different_destination(args.output, [args.history])
    history = read_history_archive(args.history, expected_sha256=args.expected_sha256).history
    revision = history.revision(args.revision)
    result = publish_bundle(args.output, revision.project, history.sources(revision.id),
                            expected_sha256=args.expected_output_sha256, overwrite=args.overwrite)
    return {"protocol": "sonumio-history-export-v1", "revision": revision.id, "manifest_sha256": revision.manifest_sha256,
            "archive_sha256": result.sha256, "output": str(result.path), "bytes_written": result.bytes_written}


def _history_output(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-output-sha256")
    parser.add_argument("--overwrite", action="store_true")


def _author(args: argparse.Namespace) -> dict:
    from .sample_project_authoring import MAX_DRAFT_BYTES, author_project, parse_draft
    from .sample_sequence_tracks import MAX_SOURCE_BYTES
    draft = parse_draft(_read_local_bytes(args.draft, MAX_DRAFT_BYTES))
    bindings = _bindings(args.source, {source.name for source in draft.sources})
    _different_destination(args.output, [args.draft, *bindings.values()])
    sources = {}
    remaining = MAX_SOURCE_BYTES
    for identity in draft.sources:
        audio = _read_source(bindings[identity.name], maximum_pcm_bytes=remaining)
        sources[identity.name] = audio
        remaining -= audio.spec.byte_count
    result = author_project(draft, sources)
    render = result.project.render(sources)
    published = publish_bundle(args.output, result.project, sources,
                               expected_sha256=args.expected_output_sha256, overwrite=args.overwrite)
    from .sample_project_edit import project_digest
    return {**result.summary(), "archive_sha256": published.sha256,
            "manifest_sha256": project_digest(result.project), "output": str(published.path),
            "frames": render.audio.frames, "events": render.report.event_count}


def _compile_grid(args: argparse.Namespace) -> dict:
    from .sample_musical_grid import MAX_SCORE_BYTES, parse_grid_score
    from .sample_sequence_io import encode_sequence
    from .sample_sequence_project import _sha
    _different_destination(args.output, [args.score])
    score = parse_grid_score(_read_local_bytes(args.score, MAX_SCORE_BYTES))
    plan = score.compile()
    data = encode_sequence(plan)
    digest = sha256(data).hexdigest()
    if args.expected_output_sha256 is not None:
        _sha(args.expected_output_sha256)
        if digest != args.expected_output_sha256:
            raise AudioIntegrityError("compiled sequence digest mismatch")
    _atomic_publish(args.output, data, suffix=".json", overwrite=args.overwrite)
    return {"protocol": "sonumio-grid-compile-v1", "output": str(args.output), "sha256": digest,
            "bars": score.bars, "length_ticks": plan.length_ticks, "ppq": plan.tempo.ppq,
            "patterns": len(plan.patterns), "placements": len(plan.placements),
            "meter_metadata_retained": False}


def _compare(args: argparse.Namespace) -> dict:
    from .sample_project_compare import compare_projects
    from .sample_sequence_preview import FrameRegion
    before = read_bundle(args.before, expected_sha256=args.expected_before_sha256)
    after = read_bundle(args.after, expected_sha256=args.expected_after_sha256)
    region = FrameRegion(*args.region) if args.region is not None else None
    return compare_projects(before, after, region=region).as_dict(details=args.details)


def _asset_edit(args: argparse.Namespace) -> dict:
    from .sample_project_assets import MAX_TRANSACTION_BYTES, apply_asset_edit, parse_asset_edit
    from .sample_sequence_tracks import MAX_SOURCE_BYTES
    data = _read_local_bytes(args.edits, MAX_TRANSACTION_BYTES)
    plan = parse_asset_edit(data)
    bundle = read_bundle(args.bundle, expected_sha256=args.expected_sha256)
    bindings = _bindings(args.source, {source.name for source in plan.new_assets})
    _different_destination(args.output, [args.bundle, args.edits, *bindings.values()])
    if plan.base_bundle_sha256 != bundle.archive_sha256:
        raise AudioIntegrityError("asset edit base bundle digest mismatch")
    from .sample_project_edit import project_digest
    if plan.base_project_sha256 != project_digest(bundle.project):
        raise AudioIntegrityError("asset edit base project digest mismatch")
    if sum(s.spec.byte_count for s in (*bundle.project.sources, *plan.new_assets)) > MAX_SOURCE_BYTES:
        raise AudioLimitError("asset edit input exceeds combined source byte budget")
    if {s.name for s in bundle.project.sources} & set(bindings):
        raise SequenceError("new assets must not overwrite existing source identifiers")
    sources = {identity.name: _read_source(bindings[identity.name], identity) for identity in plan.new_assets}
    result = apply_asset_edit(bundle, data, sources)
    render = result.project.render(result.sources)
    published = publish_bundle(args.output, result.project, result.sources,
                               expected_sha256=args.expected_output_sha256, overwrite=args.overwrite)
    return {**result.summary(), "archive_sha256": published.sha256, "output": str(published.path),
            "frames": render.audio.frames, "event_count": render.report.event_count}


def _preview(args: argparse.Namespace) -> dict:
    from .sample_preview_io import MAX_PREVIEW_JSON, parse_preview_options
    from .sample_preview_export import ExportSettings, publish_preview_archive
    _different_destination(args.output, [args.bundle, args.options])
    bundle = read_bundle(args.bundle, expected_sha256=args.expected_sha256)
    options = parse_preview_options(_read_local_bytes(args.options, MAX_PREVIEW_JSON))
    settings = ExportSettings(bits=args.bits, headroom_db=args.headroom_db,
                              allow_clipping=args.allow_clipping, dither_seed=args.dither_seed)
    result = publish_preview_archive(args.output, bundle, options, settings,
                                     expected_sha256=args.expected_output_sha256, overwrite=args.overwrite)
    return {**result.summary(), "output": str(args.output)}


def _verify_preview(args: argparse.Namespace) -> dict:
    from .sample_preview_export import read_preview_archive
    if args.expected_project_sha256 is not None and args.project is None:
        raise SequenceError("expected project checksum requires --project")
    replay = read_bundle(args.project, expected_sha256=args.expected_project_sha256) if args.project else None
    result = read_preview_archive(args.archive, expected_sha256=args.expected_sha256, replay_bundle=replay)
    return result.summary()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect-source", help="derive a manifest source identity from WAV")
    inspect.add_argument("wav", type=Path)
    inspect.add_argument("--name", required=True)
    inspect.set_defaults(handler=_inspect_source)
    pack = commands.add_parser("pack", help="bind explicitly supplied WAVs into a project bundle")
    pack.add_argument("manifest", type=Path)
    pack.add_argument("--source", action="append", default=[], metavar="NAME=PATH")
    pack.add_argument("--output", type=Path, required=True)
    pack.add_argument("--expected-output-sha256")
    pack.add_argument("--overwrite", action="store_true")
    pack.set_defaults(handler=_pack)
    verify = commands.add_parser("verify", help="verify every archive source")
    verify.add_argument("bundle", type=Path)
    verify.add_argument("--expected-sha256")
    verify.add_argument("--compile", action="store_true")
    verify.add_argument("--timeline", action="store_true", help="validate render geometry and report resource estimates")
    verify.add_argument("--voices", action="store_true", help="include individual voice intervals in the timeline")
    verify.add_argument("--render", action="store_true", help="also render and report PCM measurements")
    verify.set_defaults(handler=_verify)
    edit = commands.add_parser("edit", help="apply an atomic manifest edit transaction to a new bundle")
    edit.add_argument("bundle", type=Path)
    edit.add_argument("edits", type=Path)
    edit.add_argument("--output", type=Path, required=True)
    edit.add_argument("--expected-sha256")
    edit.add_argument("--expected-output-sha256")
    edit.add_argument("--overwrite", action="store_true")
    edit.set_defaults(handler=_edit)
    render = commands.add_parser("render", help="render verified bundle to local PCM WAV")
    render.add_argument("bundle", type=Path)
    render.add_argument("--output", type=Path, required=True)
    render.add_argument("--expected-sha256")
    render.add_argument("--expected-output-sha256")
    render.add_argument("--bits", type=int, choices=(8, 16, 24, 32), default=24)
    render.add_argument("--headroom-db", type=float, default=0.)
    render.add_argument("--dither-seed", type=int)
    render.add_argument("--allow-clipping", action="store_true")
    render.add_argument("--overwrite", action="store_true")
    render.set_defaults(handler=_render)
    transport = commands.add_parser("transport", help="execute deterministic offline playback, seek and loop operations")
    transport.add_argument("bundle", type=Path)
    transport.add_argument("options", type=Path)
    transport.add_argument("script", type=Path)
    transport.add_argument("--expected-sha256")
    _audition_options(transport)
    transport.set_defaults(handler=_transport)
    metronome = commands.add_parser("metronome", help="compile or render a meter-aware analytic click track")
    metronome.add_argument("score", type=Path)
    metronome.add_argument("--options", type=Path)
    metronome.add_argument("--sample-rate", type=int, default=24000)
    metronome.add_argument("--region", nargs=2, type=int, metavar=("START_FRAME","STOP_FRAME"))
    metronome.add_argument("--schedule-only", action="store_true")
    metronome.add_argument("--events", action="store_true")
    _audition_options(metronome)
    metronome.set_defaults(handler=_metronome)
    waveform = commands.add_parser("waveform", help="measure master and optional stem waveform envelopes in bounded blocks")
    waveform.add_argument("bundle", type=Path)
    waveform.add_argument("options", type=Path)
    waveform.add_argument("--expected-sha256")
    waveform.add_argument("--bins", type=int, default=256)
    waveform.add_argument("--block-frames", type=int, default=8192)
    waveform.add_argument("--summary-only", action="store_true")
    waveform.set_defaults(handler=_waveform)
    batch = commands.add_parser("batch-preview", help="estimate or atomically render a batch of verified previews")
    batch.add_argument("bundle", type=Path)
    batch.add_argument("plan", type=Path)
    batch.add_argument("--expected-sha256")
    batch.add_argument("--output", type=Path)
    batch.add_argument("--estimate-only", action="store_true")
    batch.add_argument("--expected-output-sha256")
    batch.add_argument("--overwrite", action="store_true")
    batch.set_defaults(handler=_batch_preview)
    verify_batch = commands.add_parser("verify-batch", help="verify every nested preview and optionally replay all jobs")
    verify_batch.add_argument("archive", type=Path)
    verify_batch.add_argument("--expected-sha256")
    verify_batch.add_argument("--project", type=Path)
    verify_batch.add_argument("--expected-project-sha256")
    verify_batch.set_defaults(handler=_verify_batch)
    select_batch = commands.add_parser("select-batch", help="export one verified nested preview archive")
    select_batch.add_argument("archive", type=Path)
    select_batch.add_argument("--job", required=True)
    select_batch.add_argument("--expected-sha256")
    _history_output(select_batch)
    select_batch.set_defaults(handler=_select_batch)
    history_init = commands.add_parser("history-init", help="create a content-addressed project revision history")
    history_init.add_argument("bundle", type=Path)
    history_init.add_argument("--expected-sha256")
    history_init.add_argument("--note", default="")
    _history_output(history_init)
    history_init.set_defaults(handler=_history_init)
    history_commit = commands.add_parser("history-commit", help="append a verified project as a new revision")
    history_commit.add_argument("history", type=Path)
    history_commit.add_argument("bundle", type=Path)
    history_commit.add_argument("--expected-sha256")
    history_commit.add_argument("--expected-bundle-sha256")
    history_commit.add_argument("--expected-head")
    history_commit.add_argument("--note", default="")
    _history_output(history_commit)
    history_commit.set_defaults(handler=_history_commit)
    history_switch = commands.add_parser("history-switch", help="checkout, undo, redo or append a revert revision")
    history_switch.add_argument("history", type=Path)
    history_switch.add_argument("--expected-sha256")
    history_switch.add_argument("--expected-head")
    choices = history_switch.add_mutually_exclusive_group(required=True)
    choices.add_argument("--revision")
    choices.add_argument("--undo", action="store_true")
    choices.add_argument("--redo", nargs="?", const="auto")
    choices.add_argument("--revert")
    history_switch.add_argument("--note", default="")
    _history_output(history_switch)
    history_switch.set_defaults(handler=_history_switch)
    history_log = commands.add_parser("history-log", help="verify and show project history graph")
    history_log.add_argument("history", type=Path)
    history_log.add_argument("--expected-sha256")
    history_log.set_defaults(handler=_history_log)
    history_export = commands.add_parser("history-export", help="export an ordinary project bundle from a revision")
    history_export.add_argument("history", type=Path)
    history_export.add_argument("--revision")
    history_export.add_argument("--expected-sha256")
    _history_output(history_export)
    history_export.set_defaults(handler=_history_export)
    author = commands.add_parser("author", help="compile a draft or grid score and bind local WAV sources")
    author.add_argument("draft", type=Path)
    author.add_argument("--source", action="append", default=[], metavar="NAME=PATH")
    author.add_argument("--output", type=Path, required=True)
    author.add_argument("--expected-output-sha256")
    author.add_argument("--overwrite", action="store_true")
    author.set_defaults(handler=_author)
    grid = commands.add_parser("compile-grid", help="compile a meter-aware grid score to a tick sequence")
    grid.add_argument("score", type=Path)
    grid.add_argument("--output", type=Path, required=True)
    grid.add_argument("--expected-output-sha256")
    grid.add_argument("--overwrite", action="store_true")
    grid.set_defaults(handler=_compile_grid)
    compare = commands.add_parser("compare", help="compare project manifests, scheduled voices and optional PCM region")
    compare.add_argument("before", type=Path)
    compare.add_argument("after", type=Path)
    compare.add_argument("--expected-before-sha256")
    compare.add_argument("--expected-after-sha256")
    compare.add_argument("--region", nargs=2, type=int, metavar=("START_FRAME", "STOP_FRAME"))
    compare.add_argument("--details", action="store_true")
    compare.set_defaults(handler=_compare)
    asset_edit = commands.add_parser("asset-edit", help="apply source-aware transaction with explicit WAV bindings")
    asset_edit.add_argument("bundle", type=Path)
    asset_edit.add_argument("edits", type=Path)
    asset_edit.add_argument("--source", action="append", default=[], metavar="NAME=PATH")
    asset_edit.add_argument("--output", type=Path, required=True)
    asset_edit.add_argument("--expected-sha256")
    asset_edit.add_argument("--expected-output-sha256")
    asset_edit.add_argument("--overwrite", action="store_true")
    asset_edit.set_defaults(handler=_asset_edit)
    preview = commands.add_parser("preview", help="export region master and optional WAV stems to verified ZIP")
    preview.add_argument("bundle", type=Path)
    preview.add_argument("options", type=Path)
    preview.add_argument("--output", type=Path, required=True)
    preview.add_argument("--expected-sha256")
    preview.add_argument("--expected-output-sha256")
    preview.add_argument("--bits", type=int, choices=(8, 16, 24, 32), default=24)
    preview.add_argument("--headroom-db", type=float, default=0.)
    preview.add_argument("--dither-seed", type=int)
    preview.add_argument("--allow-clipping", action="store_true")
    preview.add_argument("--overwrite", action="store_true")
    preview.set_defaults(handler=_preview)
    verify_preview = commands.add_parser("verify-preview", help="verify WAV member geometry and optionally replay exact render")
    verify_preview.add_argument("archive", type=Path)
    verify_preview.add_argument("--expected-sha256")
    verify_preview.add_argument("--project", type=Path, help="original project bundle for byte-exact replay")
    verify_preview.add_argument("--expected-project-sha256")
    verify_preview.set_defaults(handler=_verify_preview)
    from .sample_mix_cli import add_mix_commands
    add_mix_commands(commands)
    args = parser.parse_args(argv)
    try:
        report = args.handler(args)
        print(json.dumps(report, sort_keys=True, allow_nan=False))
        return 0
    except (OSError, SequenceError, AudioContractError) as exc:
        print(f"sample project failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
