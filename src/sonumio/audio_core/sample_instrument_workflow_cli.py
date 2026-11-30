"""CLI adapters for instrument history, interchange and delivery workflows.

Keep filesystem decisions in this thin layer. Every mutation uses a separate
explicit output destination, optional expected output checksum, and the
underlying verified atomic publication helper. A conflict inspection is not
an implicit write or a partially merged project.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from .errors import AudioIntegrityError
from .sample_instrument_bundle import read_instrument_bundle, publish_instrument_bundle
from .sample_instrument_history import (checkout_instrument_branch, commit_instrument_revision,
    create_instrument_branch, delete_instrument_branch, init_instrument_history,
    merge_instrument_branch, prune_instrument_history, redo_instrument_revision,
    revert_instrument_revision, undo_instrument_revision)
from .sample_instrument_history_io import publish_instrument_history, read_instrument_history
from .sample_instrument_merge import merge_instrument_projects, MAX_MERGE_CONFLICTS
from .sample_instrument_tuning import MAX_SCALE_BYTES, apply_program_tuning, build_tuning, parse_keyboard_map, parse_scala_scale
from .sample_project_cli import _different_destination
from .sample_sequence import SequenceError
from .sample_sequence_bundle import _atomic_publish, _read_local_bytes
from .sample_sequence_project import _decode, _sha

MAX_RESOLUTION_BYTES = 256 * 1024


def _read_resolutions(path):
    if path is None:
        return None
    obj = _decode(_read_local_bytes(path, MAX_RESOLUTION_BYTES))
    if type(obj) is not dict or len(obj) > MAX_MERGE_CONFLICTS:
        raise SequenceError('resolution file must be a bounded path-to-choice JSON object')
    return obj


def _read_history(args):
    return read_instrument_history(args.history, expected_sha256=args.expected_sha256)


def _publish_history(args, history, **metadata):
    published = publish_instrument_history(args.output, history, expected_sha256=args.expected_output_sha256,
                                           overwrite=args.overwrite)
    return {**published.summary(), 'output': str(args.output), **metadata}


def _history_init(args):
    _different_destination(args.output, [args.bundle])
    bundle = read_instrument_bundle(args.bundle, expected_sha256=args.expected_sha256)
    return _publish_history(args, init_instrument_history(bundle, branch=args.branch, note=args.note))


def _history_log(args):
    return _read_history(args).summary(include_revisions=args.revisions)


def _history_commit(args):
    _different_destination(args.output, [args.history, args.bundle])
    history = _read_history(args).history
    bundle = read_instrument_bundle(args.bundle, expected_sha256=args.expected_bundle_sha256)
    updated = commit_instrument_revision(history, bundle, expected_head=args.expected_head, note=args.note)
    return _publish_history(args, updated)


def _history_branch(args):
    _different_destination(args.output, [args.history])
    history = _read_history(args).history
    updated = create_instrument_branch(history, args.name, expected_head=args.expected_head,
                                       start=args.start_revision, checkout=args.checkout)
    return _publish_history(args, updated)


def _history_checkout(args):
    _different_destination(args.output, [args.history])
    updated = checkout_instrument_branch(_read_history(args).history, args.name, expected_head=args.expected_head)
    return _publish_history(args, updated)


def _history_delete(args):
    _different_destination(args.output, [args.history])
    updated = delete_instrument_branch(_read_history(args).history, args.name, expected_head=args.expected_head,
                                        expected_branch_head=args.expected_branch_head)
    return _publish_history(args, updated)


def _history_move(args):
    _different_destination(args.output, [args.history])
    history = _read_history(args).history
    if args.command == 'history-undo':
        updated = undo_instrument_revision(history, expected_head=args.expected_head)
    elif args.command == 'history-redo':
        updated = redo_instrument_revision(history, expected_head=args.expected_head, child=args.child)
    else:
        updated = revert_instrument_revision(history, args.revision, expected_head=args.expected_head, note=args.note)
    return _publish_history(args, updated)


def _history_prune(args):
    _different_destination(args.output, [args.history])
    updated = prune_instrument_history(_read_history(args).history, expected_head=args.expected_head,
                                       expected_unreachable=tuple(args.unreachable))
    return _publish_history(args, updated)


def _history_merge(args):
    _different_destination(args.output, [args.history, *([args.resolutions] if args.resolutions else [])])
    result = merge_instrument_branch(_read_history(args).history, args.name, expected_head=args.expected_head,
        expected_incoming=args.expected_incoming, note=args.note, base=args.base_revision,
        resolutions=_read_resolutions(args.resolutions))
    if result.status == 'conflict':
        return {**result.summary(), 'published': False}
    return _publish_history(args, result.history, merge=result.summary(), published=True)


def _history_extract(args):
    _different_destination(args.output, [args.history])
    history = _read_history(args).history
    revision = history.revision(args.revision)
    checked = publish_instrument_bundle(args.output, revision.project, history.sources(revision.id),
        expected_sha256=args.expected_output_sha256, overwrite=args.overwrite)
    return {**checked.summary(), 'revision': revision.id, 'output': str(args.output)}


def _merge(args):
    paths = [args.base, args.left, args.right, *([args.resolutions] if args.resolutions else [])]
    if args.output is not None:
        _different_destination(args.output, paths)
    elif args.expected_output_sha256 is not None or args.overwrite:
        raise SequenceError('output checksum and overwrite require an output path')
    base, left, right = (read_instrument_bundle(p) for p in paths[:3])
    result = merge_instrument_projects(base, left, right, expected_base_sha256=args.expected_base,
        expected_left_sha256=args.expected_left, expected_right_sha256=args.expected_right,
        resolutions=_read_resolutions(args.resolutions))
    summary = result.summary()
    if not result.ready or args.output is None:
        return {**summary, 'published': False}
    checked = publish_instrument_bundle(args.output, result.project, result.sources,
        expected_sha256=args.expected_output_sha256, overwrite=args.overwrite)
    return {**summary, 'archive_sha256': checked.archive_sha256, 'output': str(args.output), 'published': True}


def _tuning(args):
    scale = parse_scala_scale(_read_local_bytes(args.scale, MAX_SCALE_BYTES))
    mapping = parse_keyboard_map(_read_local_bytes(args.mapping, MAX_SCALE_BYTES)) if args.mapping else None
    return build_tuning(scale, mapping, extrapolate=args.extrapolate)


def _tuning_inspect(args):
    return _tuning(args).summary()


def _tuning_apply(args):
    _different_destination(args.output, [args.bundle, args.scale, *([args.mapping] if args.mapping else [])])
    bundle = read_instrument_bundle(args.bundle, expected_sha256=args.expected_sha256)
    table = _tuning(args)
    project = apply_program_tuning(bundle.project, args.program, table, expected_project_sha256=args.expected_project)
    checked = publish_instrument_bundle(args.output, project, bundle.sources,
        expected_sha256=args.expected_output_sha256, overwrite=args.overwrite)
    return {**checked.summary(), 'output': str(args.output), 'tuning': table.summary()}


def _sf2_inspect(args):
    from .sample_instrument_sf2 import MAX_SF2_BYTES, parse_soundfont
    data = _read_local_bytes(args.soundfont, MAX_SF2_BYTES)
    if args.expected_sha256 is not None:
        _sha(args.expected_sha256)
        if sha256(data).hexdigest() != args.expected_sha256:
            raise AudioIntegrityError('SoundFont source checksum mismatch')
    return parse_soundfont(data).summary(include_samples=args.samples)


def _sf2_import(args):
    from .sample_instrument_sf2 import MAX_SF2_BYTES
    from .sample_instrument_sf2_import import MAX_PLAN_BYTES, import_soundfont, parse_soundfont_import
    from .sample_instrument_library import publish_bank_library
    _different_destination(args.output, [args.soundfont, args.plan])
    plan = parse_soundfont_import(_read_local_bytes(args.plan, MAX_PLAN_BYTES))
    result = import_soundfont(_read_local_bytes(args.soundfont, MAX_SF2_BYTES), plan)
    checked = publish_bank_library(args.output, result.selection,
        expected_sha256=args.expected_output_sha256, overwrite=args.overwrite)
    return {**checked.summary(), 'conversion': result.summary(include_zones=args.zones), 'output': str(args.output)}


def _sfz_inspect(args):
    from .sample_instrument_sfz import MAX_SFZ_BYTES, parse_sfz
    raw = _read_local_bytes(args.sfz, MAX_SFZ_BYTES)
    if args.expected_sha256 is not None:
        _sha(args.expected_sha256)
        if sha256(raw).hexdigest() != args.expected_sha256:
            raise AudioIntegrityError('SFZ source checksum mismatch')
    return parse_sfz(raw).summary()


def _sfz_import(args):
    from .sample_instrument_sfz import MAX_SFZ_BYTES
    from .sample_instrument_sfz_import import MAX_PLAN_BYTES, parse_sfz_import, import_sfz
    from .sample_instrument_library import publish_bank_library
    from .sample_project_cli import _bindings, _read_source
    plan = parse_sfz_import(_read_local_bytes(args.plan, MAX_PLAN_BYTES))
    bindings = _bindings(args.source, {i.name for i in plan.identities})
    _different_destination(args.output, [args.sfz, args.plan, *bindings.values()])
    raw = _read_local_bytes(args.sfz, MAX_SFZ_BYTES)
    if sha256(raw).hexdigest() != plan.source_sha256:
        raise AudioIntegrityError('SFZ source checksum mismatch')
    sources = {i.name: _read_source(bindings[i.name], i) for i in plan.identities}
    result = import_sfz(raw, plan, sources)
    checked = publish_bank_library(args.output, result.selection,
        expected_sha256=args.expected_output_sha256, overwrite=args.overwrite)
    return {**checked.summary(), 'conversion': result.summary(), 'output': str(args.output)}


def _wav_metadata_inspect(args):
    from .sample_instrument_wavmeta import inspect_wav_metadata
    from .waveio import MAX_WAV_BYTES
    return inspect_wav_metadata(_read_local_bytes(args.wav, MAX_WAV_BYTES),
        expected_sha256=args.expected_sha256).summary()


def _wav_metadata_edit(args):
    from .sample_instrument_wavmeta_io import MAX_EDIT_BYTES, parse_wav_metadata_edit, publish_wav_metadata_edit
    _different_destination(args.output, [args.wav, args.edit])
    edit = parse_wav_metadata_edit(_read_local_bytes(args.edit, MAX_EDIT_BYTES))
    result = publish_wav_metadata_edit(args.wav, args.output, edit,
        expected_sha256=args.expected_output_sha256, overwrite=args.overwrite)
    return {**result.summary(), 'output': str(args.output)}


def _wav_capture(args):
    from .sample_instrument_wavcapture import (MAX_PLAN_BYTES, MAX_CAPTURE_WAV_BYTES,
        parse_metadata_bank_plan, preflight_metadata_capture, import_metadata_bank)
    from .sample_instrument_library import publish_bank_library
    from .sample_project_cli import _bindings
    plan = parse_metadata_bank_plan(_read_local_bytes(args.plan, MAX_PLAN_BYTES))
    bindings = _bindings(args.source, {i.name for i in plan.sources})
    if args.command == 'wav-capture-import':
        _different_destination(args.output, [args.plan, *bindings.values()])
    payloads = {}
    remaining = MAX_CAPTURE_WAV_BYTES
    for source in plan.sources:
        raw = _read_local_bytes(bindings[source.name], remaining)
        if sha256(raw).hexdigest() != source.wav_sha256:
            raise AudioIntegrityError('WAV capture source checksum mismatch')
        payloads[source.name] = raw
        remaining -= len(raw)
    if args.command == 'wav-capture-preflight':
        return preflight_metadata_capture(plan, payloads).summary()
    result = import_metadata_bank(plan, payloads)
    checked = publish_bank_library(args.output, result.selection,
        expected_sha256=args.expected_output_sha256, overwrite=args.overwrite)
    return {**checked.summary(), 'capture': result.summary(), 'output': str(args.output)}


def _bank_select(args):
    from .sample_instrument_library import BankSelection, publish_bank_library, select_bank_programs
    _different_destination(args.output, [args.bundle])
    bundle = read_instrument_bundle(args.bundle, expected_sha256=args.expected_sha256)
    selection = BankSelection(bundle.project.bank, bundle.sources)
    if args.program:
        selection = select_bank_programs(selection, tuple(args.program))
    checked = publish_bank_library(args.output, selection, expected_sha256=args.expected_output_sha256,
                                   overwrite=args.overwrite)
    return {**checked.summary(), 'output': str(args.output)}


def _bank_verify(args):
    from .sample_instrument_library import read_bank_library
    return read_bank_library(args.bank, expected_sha256=args.expected_sha256).summary()


def _name_map(data, label):
    if type(data) is not dict or any(type(k) is not str or type(v) is not str for k, v in data.items()):
        raise SequenceError(f'{label} must be an explicit name map')
    return data


def _bank_merge(args):
    from .sample_instrument_library import merge_banks, publish_bank_library, read_bank_library
    from .sample_sequence_io import _object
    _different_destination(args.output, [args.base, args.incoming, args.mapping])
    mapping = _object(_decode(_read_local_bytes(args.mapping, MAX_RESOLUTION_BYTES)),
        {'programs', 'assets', 'base_bank_sha256', 'incoming_bank_sha256'}, set(), 'bank merge mapping')
    base = read_bank_library(args.base); incoming = read_bank_library(args.incoming)
    result = merge_banks(base.selection, incoming.selection, program_names=_name_map(mapping['programs'], 'programs'),
        asset_names=_name_map(mapping['assets'], 'assets'), expected_base_sha256=mapping['base_bank_sha256'],
        expected_incoming_sha256=mapping['incoming_bank_sha256'])
    checked = publish_bank_library(args.output, result.selection, expected_sha256=args.expected_output_sha256,
                                   overwrite=args.overwrite)
    return {**checked.summary(), 'merge': result.summary(), 'output': str(args.output)}


def _bank_replace(args):
    from .sample_instrument_library import read_bank_library, replace_project_bank
    from .sample_sequence_io import _object
    _different_destination(args.output, [args.bundle, args.bank, args.mapping])
    bundle = read_instrument_bundle(args.bundle, expected_sha256=args.expected_sha256)
    bank = read_bank_library(args.bank)
    mapping = _object(_decode(_read_local_bytes(args.mapping, MAX_RESOLUTION_BYTES)),
        {'parts', 'project_sha256', 'bank_sha256'}, set(), 'bank replacement mapping')
    project = replace_project_bank(bundle.project, bank.selection, part_programs=_name_map(mapping['parts'], 'parts'),
        expected_project_sha256=mapping['project_sha256'], expected_bank_sha256=mapping['bank_sha256'])
    checked = publish_instrument_bundle(args.output, project, bank.selection.sources,
        expected_sha256=args.expected_output_sha256, overwrite=args.overwrite)
    return {**checked.summary(), 'output': str(args.output)}


def _recording(args):
    from .sample_instrument_recording import MAX_RECORDING_BYTES, parse_recording, publish_recording
    _different_destination(args.output, [args.bundle, args.recording])
    bundle = read_instrument_bundle(args.bundle, expected_sha256=args.expected_sha256)
    plan = parse_recording(_read_local_bytes(args.recording, MAX_RECORDING_BYTES))
    report, checked = publish_recording(args.output, bundle, plan,
        expected_sha256=args.expected_output_sha256, overwrite=args.overwrite)
    return {**checked.summary(), 'recording': report.summary(), 'output': str(args.output)}


def _analysis(args):
    from .sample_instrument_analysis import inspect_instrument_score
    bundle = read_instrument_bundle(args.bundle, expected_sha256=args.expected_sha256)
    return inspect_instrument_score(bundle.project, bins=args.bins)


def _batch(args):
    from .sample_instrument_batch import MAX_PLAN_BYTES, estimate_instrument_batch, parse_instrument_batch, publish_instrument_batch
    bundle = read_instrument_bundle(args.bundle, expected_sha256=args.expected_sha256)
    plan = parse_instrument_batch(_read_local_bytes(args.plan, MAX_PLAN_BYTES))
    if args.command == 'batch-estimate':
        rows = estimate_instrument_batch(bundle, plan, block_frames=args.block_frames)
        return {'protocol': 'sonumio-instrument-batch-estimate-v1', 'plan_sha256': plan.sha256,
                'jobs': [asdict(r) for r in rows], 'rendered': False}
    _different_destination(args.output, [args.bundle, args.plan])
    checked = publish_instrument_batch(args.output, bundle, plan, expected_sha256=args.expected_output_sha256,
                                       overwrite=args.overwrite, block_frames=args.block_frames)
    return {**checked.summary(), 'output': str(args.output)}


def _batch_verify(args):
    from .sample_instrument_batch import read_instrument_batch
    if args.bundle is None and args.expected_bundle_sha256 is not None:
        raise SequenceError('expected source checksum requires a replay bundle')
    replay = read_instrument_bundle(args.bundle, expected_sha256=args.expected_bundle_sha256) if args.bundle else None
    return read_instrument_batch(args.archive, expected_sha256=args.expected_sha256,
        replay_bundle=replay, block_frames=args.block_frames).summary()


def _batch_select(args):
    from .sample_instrument_batch import MAX_BATCH_BYTES, select_instrument_job
    _different_destination(args.output, [args.archive])
    payload, record = select_instrument_job(_read_local_bytes(args.archive, MAX_BATCH_BYTES), args.job,
                                            expected_sha256=args.expected_sha256)
    if args.expected_output_sha256 is not None:
        _sha(args.expected_output_sha256)
        if record.sha256 != args.expected_output_sha256:
            raise AudioIntegrityError('selected job checksum mismatch')
    _atomic_publish(args.output, payload, suffix='.zip', overwrite=args.overwrite)
    return {'protocol': 'sonumio-instrument-batch-selection-v1', 'record': asdict(record), 'output': str(args.output)}


def _quality(args):
    from .sample_instrument_quality import MAX_QUALITY_BYTES, inspect_instrument_quality, parse_instrument_quality
    bundle = read_instrument_bundle(args.bundle, expected_sha256=args.expected_sha256)
    policy = parse_instrument_quality(_read_local_bytes(args.policy, MAX_QUALITY_BYTES))
    return inspect_instrument_quality(bundle, policy, block_frames=args.block_frames).as_dict(include_bins=args.include_bins)


def _checked(args):
    from .sample_instrument_archive import InstrumentArchiveOptions
    from .sample_instrument_quality import MAX_QUALITY_BYTES, parse_instrument_quality, publish_checked_instrument
    from .sample_preview_export import ExportSettings
    _different_destination(args.output, [args.bundle, args.policy])
    bundle = read_instrument_bundle(args.bundle, expected_sha256=args.expected_sha256)
    policy = parse_instrument_quality(_read_local_bytes(args.policy, MAX_QUALITY_BYTES))
    settings = ExportSettings(args.bits, args.headroom_db, args.allow_clipping, args.dither_seed)
    options = InstrumentArchiveOptions(policy.region, tuple(sorted(args.part)), args.encoding, settings)
    result = publish_checked_instrument(args.output, bundle, policy, options, block_frames=args.block_frames,
        expected_sha256=args.expected_output_sha256, overwrite=args.overwrite)
    return {**result.summary(), 'output': str(args.output)}


def _bank_condition(args):
    from .sample_instrument_condition import MAX_PLAN_BYTES, condition_bank, parse_condition_plan, preflight_condition
    from .sample_instrument_library import publish_bank_library, read_bank_library
    bank = read_bank_library(args.bank, expected_sha256=args.expected_sha256)
    plan = parse_condition_plan(_read_local_bytes(args.plan, MAX_PLAN_BYTES))
    if args.command == 'bank-condition-preflight':
        return preflight_condition(bank.selection, plan).summary()
    _different_destination(args.output, [args.bank, args.plan])
    result = condition_bank(bank.selection, plan)
    checked = publish_bank_library(args.output, result.selection,
        expected_sha256=args.expected_output_sha256, overwrite=args.overwrite)
    return {**checked.summary(), 'conditioning': result.summary(), 'output': str(args.output)}


def _sfz_export(args):
    from .sample_instrument_library import read_bank_library
    from .sample_instrument_sfz_export import MAX_PLAN_BYTES, parse_sfz_export, preflight_sfz_export, publish_sfz_export
    bank = read_bank_library(args.bank, expected_sha256=args.expected_sha256)
    plan = parse_sfz_export(_read_local_bytes(args.plan, MAX_PLAN_BYTES))
    if args.command == 'sfz-export-preflight':
        prepared = preflight_sfz_export(bank.selection, plan)
        return {**prepared.summary(), 'missing_losses': sorted(set(prepared.required_losses)-set(plan.accepted_losses)),
            'unused_losses': sorted(set(plan.accepted_losses)-set(prepared.required_losses)),
            'ready': (not prepared.clipping_assets or plan.allow_clipping) and plan.accepted_losses == prepared.required_losses}
    _different_destination(args.output, [args.bank, args.plan])
    checked = publish_sfz_export(args.output, bank.selection, plan,
        expected_sha256=args.expected_output_sha256, overwrite=args.overwrite)
    return {**checked.summary(), 'output': str(args.output)}


def _read_sfz_export(args):
    from .sample_instrument_sfz_export import read_sfz_export
    from .sample_instrument_library import read_bank_library
    if args.replay_bank is None and args.expected_bank_sha256 is not None:
        raise SequenceError('expected replay bank checksum requires a replay bank')
    bank = read_bank_library(args.replay_bank, expected_sha256=args.expected_bank_sha256).selection if args.replay_bank else None
    return read_sfz_export(args.archive, expected_sha256=args.expected_sha256, replay=bank)


def _sfz_verify(args):
    return _read_sfz_export(args).summary()


def _sfz_reimport(args):
    from .sample_instrument_library import publish_bank_library
    _different_destination(args.output, [args.archive, *([args.replay_bank] if args.replay_bank else [])])
    checked = _read_sfz_export(args)
    result = publish_bank_library(args.output, checked.selection,
        expected_sha256=args.expected_output_sha256, overwrite=args.overwrite)
    return {**result.summary(), 'source_export': checked.summary(), 'output': str(args.output)}


def _sfz_select(args):
    from .sample_instrument_sfz_export import select_sfz_member
    _different_destination(args.output, [args.archive, *([args.replay_bank] if args.replay_bank else [])])
    checked = _read_sfz_export(args)
    payload = select_sfz_member(checked, args.member)
    digest = sha256(payload).hexdigest()
    if args.expected_output_sha256 is not None:
        _sha(args.expected_output_sha256)
        if digest != args.expected_output_sha256:
            raise AudioIntegrityError('selected SFZ member checksum mismatch')
    _atomic_publish(args.output, payload, suffix=Path(args.member).suffix, overwrite=args.overwrite)
    return {'protocol': 'sonumio-sfz-member-selection-v1', 'archive_sha256': checked.archive_sha256,
        'member': args.member, 'member_sha256': digest, 'bytes_written': len(payload), 'output': str(args.output)}


def _instrument_compare(args):
    from .sample_instrument_compare import MAX_PLAN_BYTES, compare_instrument_audio, parse_comparison_plan, preflight_comparison
    before = read_instrument_bundle(args.before, expected_sha256=args.expected_before_sha256)
    after = read_instrument_bundle(args.after, expected_sha256=args.expected_after_sha256)
    plan = parse_comparison_plan(_read_local_bytes(args.plan, MAX_PLAN_BYTES))
    if args.command == 'compare-preflight':
        return preflight_comparison(before, after, plan, block_frames=args.block_frames).summary()
    if args.command == 'compare-audio':
        return compare_instrument_audio(before, after, plan, block_frames=args.block_frames).summary(detail_limit=args.details)
    from .sample_instrument_null import export_instrument_null
    from .sample_preview_export import ExportSettings
    _different_destination(args.output, [args.before, args.after, args.plan])
    settings = ExportSettings(args.bits, args.headroom_db, args.allow_clipping, args.dither_seed)
    return export_instrument_null(args.output, before, after, plan, stream=args.stream,
        gain_db=args.gain_db, settings=settings, block_frames=args.block_frames,
        expected_sha256=args.expected_output_sha256, overwrite=args.overwrite).summary()


def _bank_audit(args):
    from .sample_instrument_audit import MAX_PLAN_BYTES, audit_bank, parse_bank_audit, preflight_bank_audit
    from .sample_instrument_library import read_bank_library
    bank = read_bank_library(args.bank, expected_sha256=args.expected_sha256)
    policy = parse_bank_audit(_read_local_bytes(args.policy, MAX_PLAN_BYTES))
    if args.command == 'bank-audit-preflight':
        return preflight_bank_audit(bank.selection, policy).summary()
    return audit_bank(bank.selection, policy, include_spans=args.spans).summary(details=args.details, include_spans=args.spans)


def _bank_audition(args):
    from .sample_instrument_audition import MAX_PLAN_BYTES, inspect_audition, parse_audition_plan, prepare_audition
    from .sample_instrument_library import read_bank_library
    bank = read_bank_library(args.bank, expected_sha256=args.expected_sha256)
    plan = parse_audition_plan(_read_local_bytes(args.plan, MAX_PLAN_BYTES))
    prepared = prepare_audition(bank.selection, plan)
    if args.command == 'bank-audition-preflight':
        return prepared.summary(include_trials=args.trials)
    report = inspect_audition(prepared)
    if args.command == 'bank-audition':
        return {**report.summary(include_probes=args.probes), 'report_sha256': report.digest}
    _different_destination(args.output, [args.bank, args.plan])
    # Keep the authored test performance editable, even when a numerical
    # threshold fails. The caller explicitly chooses whether to gate it.
    if args.require_pass and not report.passed:
        return {**report.summary(), 'published': False, 'report_sha256': report.digest}
    checked = publish_instrument_bundle(args.output, prepared.project, prepared.sources,
        expected_sha256=args.expected_output_sha256, overwrite=args.overwrite)
    return {**checked.summary(), 'audition': report.summary(), 'report_sha256': report.digest,
            'output': str(args.output), 'published': True}


def register_workflow_commands(commands, _input, _output, _quantization):

    def command(name, help_text, handler):
        parser = commands.add_parser(name, help=help_text)
        parser.set_defaults(handler=handler)
        return parser

    def history_command(name, help_text, handler, *, mutation=False):
        parser = command(name, help_text, handler)
        parser.add_argument('history', type=Path)
        parser.add_argument('--expected-sha256', required=mutation)
        if mutation:
            parser.add_argument('--expected-head', required=True)
            _output(parser)
        return parser

    def bundle_command(name, help_text, handler, *, output=False):
        parser = command(name, help_text, handler)
        _input(parser)
        if output:
            _output(parser)
        return parser

    p = bundle_command('history-init', 'create an immutable instrument revision archive', _history_init, output=True)
    p.add_argument('--branch', default='main'); p.add_argument('--note', default='')
    p = history_command('history-log', 'verify and inspect an instrument revision graph', _history_log)
    p.add_argument('--revisions', action='store_true')
    p = history_command('history-commit', 'append a verified project revision', _history_commit, mutation=True)
    p.add_argument('bundle', type=Path); p.add_argument('--expected-bundle-sha256', required=True); p.add_argument('--note', default='')
    p = history_command('history-branch', 'create a named revision reference', _history_branch, mutation=True)
    p.add_argument('name'); p.add_argument('--start-revision'); p.add_argument('--checkout', action='store_true')
    p = history_command('history-checkout', 'select an existing instrument branch', _history_checkout, mutation=True)
    p.add_argument('name')
    p = history_command('history-delete-branch', 'delete an inactive branch without removing revisions', _history_delete, mutation=True)
    p.add_argument('name'); p.add_argument('--expected-branch-head', required=True)
    history_command('history-undo', 'move active branch to its first parent', _history_move, mutation=True)
    p = history_command('history-redo', 'move active branch to an explicit or unique child', _history_move, mutation=True)
    p.add_argument('--child')
    p = history_command('history-revert', 'append a prior revision as a new commit', _history_move, mutation=True)
    p.add_argument('revision'); p.add_argument('--note', default='')
    p = history_command('history-prune', 'explicitly remove exactly the listed unreachable revisions', _history_prune, mutation=True)
    p.add_argument('--unreachable', action='append', default=[])
    p = history_command('history-merge', 'merge another branch with explicit conflict resolution', _history_merge, mutation=True)
    p.add_argument('name'); p.add_argument('--expected-incoming', required=True); p.add_argument('--base-revision')
    p.add_argument('--resolutions', type=Path); p.add_argument('--note', default='')
    p = history_command('history-extract', 'publish a selected verified revision as an instrument project', _history_extract)
    p.add_argument('--revision'); _output(p)
    p = command('merge', 'inspect or publish a three-way instrument project merge', _merge)
    for name in ('base', 'left', 'right'):
        p.add_argument(name, type=Path); p.add_argument(f'--expected-{name}', required=True)
    p.add_argument('--resolutions', type=Path); p.add_argument('--output', type=Path)
    p.add_argument('--expected-output-sha256'); p.add_argument('--overwrite', action='store_true')

    def tuning_arguments(parser):
        parser.add_argument('scale', type=Path); parser.add_argument('--mapping', type=Path)
        parser.add_argument('--extrapolate', action='store_true')
    tuning_arguments(command('tuning-inspect', 'inspect a Scala scale and keyboard map', _tuning_inspect))
    p = bundle_command('tuning-apply', 'apply an explicit source-bound program tuning', _tuning_apply, output=True)
    tuning_arguments(p); p.add_argument('--program', required=True); p.add_argument('--expected-project', required=True)
    p = command('sf2-inspect', 'inspect a bounded local SoundFont bank', _sf2_inspect)
    p.add_argument('soundfont', type=Path); p.add_argument('--expected-sha256'); p.add_argument('--samples', action='store_true')
    p = command('sf2-import', 'convert explicitly mapped SoundFont presets to an instrument bank', _sf2_import)
    p.add_argument('soundfont', type=Path); p.add_argument('plan', type=Path); p.add_argument('--zones', action='store_true'); _output(p)
    p = command('sfz-inspect', 'inspect bounded SFZ text without resolving sample paths', _sfz_inspect)
    p.add_argument('sfz', type=Path); p.add_argument('--expected-sha256')
    p = command('sfz-import', 'import an explicitly source-bound SFZ subset', _sfz_import)
    p.add_argument('sfz', type=Path); p.add_argument('plan', type=Path)
    p.add_argument('--source', action='append', default=[]); _output(p)
    p = command('wav-metadata-inspect', 'inspect sampler loops and cue metadata', _wav_metadata_inspect)
    p.add_argument('wav', type=Path); p.add_argument('--expected-sha256')
    p = command('wav-metadata-edit', 'rewrite selected metadata without modifying PCM', _wav_metadata_edit)
    p.add_argument('wav', type=Path); p.add_argument('edit', type=Path); _output(p)
    for name, help_text in (('wav-capture-preflight', 'resolve sample markers before allocating PCM'),
                            ('wav-capture-import', 'author a verified bank from WAV marker geometry')):
        p = command(name, help_text, _wav_capture)
        p.add_argument('plan', type=Path); p.add_argument('--source', action='append', default=[])
        if name == 'wav-capture-import':
            _output(p)
    p = bundle_command('bank-select', 'export selected programs as a reusable bank', _bank_select, output=True)
    p.add_argument('--program', action='append', default=[])
    p = command('bank-verify', 'verify a standalone source-bound bank', _bank_verify)
    p.add_argument('bank', type=Path); p.add_argument('--expected-sha256')
    p = command('bank-merge', 'merge two banks using explicit asset and program name maps', _bank_merge)
    p.add_argument('base', type=Path); p.add_argument('incoming', type=Path); p.add_argument('mapping', type=Path); _output(p)
    p = bundle_command('bank-replace', 'rebind project parts to a verified bank', _bank_replace, output=True)
    p.add_argument('bank', type=Path); p.add_argument('mapping', type=Path)
    p = bundle_command('recording-import', 'compile an offline captured performance', _recording, output=True)
    p.add_argument('recording', type=Path)
    p = bundle_command('score-analysis', 'inspect note and compiled voice occupancy', _analysis)
    p.add_argument('--bins', type=int, default=64)
    for name, write in (('batch-estimate', False), ('batch-render', True)):
        p = bundle_command(name, 'preflight instrument delivery jobs' if not write else 'render all delivery jobs atomically', _batch, output=write)
        p.add_argument('plan', type=Path); p.add_argument('--block-frames', type=int, default=4096)
    p = command('batch-verify', 'verify and optionally replay a delivery batch', _batch_verify)
    p.add_argument('archive', type=Path); p.add_argument('--expected-sha256'); p.add_argument('--bundle', type=Path)
    p.add_argument('--expected-bundle-sha256'); p.add_argument('--block-frames', type=int, default=4096)
    p = command('batch-select', 'publish a selected verified delivery job', _batch_select)
    p.add_argument('archive', type=Path); p.add_argument('job'); p.add_argument('--expected-sha256'); _output(p)
    p = bundle_command('quality-inspect', 'evaluate numerical delivery policy', _quality)
    p.add_argument('policy', type=Path); p.add_argument('--include-bins', action='store_true'); p.add_argument('--block-frames', type=int, default=4096)
    p = bundle_command('quality-publish', 'publish an archive only when every selected stream passes policy', _checked, output=True)
    p.add_argument('policy', type=Path); p.add_argument('--part', action='append', default=[])
    p.add_argument('--encoding', choices=('wav','float32'), default='wav'); p.add_argument('--block-frames', type=int, default=4096)
    _quantization(p)

    for name, help_text, handler, plan_name, output in (
        ('bank-condition-preflight', 'validate source conditioning geometry and resource bounds', _bank_condition, 'plan', False),
        ('bank-condition', 'condition selected bank sources without modifying the original bank', _bank_condition, 'plan', True),
        ('sfz-export-preflight', 'inspect supported SFZ export geometry and required conversion acknowledgements', _sfz_export, 'plan', False),
        ('sfz-export', 'publish portable SFZ programs and verified integer PCM samples', _sfz_export, 'plan', True),
        ('bank-audit-preflight', 'estimate bank coverage and signal audit work', _bank_audit, 'policy', False),
        ('bank-audit', 'measure bank coverage, pitch limits, region signals and loop discontinuities', _bank_audit, 'policy', False)):
        p = command(name, help_text, handler)
        p.add_argument('bank', type=Path); p.add_argument(plan_name, type=Path); p.add_argument('--expected-sha256')
        if output:
            _output(p)
        if name == 'bank-audit':
            p.add_argument('--details', type=int, default=64); p.add_argument('--spans', action='store_true')
    for name, handler, text in (
        ('sfz-export-verify', _sfz_verify, 'verify SFZ export checksums and optionally replay original bank'),
        ('sfz-export-reimport', _sfz_reimport, 'publish verified reimported SFZ bank'),
        ('sfz-export-select', _sfz_select, 'select one verified SFZ text, WAV or manifest member')):
        p = command(name, text, handler)
        p.add_argument('archive', type=Path); p.add_argument('--expected-sha256')
        p.add_argument('--replay-bank', type=Path); p.add_argument('--expected-bank-sha256')
        if name != 'sfz-export-verify':
            _output(p)
        if name == 'sfz-export-select':
            p.add_argument('member')
    for name, text in (
        ('compare-preflight', 'validate explicit frame alignment and combined render budget'),
        ('compare-audio', 'compare two instrument manifests, schedules and numerical audio'),
        ('compare-null-wav', 'publish signed after-minus-before residual WAV')):
        p = command(name, text, _instrument_compare)
        p.add_argument('before', type=Path); p.add_argument('after', type=Path); p.add_argument('plan', type=Path)
        p.add_argument('--expected-before-sha256'); p.add_argument('--expected-after-sha256')
        p.add_argument('--block-frames', type=int, default=4096)
        if name == 'compare-audio':
            p.add_argument('--details', type=int, default=0)
        elif name == 'compare-null-wav':
            p.add_argument('--stream', default='master'); p.add_argument('--gain-db', type=float, default=0.)
            _output(p); _quantization(p)

    for name, text in (
        ('bank-audition-preflight', 'compile isolated keyboard and velocity probe regions'),
        ('bank-audition', 'measure actual rendered note attacks, releases and round-robin trials'),
        ('bank-audition-project', 'export the editable verified audition performance')):
        p = command(name, text, _bank_audition)
        p.add_argument('bank', type=Path)
        p.add_argument('plan', type=Path)
        p.add_argument('--expected-sha256')
        if name == 'bank-audition-preflight':
            p.add_argument('--trials', action='store_true')
        elif name == 'bank-audition':
            p.add_argument('--probes', action='store_true')
        else:
            _output(p)
            p.add_argument('--require-pass', action='store_true')
