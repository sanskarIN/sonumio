"""Immutable slot editing and transaction integrity regression tests."""
from dataclasses import replace
from hashlib import sha256
import json

import numpy as np
import pytest

from sonumio.audio_core.sample_bank import BankSlice
from sonumio.audio_core.sample_bank_edit import (
    ProjectCommand, ProjectTransaction, TRANSACTION_SCHEMA, apply_transaction,
    copy_slot, encode_transaction, insert_slot, parse_transaction, remove_slots,
    rename_source, reorder_slots, replace_slot, replace_source, retarget_step,
    set_output, set_source_gain,
)
from sonumio.audio_core.sample_bank_project import (
    ExportFormat, FileSource, encode_project, load_project,
    project_sha256, render_project,
)
from sonumio.audio_core.sample_bank_sequence import SequenceError
from sonumio.audio_core.sample_bank_sequence_io import canonical_bytes
from sonumio.audio_core.sample_slicer import SampleSlice
from test_audio_core_sample_bank_project import project_files, write_source


def commands(project, *records, expected=None):
    return ProjectTransaction(project_sha256(project),
                              tuple(ProjectCommand.create(record) for record in records),
                              expected)


def indices(project):
    return tuple(step.slice_index for pattern in project.arrangement.patterns for step in pattern.steps)


def render(project, path, sources):
    path.write_bytes(encode_project(project))
    return render_project(load_project(path, bindings=sources))


def test_reorder_preserves_audio_and_step_ids(project_files):
    original, path, sources = project_files
    before = render(original, path, sources)
    reordered = reorder_slots(original, (1, 0))
    assert indices(original) == (0, 1)
    assert indices(reordered) == (1, 0)
    after = render(reordered, path, sources)
    assert before.wav == after.wav
    assert before.receipt["render"]["schedule_sha256"] != after.receipt["render"]["schedule_sha256"]


@pytest.mark.parametrize("order", [(0,), (0, 0), (0, 2), (True, 0), [1, 0]])
def test_invalid_permutation(project_files, order):
    project, _, _ = project_files
    with pytest.raises(SequenceError):
        reorder_slots(project, order)


def test_insert_preserves_references_and_render(project_files):
    project, path, sources = project_files
    before = render(project, path, sources)
    updated = insert_slot(project, 1, BankSlice("a", SampleSlice(20, 40)))
    assert indices(updated) == (0, 2)
    assert updated.slices[1].span.frames == 20
    assert render(updated, path, sources).wav == before.wav


def test_insert_new_source_and_retarget(project_files, tmp_path):
    project, path, sources = project_files
    extra = tmp_path / "new.wav"
    digest = write_source(extra, .5)
    updated = insert_slot(project, 0, BankSlice("c", SampleSlice(0, 100)),
                          source=FileSource("c", digest))
    assert indices(updated) == (1, 2)
    updated = retarget_step(updated, "p", "a", 0)
    assert indices(updated) == (0, 2)
    from sonumio.audio_core.waveio import decode_wav_bytes
    rendered = decode_wav_bytes(render(updated, path, {**sources, "c": extra}).wav)
    np.testing.assert_array_equal(rendered.samples[0, :100], .625)


def test_copy_and_remove_unused_slot_roundtrip(project_files):
    project, _, _ = project_files
    updated = copy_slot(project, 0, 1, label="alternate")
    assert updated.slices[1].span.label == "alternate"
    assert indices(updated) == (0, 2)
    assert remove_slots(updated, (1,)) == project


def test_remove_requires_explicit_source_and_step_policies(project_files):
    project, _, _ = project_files
    with pytest.raises(SequenceError, match="orphan"):
        remove_slots(project, (0,))
    with pytest.raises(SequenceError, match="referenced"):
        remove_slots(project, (0,), prune_sources=True)
    edited = remove_slots(project, (0,), prune_sources=True, drop_referenced=True)
    assert [source.id for source in edited.sources] == ["b"]
    assert indices(edited) == (0,)
    assert edited.arrangement.patterns[0].steps[0].id == "b"


@pytest.mark.parametrize("bad", [(), (0, 1), (-1,), (True,), (99,), [0]])
def test_invalid_removal(project_files, bad):
    project, _, _ = project_files
    with pytest.raises(SequenceError):
        remove_slots(project, bad, drop_referenced=True, prune_sources=True)


def test_replace_requires_orphan_policy(project_files):
    project, _, _ = project_files
    with pytest.raises(SequenceError, match="orphan"):
        replace_slot(project, 0, project.slices[1])
    edited = replace_slot(project, 0, project.slices[1], prune_sources=True)
    assert len(edited.sources) == 1 and indices(edited) == (0, 1)


def test_rename_source_updates_all_references(project_files):
    project, path, sources = project_files
    baseline = render(project, path, sources)
    renamed = rename_source(project, "a", "kick")
    assert renamed.slices[0].source_id == "kick"
    assert indices(renamed) == indices(project)
    assert render(renamed, path, {"kick": sources["a"], "b": sources["b"]}).wav == baseline.wav
    with pytest.raises(SequenceError):
        rename_source(project, "a", "b")


def test_source_gain_and_pin_replacement(project_files):
    project, path, sources = project_files
    updated = set_source_gain(project, "a", .5)
    from sonumio.audio_core.waveio import decode_wav_bytes
    np.testing.assert_array_equal(decode_wav_bytes(render(updated, path, sources).wav).samples[0, :100], .25)
    with pytest.raises(SequenceError):
        replace_source(project, FileSource("unknown", "0"*64))
    replaced = replace_source(project, replace(project.sources[0], wav_sha256="0"*64))
    assert replaced.sources[0].wav_sha256 == "0"*64
    assert project.sources[0].wav_sha256 != "0"*64


def test_master_output_format_edit(project_files):
    project, _, _ = project_files
    result = set_output(project, channels=2, gain=.5, format=ExportFormat(24, 1))
    assert result.arrangement.channels == 2
    assert result.arrangement.gain == .5
    assert result.format == ExportFormat(24, 1)
    with pytest.raises(SequenceError):
        set_output(project)


def test_transaction_roundtrip_and_audit(project_files):
    project, _, _ = project_files
    tx = commands(project, {"op": "reorder", "order": [1, 0]},
                  {"op": "copy", "index": 0, "destination": 2},
                  {"op": "source_gain", "source_id": "a", "gain": .25},
                  {"op": "set_output", "format": {"bits": 24}})
    assert parse_transaction(encode_transaction(tx)) == tx
    result = apply_transaction(project, tx)
    assert result.report["command_count"] == 4
    assert result.report["summary"]["slots_after"] == 3
    assert result.report["summary"]["steps_reindexed"] == 2
    assert result.report["audio_rendered"] is False
    assert result.report["source_audio_verified"] is False
    receipt = dict(result.report)
    claimed = receipt.pop("receipt_sha256")
    assert claimed == sha256(canonical_bytes(receipt)).hexdigest()
    assert result.report["project_sha256"] == project_sha256(result.project)
    assert apply_transaction(project, tx) == result


def test_stale_and_wrong_result_pins(project_files):
    project, _, _ = project_files
    tx = commands(project, {"op": "source_gain", "source_id": "a", "gain": .5})
    changed = apply_transaction(project, tx).project
    with pytest.raises(SequenceError, match="Stale"):
        apply_transaction(changed, tx)
    with pytest.raises(SequenceError, match="Edited project"):
        apply_transaction(project, replace(tx, expected_result_sha256="0"*64))
    pinned = replace(tx, expected_result_sha256=project_sha256(changed))
    assert apply_transaction(project, pinned).project == changed


def test_transaction_failure_does_not_mutate_original(project_files):
    project, _, _ = project_files
    raw = encode_project(project)
    tx = commands(project, {"op": "source_gain", "source_id": "a", "gain": .1},
                  {"op": "retarget_step", "pattern_id": "p", "step_id": "missing", "index": 0})
    with pytest.raises(SequenceError, match="Command 2"):
        apply_transaction(project, tx)
    assert encode_project(project) == raw


def test_noop_transaction_reports_unchanged(project_files):
    project, _, _ = project_files
    tx = commands(project, {"op": "reorder", "order": [0, 1]})
    assert not apply_transaction(project, tx).report["changed"]


@pytest.mark.parametrize("record", [
    {"op": "unknown"},
    {"op": "copy", "index": 0},
    {"op": "reorder", "order": [0, 1], "unrecognized": True},
    {"op": 5},
    {"op": "source_gain", "source_id": "a", "gain": float("nan")},
])
def test_invalid_command_records(record):
    with pytest.raises(SequenceError):
        ProjectCommand.create(record)


@pytest.mark.parametrize("raw", [b"", b"null", b"["*18+b"]"*18,
                                b'{"schema":1,"schema":2}', b"\xff"])
def test_invalid_transaction_json(raw):
    with pytest.raises(SequenceError):
        parse_transaction(raw)


def test_command_immutable_after_caller_changes_dict(project_files):
    project, _, _ = project_files
    record = {"op": "reorder", "order": [1, 0]}
    command = ProjectCommand.create(record)
    record["order"][0] = 0
    assert command.record()["order"] == [1, 0]
    tx = ProjectTransaction(project_sha256(project), (command,))
    assert indices(apply_transaction(project, tx).project) == (1, 0)


def test_remap_unplaced_patterns(project_files):
    project, _, _ = project_files
    from sonumio.audio_core.sample_bank_sequence import Pattern, Step
    unused = Pattern("unused", 480, (Step("ghost", 0, 0),))
    project = replace(project, arrangement=replace(
        project.arrangement, patterns=(*project.arrangement.patterns, unused)))
    edited = reorder_slots(project, (1, 0))
    assert edited.arrangement.patterns[-1].steps[0].slice_index == 1
