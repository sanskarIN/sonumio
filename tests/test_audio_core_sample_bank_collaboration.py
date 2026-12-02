"""Semantic project comparison, order merge and conflict regression tests."""
from dataclasses import replace
from hashlib import sha256

import pytest

from sonumio.audio_core.sample_bank import BankSlice
from sonumio.audio_core.sample_bank_collaboration import compare_projects, merge_projects
from sonumio.audio_core.sample_bank_edit import (
    copy_slot, insert_slot, remove_slots, rename_source, reorder_slots,
    retarget_step, set_output, set_source_gain,
)
from sonumio.audio_core.sample_bank_project import ExportFormat, FileSource, encode_project, project_sha256
from sonumio.audio_core.sample_bank_sequence import Pattern, Step, TempoMap, TempoPoint, SequenceError
from sonumio.audio_core.sample_bank_sequence_io import canonical_bytes
from sonumio.audio_core.sample_slicer import SampleSlice
from test_audio_core_sample_bank_project import project_files


def step_edit(project, step_id, **fields):
    pattern = project.arrangement.patterns[0]
    steps = tuple(replace(step, **fields) if step.id == step_id else step for step in pattern.steps)
    edited = replace(pattern, steps=steps)
    return replace(project, arrangement=replace(project.arrangement, patterns=(edited,)))


def target(project, step_id):
    step = next(step for step in project.arrangement.patterns[0].steps if step.id == step_id)
    return project.slices[step.slice_index]


def assert_receipt(report):
    body = dict(report)
    digest = body.pop("receipt_sha256")
    assert digest == sha256(canonical_bytes(body)).hexdigest()


def test_diff_reordering_is_not_false_step_change(project_files):
    base, _, _ = project_files
    edited = reorder_slots(base, (1, 0))
    result = compare_projects(base, edited)
    assert result["slot_order_changed"]
    assert result["change_count"] == 1
    assert result["entries"][0]["path"] == ["slot_order"]
    assert_receipt(result)


def test_diff_counts_semantic_retarget_and_source_gain(project_files):
    base, _, _ = project_files
    edited = retarget_step(set_source_gain(base, "a", .5), "p", "a", 1)
    result = compare_projects(base, edited)
    changes = {tuple(entry["path"]): entry["fields"] for entry in result["entries"]}
    assert changes[("sources", "a")] == ["gain"]
    assert changes[("patterns", "p", "steps", "a")] == ["target"]
    assert result["counts"]["modified"] == 2


def test_clean_disjoint_source_and_output_merge(project_files):
    base, _, _ = project_files
    left = set_source_gain(base, "a", .5)
    right = set_output(base, gain=.25, format=ExportFormat(24))
    result = merge_projects(base, left, right)
    assert result.clean
    assert result.project.sources[0].gain == .5
    assert result.project.arrangement.gain == .25
    assert result.project.format.bits == 24
    assert result.report["declared_clock_sha256"]
    assert result.report["source_audio_verified"] is False
    assert_receipt(result.report)
    assert encode_project(result.project) == encode_project(merge_projects(base, right, left).project)


def test_reorder_and_step_edit_merge_by_semantic_target(project_files):
    base, _, _ = project_files
    left = reorder_slots(base, (1, 0))
    right = step_edit(base, "a", velocity=.3)
    result = merge_projects(base, left, right)
    assert result.clean
    assert result.project.slices == left.slices
    assert target(result.project, "a") == target(base, "a")
    assert result.project.arrangement.patterns[0].steps[0].velocity == .3


def test_same_step_independent_fields_merge(project_files):
    base, _, _ = project_files
    left = step_edit(base, "a", velocity=.3)
    right = step_edit(base, "a", reverse=True)
    result = merge_projects(base, left, right)
    assert result.clean
    step = result.project.arrangement.patterns[0].steps[0]
    assert step.velocity == .3 and step.reverse


def test_conflicting_gain_and_step_changes_report_both(project_files):
    base, _, _ = project_files
    left = step_edit(set_source_gain(base, "a", .2), "a", velocity=.3)
    right = step_edit(set_source_gain(base, "a", .4), "a", velocity=.7)
    result = merge_projects(base, left, right)
    assert not result.clean
    assert result.project is None
    assert result.report["result_sha256"] is None
    assert result.report["conflict_count"] == 2
    paths = {tuple(conflict["path"]) for conflict in result.report["conflicts"]}
    assert ("sources", "a", "gain") in paths
    assert ("patterns", "p", "steps", "a", "velocity") in paths


def test_concurrent_different_sources_pins_conflict_as_group(project_files):
    base, _, _ = project_files
    left = replace(base, sources=(replace(base.sources[0], wav_sha256="1"*64), base.sources[1]))
    right = replace(base, sources=(replace(base.sources[0], pcm_sha256="2"*64), base.sources[1]))
    result = merge_projects(base, left, right)
    assert not result.clean
    assert result.report["conflicts"][0]["path"] == ["sources", "a", "wav_sha256+pcm_sha256"]


def test_concurrent_identical_edits_are_clean(project_files):
    base, _, _ = project_files
    edited = set_source_gain(base, "a", .5)
    result = merge_projects(base, edited, edited)
    assert result.clean
    assert project_sha256(result.project) == project_sha256(edited)


def test_disjoint_insertions_have_stable_order(project_files):
    base, _, _ = project_files
    left = insert_slot(base, 1, BankSlice("a", SampleSlice(0, 50, "left")))
    right = insert_slot(base, 1, BankSlice("b", SampleSlice(0, 60, "right")))
    result = merge_projects(base, left, right)
    assert result.clean
    assert len(result.project.slices) == 4
    assert target(result.project, "a") == target(base, "a")
    assert target(result.project, "b") == target(base, "b")
    assert encode_project(result.project) == encode_project(merge_projects(base, right, left).project)


def test_disjoint_new_sources_merge(project_files):
    base, _, _ = project_files
    left = insert_slot(base, 1, BankSlice("c", SampleSlice(0, 50)),
                       source=FileSource("c", "1"*64))
    right = insert_slot(base, 1, BankSlice("d", SampleSlice(0, 60)),
                        source=FileSource("d", "2"*64))
    result = merge_projects(base, left, right)
    assert result.clean
    assert {item.id for item in result.project.sources} == {"a", "b", "c", "d"}


def test_duplicate_descriptors_are_not_guessed(project_files):
    base, _, _ = project_files
    duplicated = copy_slot(base, 0, 2)
    result = merge_projects(base, duplicated, base)
    assert not result.clean
    assert result.report["conflicts"][0]["reason"] == "duplicate-slot-descriptors-are-ambiguous"


def test_diff_duplicate_count_supported(project_files):
    base, _, _ = project_files
    result = compare_projects(base, copy_slot(base, 0, 2))
    assert result["change_count"] == 2
    assert any(entry["fields"] == ["count"] for entry in result["entries"])


def test_concurrent_order_cycle_conflicts(project_files):
    base, _, _ = project_files
    base = insert_slot(base, 2, BankSlice("a", SampleSlice(0, 40, "third")))
    left = reorder_slots(base, (1, 0, 2))
    right = reorder_slots(base, (0, 2, 1))
    result = merge_projects(base, left, right)
    assert not result.clean
    assert any(item["reason"] == "merged-precedence-cycle" for item in result.report["conflicts"])


def test_source_removal_and_step_edit_conflict(project_files):
    base, _, _ = project_files
    left = remove_slots(base, (0,), prune_sources=True, drop_referenced=True)
    right = step_edit(base, "a", velocity=.3)
    result = merge_projects(base, left, right)
    assert not result.clean
    assert any(item["reason"] == "delete-versus-edit" for item in result.report["conflicts"])


def test_source_removal_and_retarget_to_removed_slot_conflict(project_files):
    base, _, _ = project_files
    left = remove_slots(base, (0,), prune_sources=True, drop_referenced=True)
    right = retarget_step(base, "p", "b", 0)
    result = merge_projects(base, left, right)
    assert not result.clean
    assert any(item["reason"] == "merged-step-references-removed-slot" for item in result.report["conflicts"])


def test_disjoint_tempo_point_edits_merge(project_files):
    base, _, _ = project_files
    left = replace(base, arrangement=replace(base.arrangement,
                   tempo=TempoMap(480, (TempoPoint(0, 500000), TempoPoint(120, 600000)))))
    right = replace(base, arrangement=replace(base.arrangement,
                    tempo=TempoMap(480, (TempoPoint(0, 500000), TempoPoint(240, 700000)))))
    result = merge_projects(base, left, right)
    assert result.clean
    assert [point.tick for point in result.project.arrangement.tempo.points] == [0, 120, 240]


def test_combined_invalid_geometry_does_not_produce_project(project_files):
    base, _, _ = project_files
    left = replace(base, arrangement=replace(base.arrangement, channels=1))
    # Base is mono. Change both sides from a stereo starting point:
    base = set_output(base, channels=2)
    right = step_edit(base, "a", pan=.5)
    result = merge_projects(base, left, right)
    assert not result.clean
    assert any(item["reason"] == "combined-project-invalid" for item in result.report["conflicts"])


def test_merge_pins_and_result_integrity(project_files):
    base, _, _ = project_files
    left = rename_source(base, "a", "kick")
    right = set_output(base, gain=.5)
    result = merge_projects(base, left, right)
    assert result.clean
    assert merge_projects(base, left, right, expected_base_sha256=project_sha256(base),
                          expected_result_sha256=project_sha256(result.project)).clean
    for name in ("base", "left", "right", "result"):
        with pytest.raises(SequenceError, match="SHA-256"):
            merge_projects(base, left, right, **{f"expected_{name}_sha256": "0"*64})
