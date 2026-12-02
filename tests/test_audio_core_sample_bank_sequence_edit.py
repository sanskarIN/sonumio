from dataclasses import replace

import pytest

from sonumio.audio_core.sample_bank_sequence import Arrangement, Pattern, Placement, Step, TempoMap, TempoPoint, SequenceError, compile_sequence
from sonumio.audio_core.sample_bank_sequence_edit import (
    move_placement, copy_placement, remove_placement, detach_pattern, replace_step,
    insert_step, delete_step, quantize_pattern, rotate_pattern, split_placement,
    set_tempo, remove_tempo, EditHistory, Revision, MAX_HISTORY,
)
from sonumio.audio_core.sample_bank_sequence_io import arrangement_sha256


def plan():
    return Arrangement(TempoMap(480, (TempoPoint(0, 500_000),)), 3840,
                       (Pattern("beat", 480, (Step("kick", 5, 0), Step("snare", 230, 1))),),
                       (Placement("first", "beat", 0, 2), Placement("second", "beat", 960, 2)))


def compile_plan(arrangement):
    return compile_sequence(arrangement, sample_rate=8000, source_channels=1, slice_lengths=(20, 20))


def geometry(arrangement):
    return [(item.start_frame, item.stop_frame, item.slice_index) for item in compile_plan(arrangement).triggers]


def test_move_copy_delete_are_immutable():
    original = plan()
    moved = move_placement(original, "second", 1920)
    copied = copy_placement(moved, "first", "third", 2880)
    removed = remove_placement(copied, "third")
    assert original.placements[1].start_tick == 960
    assert removed == moved
    assert len(copied.placements) == 3


def test_detaching_pattern_scopes_subsequent_edit():
    original = plan()
    detached = detach_pattern(original, "first", "independent")
    edited = replace_step(detached, "independent", Step("kick", 10, 0))
    assert edited.patterns[0] == original.patterns[0]
    assert edited.patterns[1].steps[0].tick == 10
    assert geometry(detached) == geometry(original)
    assert geometry(edited) != geometry(original)


def test_step_insert_delete_roundtrip():
    original = plan()
    updated = insert_step(original, "beat", Step("hat", 120, 0))
    assert len(updated.patterns[0].steps) == 3
    assert delete_step(updated, "beat", "hat") == original


@pytest.mark.parametrize("strength,expected", [(0, [5, 230]), (500_000, [2, 235]), (1_000_000, [0, 240])])
def test_quantization_strength(strength, expected):
    edited = quantize_pattern(plan(), "beat", 120, strength_ppm=strength)
    assert [item.tick for item in edited.patterns[0].steps] == expected


def test_rotation_inverse():
    original = plan()
    rotated = rotate_pattern(original, "beat", 123)
    assert rotate_pattern(rotated, "beat", -123) == original


def test_split_preserves_nonprobabilistic_geometry():
    original = plan()
    split = split_placement(original, "first", 1, "right")
    assert geometry(split) == geometry(original)
    assert next(item for item in split.placements if item.id == "right").start_tick == 480


def test_tempo_insert_update_remove():
    original = plan()
    changed = set_tempo(original, 480, 800_000)
    assert changed.tempo.frame(960, 8000) == 10400
    updated = set_tempo(changed, 480, 600_000)
    assert len(updated.tempo.points) == 2
    assert remove_tempo(updated, 480) == original


@pytest.mark.parametrize("operation", [lambda p: move_placement(p, "first", 3800),
    lambda p: copy_placement(p, "first", "second", 0), lambda p: remove_placement(p, "missing"),
    lambda p: detach_pattern(p, "first", "beat"), lambda p: replace_step(p, "beat", Step("missing", 0, 0)),
    lambda p: insert_step(p, "beat", Step("kick", 1, 0)), lambda p: delete_step(p, "beat", "missing"),
    lambda p: quantize_pattern(p, "beat", 0), lambda p: split_placement(p, "first", 2, "right"),
    lambda p: set_tempo(p, 3840, 500_000), lambda p: remove_tempo(p, 0)])
def test_failed_edits_leave_original_unchanged(operation):
    original = plan()
    digest = arrangement_sha256(original)
    with pytest.raises(SequenceError):
        operation(original)
    assert arrangement_sha256(original) == digest


def test_quantization_out_of_pattern_rejected_without_clipping():
    original = replace(plan(), patterns=(Pattern("beat", 480, (Step("late", 470, 0),)),))
    with pytest.raises(SequenceError):
        quantize_pattern(original, "beat", 120)


def test_rotation_rejects_ratchet_group_crossing_seam():
    original = replace(plan(), patterns=(Pattern("beat", 480, (Step("roll", 5, 0, ratchets=4, ratchet_spacing_ticks=20),)),))
    with pytest.raises(SequenceError):
        rotate_pattern(original, "beat", 450)


def test_history_undo_redo_branch_and_stale_base():
    initial = EditHistory.begin(plan())
    edit = initial.commit(move_placement(plan(), "first", 20), expected_digest=initial.current.digest, label="move")
    assert edit.can_undo and not edit.can_redo
    undone = edit.undo()
    assert undone.current == initial.current
    assert undone.redo() == edit
    with pytest.raises(SequenceError, match="Stale"):
        edit.commit(plan(), expected_digest=initial.current.digest, label="stale")
    branch = undone.commit(move_placement(plan(), "first", 30), expected_digest=undone.current.digest, label="branch")
    assert not branch.can_redo
    assert edit.current != branch.current


def test_history_noop_and_tampered_revision():
    history = EditHistory.begin(plan())
    assert history.commit(plan(), expected_digest=history.current.digest, label="no-op") is history
    with pytest.raises(SequenceError):
        replace(history.current, digest="0" * 64)
    with pytest.raises(SequenceError):
        replace(history.current, encoded_size=1)
    with pytest.raises(SequenceError):
        history.undo()
    with pytest.raises(SequenceError):
        history.redo()


def test_history_evicts_oldest_and_retains_latest():
    history = EditHistory.begin(plan())
    for position in range(1, MAX_HISTORY + 6):
        history = history.commit(move_placement(plan(), "first", position), expected_digest=history.current.digest, label="move")
    assert len(history.revisions) == MAX_HISTORY
    assert history.current.arrangement.placements[0].start_tick == MAX_HISTORY + 5
    assert history.revisions[0].arrangement.placements[0].start_tick > 0
