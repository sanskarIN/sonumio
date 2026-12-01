from dataclasses import replace
import json

import pytest

from sonumio.audio_core.sample_sequence import (
    Pattern, Placement, SequenceError, SequencePlan, Step, TempoMap, TempoPoint, compile_sequence,
)
from sonumio.audio_core.sample_sequence_edit import (
    duplicate_pattern, move_placement, quantize_pattern, remove_pattern, rename_pattern,
    remap_slices, replace_pattern, scale_velocities, split_placement,
)
from sonumio.audio_core.sample_sequence_io import encode_sequence
from sonumio.audio_core.sample_sequence_cli import main


def make_plan():
    return SequencePlan(TempoMap(480, (TempoPoint(0, 120000),)), 3840,
                        (Pattern("beat", 480, (Step(0, 0), Step(113, 1, velocity=.6))),),
                        (Placement("part", "beat", 0, 4),))


def test_rename_keeps_compiled_event_timing_and_probability_identity():
    plan = make_plan()
    pattern = replace(plan.patterns[0], steps=(Step(0, 0, chance_per_mille=500),))
    plan = replace_pattern(plan, pattern)
    renamed = rename_pattern(plan, "beat", "verse")
    before, after = (compile_sequence(p, 24000) for p in (plan, renamed))
    assert [(e.frame, e.step) for e in before.events] == [(e.frame, e.step) for e in after.events]
    assert all(p.pattern == "verse" for p in renamed.placements)
    assert plan.patterns[0].name == "beat"
    assert rename_pattern(plan, "beat", "beat") is plan


def test_duplicate_and_remove_reference_protection():
    plan = duplicate_pattern(make_plan(), "beat", "copy")
    assert plan.patterns[0].steps == plan.patterns[1].steps
    assert len(plan.placements) == 1
    with pytest.raises(SequenceError):
        duplicate_pattern(plan, "beat", "copy")
    with pytest.raises(SequenceError):
        rename_pattern(plan, "beat", "copy")
    with pytest.raises(SequenceError):
        remove_pattern(plan, "beat")
    assert remove_pattern(plan, "copy") == make_plan()
    result = remove_pattern(plan, "beat", remove_placements=True)
    assert result.placements == ()
    assert result.patterns[0].name == "copy"
    with pytest.raises(SequenceError):
        remove_pattern(result, "copy")


def test_replace_and_move_revalidate_bounds():
    plan = make_plan()
    moved = move_placement(plan, "part", 480)
    assert compile_sequence(moved, 24000).events[0].frame == 12000
    assert plan.placements[0].start_tick == 0
    with pytest.raises(SequenceError):
        move_placement(plan, "missing", 0)
    with pytest.raises(SequenceError):
        move_placement(plan, "part", 3000)
    with pytest.raises(SequenceError):
        replace_pattern(plan, Pattern("beat", 1000, (Step(0, 0),)))


def test_split_preserves_unconditional_event_geometry():
    plan = make_plan()
    split = split_placement(plan, "part", 2, "outro")
    assert [(p.name, p.start_tick, p.repeats) for p in split.placements] == [
        ("part", 0, 2), ("outro", 960, 2)]
    events = lambda p: [(e.frame, e.step) for e in compile_sequence(p, 24000).events]
    assert events(plan) == events(split)
    for index in [0, 4, True]:
        with pytest.raises(SequenceError):
            split_placement(plan, "part", index, "outro")
    with pytest.raises(SequenceError):
        split_placement(plan, "part", 2, "part")


def test_quantization_ties_partial_strength_and_endpoint():
    p = Pattern("beat", 500, (Step(60, 0), Step(65, 1), Step(499, 2), Step(40, 3)))
    assert [s.tick for s in quantize_pattern(p, 120).steps] == [120, 120, 480, 0]
    assert [s.tick for s in quantize_pattern(p, 120, strength_per_mille=500).steps] == [90, 93, 489, 20]
    assert quantize_pattern(p, 120, strength_per_mille=0) == p
    assert [s.slice_index for s in quantize_pattern(p, 120).steps] == [0, 1, 2, 3]


def test_quantization_revalidates_microtiming():
    p = Pattern("beat", 480, (Step(20, 0, offset_ticks=-10),))
    with pytest.raises(SequenceError):
        quantize_pattern(p, 120)
    q = quantize_pattern(p, 120, preserve_microtiming=False)
    assert q.steps == (Step(0, 0),)


def test_velocity_gain_requires_explicit_saturation():
    p = make_plan().patterns[0]
    assert [s.velocity for s in scale_velocities(p, .5).steps] == [.5, .3]
    with pytest.raises(SequenceError):
        scale_velocities(p, 2)
    assert [s.velocity for s in scale_velocities(p, 2, saturate=True).steps] == [1, 1]
    assert p.steps[0].velocity == 1


def test_remap_is_single_pass_and_non_destructive():
    p = make_plan().patterns[0]
    q = remap_slices(p, {0: 1, 1: 2})
    assert [s.slice_index for s in q.steps] == [1, 2]
    assert [s.slice_index for s in p.steps] == [0, 1]
    with pytest.raises(SequenceError):
        remap_slices(p, {True: 1})
    with pytest.raises(SequenceError):
        remap_slices(p, {0: 1024})


def test_cli_report_and_summary(tmp_path, capsys):
    file = tmp_path / "sequence.json"
    file.write_bytes(encode_sequence(make_plan()))
    assert main([str(file), "--sample-rate", "48000", "--tail-frames", "16"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["frames"] == 192016
    assert report["event_count"] == len(report["events"]) == 8
    assert report["audio_rendered"] is False
    assert main([str(file), "--summary"]) == 0
    assert "events" not in json.loads(capsys.readouterr().out)


def test_cli_error_has_no_success_json(tmp_path, capsys):
    file = tmp_path / "sequence.json"
    file.write_text('{"bad": 2}')
    assert main([str(file)]) == 2
    output = capsys.readouterr()
    assert output.out == ""
    assert "validation failed" in output.err
    assert main([str(tmp_path / "absent")]) == 2
    assert capsys.readouterr().out == ""
