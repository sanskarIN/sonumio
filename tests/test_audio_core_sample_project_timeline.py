from dataclasses import replace
from fractions import Fraction
import json

import numpy as np
import pytest

from sonumio.audio_core.sample_project_edit import apply_project_edits
from sonumio.audio_core.sample_project_timeline import (
    TickRange, contained_spans, duplicate_range, extract_range, insert_space,
    placement_spans, relocate_range, remove_range, rescale_ppq, tempo_at,
)
from sonumio.audio_core.sample_sequence import Pattern, Placement, SequenceError, Step, TempoMap, TempoPoint, compile_sequence
from test_audio_core_sample_sequence_project import project_fixture
from test_audio_core_sample_project_edit import transaction


def fixture():
    project, sources = project_fixture()
    plan = replace(project.sequence, length_ticks=1440,
                   tempo=TempoMap(480, (TempoPoint(0, 120000), TempoPoint(240, 90000),
                                        TempoPoint(480, 60000), TempoPoint(800, 150000), TempoPoint(1200, 100000))),
                   placements=(project.sequence.placements[0], replace(project.sequence.placements[1], start_tick=960)))
    return replace(project, sequence=plan), sources


def frame(project, tick):
    return project.sequence.tempo.clock(project.sample_rate).exact_frame(tick)


def locations(project):
    return {p.name:p.start_tick for p in project.sequence.placements}


def test_insert_space_preserves_prefix_and_suffix_relative_clock():
    project, sources = fixture()
    result = insert_space(project, 480, 240)
    assert result.sequence.length_ticks == 1680
    assert locations(result) == {"a":0, "b":1200}
    assert result.routes == project.routes and result.sources == project.sources
    assert tempo_at(result.sequence.tempo, 480) == 90000
    assert tempo_at(result.sequence.tempo, 720) == 60000
    for tick in range(0, 481, 17):
        assert frame(result, tick) == frame(project, tick)
    added = frame(result, 720) - frame(result, 480)
    for tick in range(480, 1441, 13):
        assert frame(result, tick + 240) == frame(project, tick) + added
    assert result.render(sources).report.event_count == 2


def test_insert_at_zero_and_end():
    project, _ = fixture()
    first = insert_space(project, 0, 100)
    assert first.sequence.tempo.points[0] == TempoPoint(0, 120000)
    assert locations(first) == {"a":100, "b":1060}
    assert frame(first, 100 + 800) - frame(first, 100) == frame(project, 800)
    end = insert_space(project, 1440, 240)
    assert locations(end) == locations(project)
    assert frame(end, 1440) == frame(project, 1440)
    assert tempo_at(end.sequence.tempo, 1500) == 100000


def test_remove_gap_preserves_remaining_rational_durations():
    project, sources = fixture()
    result = remove_range(project, TickRange(480, 960))
    assert locations(result) == {"a":0, "b":480}
    assert result.sequence.length_ticks == 960
    removed = frame(project, 960) - frame(project, 480)
    for tick in range(960, 1441, 11):
        assert frame(result, tick - 480) == frame(project, tick) - removed
    assert tempo_at(result.sequence.tempo, 480) == 150000
    assert result.render(sources).report.event_count == 2


def test_remove_content_requires_explicit_opt_in_and_updates_routes():
    project, sources = fixture()
    with pytest.raises(SequenceError, match="contains placements"):
        remove_range(project, TickRange(0, 480))
    result = remove_range(project, TickRange(0, 480), remove_contents=True)
    assert locations(result) == {"b":480}
    assert result.routes == (project.routes[1],)
    assert result.sequence.tempo.points[0] == TempoPoint(0, 60000)
    assert result.sources == project.sources
    assert result.render(sources).report.event_count == 1
    end = remove_range(project, TickRange(960, 1440), remove_contents=True)
    assert locations(end) == {"a":0}
    assert end.sequence.tempo.points[-1].tick == 800


def test_extract_local_tempo_origin_and_whole_placement():
    project, sources = fixture()
    result = extract_range(project, TickRange(960, 1440), tail_frames=9)
    assert result.sequence.length_ticks == 480 and locations(result) == {"b":0}
    assert result.sequence.tempo.points == (TempoPoint(0, 150000), TempoPoint(240, 100000))
    for tick in range(0, 481, 13):
        assert frame(result, tick) == frame(project, tick + 960) - frame(project, 960)
    assert result.tail_frames == 9
    assert result.routes == (project.routes[1],)
    assert result.render(sources).report.event_count == 1
    blank = extract_range(project, TickRange(480, 960))
    assert not blank.sequence.placements and not blank.routes
    assert not np.any(blank.render(sources).audio.samples)


def test_duplicate_range_keeps_source_and_restores_destination_tempo():
    project, sources = fixture()
    result = duplicate_range(project, TickRange(0, 480), 960, "copy")
    assert locations(result) == {"a":0, "b":1440, "copy-a":960}
    assert result.routes[-1].track == "first"
    for tick in range(0, 481, 13):
        assert frame(result, 960+tick) - frame(result, 960) == frame(project, tick)
    assert tempo_at(result.sequence.tempo, 1440) == tempo_at(project.sequence.tempo, 960)
    assert result.render(sources).report.event_count == 3
    held = duplicate_range(project, TickRange(0, 480), 960, "copy", copy_tempo=False)
    assert frame(held, 1440) - frame(held, 960) != frame(project, 480)
    before = duplicate_range(project, TickRange(960, 1440), 0, "intro")
    assert locations(before) == {"a":480, "b":1440, "intro-b":0}
    assert frame(before, 480) == frame(project, 1440) - frame(project, 960)


def test_relocate_preserves_probability_identity_and_total_duration():
    project, sources = fixture()
    pattern = replace(project.sequence.patterns[0], steps=(Step(0, 0, chance_per_mille=500), Step(1, 0, fade_frames=0)))
    project = replace(project, sequence=replace(project.sequence, patterns=(pattern,)))
    before = compile_sequence(project.sequence, project.sample_rate)
    result = relocate_range(project, TickRange(0, 480), 1440)
    assert locations(result) == {"a":960, "b":480}
    assert result.routes == project.routes
    assert result.sequence.length_ticks == project.sequence.length_ticks
    assert frame(result, 1440) == frame(project, 1440)
    assert frame(result, 1440) - frame(result, 960) == frame(project, 480)
    after = compile_sequence(result.sequence, result.sample_rate)
    assert {(e.placement,e.repeat_index,e.step_index) for e in before.events} == {(e.placement,e.repeat_index,e.step_index) for e in after.events}
    earlier = relocate_range(project, TickRange(960, 1440), 0)
    assert locations(earlier) == {"a":480, "b":0}
    assert frame(earlier, 1440) == frame(project, 1440)
    assert relocate_range(project, TickRange(0, 480), 480) is project
    assert result.render(sources).report.event_count == len(after.events)


def test_rescale_ppq_preserves_exact_waveform_and_microtiming():
    project, sources = fixture()
    pattern = Pattern("beat", 480, (Step(120, 0, offset_ticks=-2, fade_frames=0), Step(240, 0, fade_frames=0)),
                      swing_grid_ticks=120, swing_delay_ticks=10)
    project = replace(project, sequence=replace(project.sequence, patterns=(pattern,)))
    scaled = rescale_ppq(project, 960)
    assert scaled.sequence.length_ticks == project.sequence.length_ticks * 2
    assert scaled.sequence.patterns[0].swing_grid_ticks == 240
    assert scaled.sequence.patterns[0].steps[0].offset_ticks == -4
    assert scaled.sequence.patterns[0].swing_delay_ticks == 20
    assert rescale_ppq(scaled, 480) == project
    np.testing.assert_array_equal(project.render(sources).audio.samples, scaled.render(sources).audio.samples)
    half = rescale_ppq(project, 240)
    np.testing.assert_array_equal(project.render(sources).audio.samples, half.render(sources).audio.samples)
    with pytest.raises(SequenceError, match="represented exactly"):
        rescale_ppq(project, 100)


@pytest.mark.parametrize("operation", [lambda p: insert_space(p, 1, 100),
    lambda p: remove_range(p, TickRange(0, 1), remove_contents=True),
    lambda p: extract_range(p, TickRange(1, 480)),
    lambda p: duplicate_range(p, TickRange(0, 480), 100, "copy"),
    lambda p: duplicate_range(p, TickRange(0, 480), 480, "bad name"),
    lambda p: relocate_range(p, TickRange(0, 480), 240),
    lambda p: remove_range(p, TickRange(0, 1440), remove_contents=True),
    lambda p: insert_space(p, True, 1),
    lambda p: duplicate_range(p, TickRange(0, 480), 480, "copy", copy_tempo=1),
    lambda p: remove_range(p, TickRange(480, 960), remove_contents=1)])
def test_range_edits_reject_ambiguous_or_invalid_geometry(operation):
    project, _ = fixture()
    with pytest.raises(SequenceError):
        operation(project)


def test_transaction_integration_and_rollback():
    project, sources = fixture()
    result = apply_project_edits(project, transaction(project,
        {"op":"insert-space", "tick":480, "ticks":480},
        {"op":"duplicate-range", "start":0, "stop":480, "at":960, "prefix":"copy"},
        {"op":"relocate-range", "start":0, "stop":480, "at":480},
        {"op":"rescale-ppq", "ppq":960})).project
    assert result.sequence.tempo.ppq == 960
    assert result.sequence.length_ticks == 4800
    assert result.render(sources).report.event_count == 3
    with pytest.raises(SequenceError, match="operation 1"):
        apply_project_edits(project, transaction(project, {"op":"insert-space","tick":480,"ticks":480},
                            {"op":"remove-range","start":0,"stop":480}))
    assert project.sequence.length_ticks == 1440
