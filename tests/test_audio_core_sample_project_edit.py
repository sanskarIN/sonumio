from dataclasses import asdict, replace
import json

import numpy as np
import pytest

from sonumio.audio_core.errors import AudioIntegrityError
from sonumio.audio_core.sample_project_edit import (
    EDIT_FORMAT, MAX_OPERATIONS, apply_project_edits, project_digest,
)
from sonumio.audio_core.sample_sequence import Placement, SequenceError, compile_sequence
from sonumio.audio_core.sample_sequence_bundle import create_bundle, read_bundle
from sonumio.audio_core.sample_project_cli import main
from test_audio_core_sample_sequence_project import project_fixture


def transaction(project, *ops):
    return json.dumps({"format": EDIT_FORMAT, "base_sha256": project_digest(project),
                       "operations": list(ops)}).encode()


def test_source_preserving_batch():
    project, sources = project_fixture()
    before = project.render(sources).audio.samples.copy()
    result = apply_project_edits(project, transaction(project,
        {"op": "rename-track", "track": "first", "name": "lead"},
        {"op": "track-gain", "track": "lead", "gain": .5},
        {"op": "move-placement", "placement": "b", "tick": 240},
        {"op": "placement-gain", "placement": "b", "gain": .5}))
    assert result.changed and result.operation_count == 4
    assert result.previous_sha256 == project_digest(project)
    assert result.project_sha256 == project_digest(result.project)
    assert result.project.sources == project.sources
    assert result.project.routes[0].track == "lead"
    expected = np.zeros_like(before)
    expected[0, :3] = sources["one"].samples[0] * .5
    expected[0, 2000:2003] = sources["two"].samples[0] * .25
    np.testing.assert_array_equal(result.project.render(sources).audio.samples, expected)
    np.testing.assert_array_equal(project.render(sources).audio.samples, before)


def test_fork_preserves_rng_identity_and_other_placement():
    project, _ = project_fixture()
    pattern = replace(project.sequence.patterns[0], steps=(replace(project.sequence.patterns[0].steps[0],
                                                                 chance_per_mille=500),))
    project = replace(project, sequence=replace(project.sequence, patterns=(pattern,)))
    result = apply_project_edits(project, transaction(project, {"op": "fork-pattern", "placement": "a", "name": "solo"}))
    before = compile_sequence(project.sequence, project.sample_rate)
    after = compile_sequence(result.project.sequence, project.sample_rate)
    assert [(e.placement, e.frame) for e in before.events] == [(e.placement, e.frame) for e in after.events]
    assert result.project.sequence.placements[0].pattern == "solo"
    assert result.project.sequence.placements[1].pattern == "beat"
    assert result.project.sources == project.sources


def test_split_and_delete_routes():
    project, _ = project_fixture()
    placements = (Placement("a", "beat", 0, repeats=2),)
    project = replace(project, sequence=replace(project.sequence, placements=placements), routes=(project.routes[0],))
    result = apply_project_edits(project, transaction(project,
        {"op": "split-placement", "placement": "a", "after_repeats": 1, "name": "new"},
        {"op": "route", "placement": "new", "track": "second"},
        {"op": "delete-placement", "placement": "a"})).project
    assert [(p.name, p.start_tick, p.repeats) for p in result.sequence.placements] == [("new", 480, 1)]
    assert [(r.placement, r.track) for r in result.routes] == [("new", "second")]


def test_add_and_cascade_remove():
    project, _ = project_fixture()
    result = apply_project_edits(project, transaction(project,
        {"op": "fork-pattern", "placement": "a", "name": "copy"},
        {"op": "add-placement", "placement": {"name": "extra", "pattern": "copy", "start_tick": 300}, "track": "first"},
        {"op": "delete-pattern", "pattern": "copy", "cascade": True})).project
    assert tuple(p.name for p in result.sequence.placements) == ("b",)
    assert tuple(r.placement for r in result.routes) == ("b",)
    assert result.sources == project.sources


def test_pattern_and_tempo_operations():
    project, _ = project_fixture()
    pattern = asdict(project.sequence.patterns[0])
    pattern["steps"][0]["tick"] = 119
    result = apply_project_edits(project, transaction(project,
        {"op": "replace-pattern", "pattern": pattern},
        {"op": "quantize-pattern", "pattern": "beat", "grid_ticks": 120},
        {"op": "velocity-gain", "pattern": "beat", "gain": .5},
        {"op": "rename-pattern", "pattern": "beat", "name": "beat2"},
        {"op": "tempo-point", "tick": 480, "milli_bpm": 60000},
        {"op": "master-gain", "gain": .5},
        {"op": "tail-frames", "frames": 20})).project
    assert result.sequence.patterns[0].steps[0].tick == 120
    assert result.sequence.patterns[0].steps[0].velocity == .5
    assert result.sequence.placements[1].pattern == "beat2"
    assert compile_sequence(result.sequence, 8000, tail_frames=result.tail_frames).frames == 12020
    assert result.gain == .5
    removed = apply_project_edits(result, transaction(result, {"op": "delete-tempo-point", "tick": 480})).project
    assert len(removed.sequence.tempo.points) == 1


@pytest.mark.parametrize("op", [
    {"op": "unknown"},
    {"op": "track-gain", "track": "first", "gain": 1.1},
    {"op": "track-gain", "track": "first", "gain": True},
    {"op": "track-gain", "track": "first", "gain": .5, "unexpected": 1},
    {"op": "rename-track", "track": "first", "name": "second"},
    {"op": "route", "placement": "missing", "track": "first"},
    {"op": "route", "placement": "a", "track": "missing"},
    {"op": "move-placement", "placement": "a", "tick": 960},
    {"op": "delete-pattern", "pattern": "beat", "cascade": 1},
    {"op": "delete-pattern", "pattern": "beat"},
    {"op": "tempo-point", "tick": 960, "milli_bpm": 120000},
    {"op": "delete-tempo-point", "tick": 0},
    {"op": "tempo-map", "tempo": {"ppq": 960, "points": [{"tick": 0, "milli_bpm": 120000}]}},
    {"op": "length-ticks", "ticks": 100},
])
def test_invalid_batch_does_not_modify_original(op):
    project, _ = project_fixture()
    before = project_digest(project)
    with pytest.raises(SequenceError, match="operation 1"):
        apply_project_edits(project, transaction(project, {"op": "master-gain", "gain": 0}, op))
    assert project_digest(project) == before


def test_stale_base_and_empty_transaction():
    project, _ = project_fixture()
    empty = apply_project_edits(project, transaction(project))
    assert not empty.changed and empty.operation_count == 0
    with pytest.raises(AudioIntegrityError, match="base manifest"):
        apply_project_edits(project, transaction(replace(project, gain=.5)))


@pytest.mark.parametrize("data", [b"", b"{", b'{"format":1,"format":2}', b'{"x":NaN}', b"[1]"])
def test_malformed_transaction(data):
    project, _ = project_fixture()
    with pytest.raises(SequenceError):
        apply_project_edits(project, data)


def test_operation_limit():
    project, _ = project_fixture()
    with pytest.raises(SequenceError, match="bounded array"):
        apply_project_edits(project, transaction(project, *([{"op": "master-gain", "gain": 1}] * (MAX_OPERATIONS + 1))))


def test_cli_transaction_roundtrip(tmp_path, capsys):
    project, sources = project_fixture()
    bundle = tmp_path / "original.zip"
    edits = tmp_path / "edit.json"
    output = tmp_path / "new.zip"
    bundle.write_bytes(create_bundle(project, sources))
    before = bundle.read_bytes()
    edits.write_bytes(transaction(project, {"op": "master-gain", "gain": .5}))
    assert main(["edit", str(bundle), str(edits), "--output", str(output)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["source_pcm_unchanged"] and report["changed"]
    assert read_bundle(output).project.gain == .5
    assert read_bundle(output).project.sources == project.sources
    assert bundle.read_bytes() == before
    assert main(["edit", str(output), str(edits), "--output", str(tmp_path / "stale.zip")]) == 2
    assert "base manifest" in capsys.readouterr().err
    assert not (tmp_path / "stale.zip").exists()


def test_cli_refuses_alias_and_unrenderable_edit(tmp_path, capsys):
    project, sources = project_fixture()
    bundle = tmp_path / "original.zip"
    edits = tmp_path / "edit.json"
    output = tmp_path / "new.zip"
    bundle.write_bytes(create_bundle(project, sources))
    edits.write_bytes(transaction(project, {"op": "master-gain", "gain": .5}))
    assert main(["edit", str(bundle), str(edits), "--output", str(bundle), "--overwrite"]) == 2
    assert "alias" in capsys.readouterr().err
    edits.write_bytes(transaction(project, {"op": "length-ticks", "ticks": 10000000}))
    assert main(["edit", str(bundle), str(edits), "--output", str(output)]) == 2
    assert not output.exists()
    assert "duration" in capsys.readouterr().err
