from dataclasses import asdict, replace
import json

import numpy as np
import pytest

from sonumio.audio_core.contracts import make_buffer
from sonumio.audio_core.errors import AudioContractError, AudioIntegrityError, AudioLimitError
from sonumio.audio_core.sample_project_assets import FORMAT, apply_asset_edit, parse_asset_edit, used_slice_indices
from sonumio.audio_core.sample_project_edit import project_digest
from sonumio.audio_core.sample_sequence import SequenceError, Step, compile_sequence
from sonumio.audio_core.sample_sequence_bundle import create_bundle, read_bundle, verify_bundle
from sonumio.audio_core.sample_sequence_project import SourceIdentity
from sonumio.audio_core.sample_project_cli import main
from sonumio.audio_core.sample_slicer import SampleSlice
from sonumio.audio_core.waveio import encode_wav_bytes
from test_audio_core_sample_sequence_project import project_fixture


def transaction(bundle, ops, new=()):
    return json.dumps({"format": FORMAT, "base_bundle_sha256": bundle.archive_sha256,
                       "base_project_sha256": project_digest(bundle.project), "new_assets": [asdict(a) for a in new],
                       "operations": ops}).encode()


def fixture():
    project, sources = project_fixture()
    return verify_bundle(create_bundle(project, sources))


def replacement(source="new", track="first"):
    return {"op": "replace-track-source", "track": track, "source": source,
            "slices": [{"start_frame": 0, "stop_frame": 1}, {"start_frame": 1, "stop_frame": 4}],
            "mapping": [{"old": 0, "new": 1}]}


def test_source_replacement_forks_shared_pattern_preserves_other_tracks():
    bundle = fixture()
    new = make_buffer(np.array([-.25, .5, -.75, .25], dtype=np.float32), 8000)
    identity = SourceIdentity.from_audio("new", new)
    data = transaction(bundle, [replacement()], (identity,))
    result = apply_asset_edit(bundle, data, {"new": new})
    assert result.added_sources == ("new",)
    assert result.removed_sources == ("one",)
    assert set(result.sources) == {"new", "two"}
    before, after = bundle.project.sequence, result.project.sequence
    assert before.patterns[0] == after.patterns[0]
    assert len(after.patterns) == 2
    assert after.placements[1] == before.placements[1]
    assert after.placements[0].name == before.placements[0].name
    assert after.placements[0].pattern != before.placements[0].pattern
    assert after.patterns[1].steps[0].slice_index == 1
    expected = bundle.render().audio.samples.copy()
    expected[:, :3] = new.samples[:, 1:]
    np.testing.assert_array_equal(result.project.render(result.sources).audio.samples, expected)
    assert result.project == apply_asset_edit(bundle, data, {"new": new}).project
    assert bundle.project.sequence == before
    assert result.summary()["source_identities_verified"]


def test_reorder_slices_preserves_sound_and_probability():
    project, sources = project_fixture()
    project = replace(project, tracks=(replace(project.tracks[0], slices=(SampleSlice(0, 2), SampleSlice(2, 3))), project.tracks[1]))
    pattern = replace(project.sequence.patterns[0], steps=(Step(0, 0, chance_per_mille=500, fade_frames=0), Step(2, 0, fade_frames=0)))
    project = replace(project, sequence=replace(project.sequence, patterns=(pattern,)))
    bundle = verify_bundle(create_bundle(project, sources))
    edit = {"op": "replace-track-slices", "track": "first", "slices": [asdict(SampleSlice(2, 3)), asdict(SampleSlice(0, 2))], "mapping": [{"old": 0, "new": 1}]}
    result = apply_asset_edit(bundle, transaction(bundle, [edit]), {})
    expected = bundle.render().audio.samples
    np.testing.assert_array_equal(result.project.render(result.sources).audio.samples, expected)
    a = compile_sequence(project.sequence, project.sample_rate)
    b = compile_sequence(result.project.sequence, project.sample_rate)
    assert [(e.placement, e.step_index, e.frame) for e in a.events] == [(e.placement, e.step_index, e.frame) for e in b.events]


def test_add_clone_rename_remove_and_route():
    bundle = fixture()
    new = make_buffer(np.array([.2, .3, .4], dtype=np.float32), 8000)
    identity = SourceIdentity.from_audio("fresh", new)
    ops = [{"op": "add-track", "track": {"name": "newtrack", "source": "fresh", "slices": [{"start_frame": 0, "stop_frame": 3}]}},
           {"op": "clone-track", "track": "newtrack", "name": "copy"},
           {"op": "rename-source", "source": "fresh", "name": "renamed"},
           {"op": "route", "placement": "a", "track": "copy"},
           {"op": "remove-track", "track": "first"},
           {"op": "remove-track", "track": "newtrack"},
           {"op": "add-pattern", "pattern": {"name": "extra", "length_ticks": 480, "steps": [{"tick": 0, "slice_index": 0, "fade_frames": 0}]}},
           {"op": "add-placement", "track": "copy", "placement": {"name": "extra", "pattern": "extra", "start_tick": 240}}]
    result = apply_asset_edit(bundle, transaction(bundle, ops, (identity,)), {"fresh": new})
    assert result.renamed_sources == (("fresh", "renamed"),)
    assert result.added_sources == ("renamed",)
    assert result.removed_sources == ("one",)
    assert {t.name for t in result.project.tracks} == {"second", "copy"}
    assert result.sources["renamed"] is new
    assert next(s for s in result.project.sources if s.name == "renamed").sha256 == identity.sha256
    expected = bundle.render().audio.samples.copy()
    expected[:, :3] = new.samples
    expected[:, 2000:2003] = new.samples
    np.testing.assert_array_equal(result.project.render(result.sources).audio.samples, expected)


def test_remove_requires_cascade_and_orphans_pruned():
    bundle = fixture()
    with pytest.raises(SequenceError, match="cascading"):
        apply_asset_edit(bundle, transaction(bundle, [{"op": "remove-track", "track": "first"}]), {})
    data = transaction(bundle, [{"op": "remove-track", "track": "first", "cascade": True}])
    result = apply_asset_edit(bundle, data, {})
    assert result.removed_sources == ("one",)
    assert tuple(p.name for p in result.project.sequence.placements) == ("b",)
    assert len(result.project.sequence.patterns) == 1
    assert len(result.project.routes) == 1
    newer = verify_bundle(create_bundle(result.project, result.sources))
    with pytest.raises(SequenceError, match="last track"):
        apply_asset_edit(newer, transaction(newer, [{"op": "remove-track", "track": "second", "cascade": True}]), {})


def test_remap_unused_and_skipped_indices_are_validated():
    project, sources = project_fixture()
    project = replace(project, tracks=tuple(replace(t, slices=(SampleSlice(0, 1), SampleSlice(1, 3))) for t in project.tracks))
    pattern = replace(project.sequence.patterns[0], steps=(Step(0, 0, chance_per_mille=0), Step(1, 1, chance_per_mille=0)))
    project = replace(project, sequence=replace(project.sequence, patterns=(pattern,)))
    bundle = verify_bundle(create_bundle(project, sources))
    assert used_slice_indices(project, "first") == {0, 1}
    edit = {"op": "replace-track-slices", "track": "first", "slices": [{"start_frame": 0, "stop_frame": 3}],
            "mapping": [{"old": 0, "new": 0}]}
    with pytest.raises(SequenceError, match="all authored"):
        apply_asset_edit(bundle, transaction(bundle, [edit]), {})
    edit["mapping"].append({"old": 1, "new": 0})
    result = apply_asset_edit(bundle, transaction(bundle, [edit]), {})
    assert used_slice_indices(result.project, "first") == {0}
    assert used_slice_indices(result.project, "second") == {0, 1}
    edit["mapping"].append({"old": 1, "new": 0})
    with pytest.raises(SequenceError, match="duplicate old"):
        apply_asset_edit(bundle, transaction(bundle, [edit]), {})


@pytest.mark.parametrize("op", [{"op": "rename-source", "source": "one", "name": "two"},
    {"op": "clone-track", "track": "first", "name": "second"},
    {"op": "add-track", "track": {"name": "new", "source": "unknown", "slices": [{"start_frame": 0, "stop_frame": 1}]}},
    {"op": "remove-track", "track": "first", "cascade": 1},
    {"op": "replace-track-slices", "track": "first", "slices": [{"start_frame": 0, "stop_frame": 10}], "mapping": [{"old": 0, "new": 0}]},
    {"op": "add-pattern", "pattern": {"name": "beat", "length_ticks": 1, "steps": []}},
    {"op": "replace-track-source", "track": "first", "source": "one", "slices": [], "mapping": []}])
def test_invalid_operations_rollback(op):
    bundle = fixture()
    data = transaction(bundle, [{"op": "rename-track", "track": "second", "name": "temporary"}, op])
    before = project_digest(bundle.project)
    # Clone to 'second' is allowed after rename; use the colliding target instead.
    if op.get("op") == "clone-track":
        op = {**op, "name": "temporary"}
        data = transaction(bundle, [{"op": "rename-track", "track": "second", "name": "temporary"}, op])
    with pytest.raises((SequenceError, AudioContractError)):
        apply_asset_edit(bundle, data, {})
    assert project_digest(bundle.project) == before


def test_source_integrity_and_stale_edit_guards():
    bundle = fixture()
    identity = SourceIdentity.from_audio("fresh", bundle.sources["one"])
    data = transaction(bundle, [], (identity,))
    with pytest.raises(SequenceError, match="exactly match"):
        apply_asset_edit(bundle, data, {})
    with pytest.raises(AudioIntegrityError, match="identity mismatch"):
        apply_asset_edit(bundle, data, {"fresh": bundle.sources["two"]})
    with pytest.raises(SequenceError, match="unused"):
        apply_asset_edit(bundle, data, {"fresh": bundle.sources["one"]})
    raw = json.loads(data)
    for key in ("base_bundle_sha256", "base_project_sha256"):
        broken = {**raw, key: "0" * 64}
        with pytest.raises(AudioIntegrityError, match="base project"):
            apply_asset_edit(bundle, json.dumps(broken).encode(), {"fresh": bundle.sources["one"]})
    duplicate = SourceIdentity.from_audio("one", bundle.sources["one"])
    with pytest.raises(SequenceError, match="overwrite"):
        apply_asset_edit(bundle, transaction(bundle, [], (duplicate,)), {"one": bundle.sources["one"]})


def test_combined_asset_budget(monkeypatch):
    bundle = fixture()
    identity = SourceIdentity.from_audio("fresh", bundle.sources["one"])
    from sonumio.audio_core import sample_project_assets as module
    monkeypatch.setattr(module, "MAX_SOURCE_BYTES", 25)
    with pytest.raises(AudioLimitError, match="combined"):
        apply_asset_edit(bundle, transaction(bundle, [], (identity,)), {"fresh": bundle.sources["one"]})


@pytest.mark.parametrize("raw", [b"", b"\xff", b"[]", b'{"format":NaN}', b'{"format":1,"format":2}'])
def test_invalid_json(raw):
    with pytest.raises(SequenceError):
        parse_asset_edit(raw)


def test_cli_source_edit(tmp_path, capsys):
    bundle = fixture()
    base = tmp_path / "base.zip"
    base.write_bytes(create_bundle(bundle.project, bundle.sources))
    audio = make_buffer(np.array([-.25, .5, -.75, .25], dtype=np.float32), 8000)
    identity = SourceIdentity.from_audio("new", audio)
    wav = tmp_path / "new.wav"
    wav.write_bytes(encode_wav_bytes(audio))
    edits = tmp_path / "edits.json"
    edits.write_bytes(transaction(bundle, [replacement()], (identity,)))
    output = tmp_path / "out.zip"
    args = ["asset-edit", str(base), str(edits), "--source", f"new={wav}", "--output", str(output)]
    assert main(args + ["--expected-output-sha256", "0" * 64]) == 2
    assert not output.exists()
    capsys.readouterr()
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["added_sources"] == ["new"]
    assert read_bundle(output).project == apply_asset_edit(bundle, edits.read_bytes(), {"new": audio}).project
    assert main(["asset-edit", str(base), str(edits), "--source", f"new={wav}", "--output", str(base), "--overwrite"]) == 2
    assert "alias" in capsys.readouterr().err
