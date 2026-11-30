from dataclasses import asdict, replace
import json

import numpy as np
import pytest

from sonumio.audio_core.contracts import make_buffer
from sonumio.audio_core.errors import AudioIntegrityError, AudioLimitError
from sonumio.audio_core.sample_project_authoring import (
    DraftSource, DraftTrack, ProjectDraft, SliceRecipe, author_project, encode_draft, parse_draft, resolve_slices,
)
from sonumio.audio_core.sample_musical_grid import encode_grid_score
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_bundle import read_bundle
from sonumio.audio_core.sample_sequence_project import SourceIdentity
from sonumio.audio_core.sample_sequence_tracks import PlacementRoute
from sonumio.audio_core.sample_slicer import SampleSlice
from sonumio.audio_core.sample_project_cli import main
from sonumio.audio_core.waveio import encode_wav_bytes
from test_audio_core_sample_sequence_project import project_fixture
from test_audio_core_sample_musical_grid import score_fixture


def test_equal_slice_coverage_and_explicit_ranges():
    audio = make_buffer(np.arange(11, dtype=np.float32), 8000)
    result = resolve_slices(audio, SliceRecipe("equal", count=3))
    assert [(s.start_frame, s.stop_frame) for s in result.slices] == [(0, 3), (3, 7), (7, 11)]
    assert result.adjustments == ()
    explicit = (SampleSlice(4, 7, "overlap"), SampleSlice(0, 8))
    assert resolve_slices(audio, SliceRecipe("explicit", slices=explicit)).slices == explicit
    assert resolve_slices(audio, SliceRecipe()).slices[0].frames == 11


def test_boundary_refinement_prefers_crossings_and_small_peak():
    audio = make_buffer(np.array([.9,.9,.8,.7,.7,.1,-.1,-.8,-.9,-.9], dtype=np.float32), 8000)
    result = resolve_slices(audio, SliceRecipe("markers", markers=(4,), snap_radius=3))
    assert result.adjustments[0].chosen_frame == 6
    assert result.adjustments[0].channels_crossing == 1
    assert result.adjustments[0].local_peak == pytest.approx(.1)
    assert [(s.start_frame, s.stop_frame) for s in result.slices] == [(0, 6), (6, 10)]
    assert not result.as_dict()["zero_crossing_guaranteed"]
    assert audio.samples[0, 6] == pytest.approx(-.1)


def test_stereo_crossing_count_and_minimum_partition():
    audio = make_buffer(np.array([[1,1,.1,-.1,-.5,-.5,.7,.7], [1,1,.1,.1,-.5,-.5,.7,.7]], dtype=np.float32), 8000)
    result = resolve_slices(audio, SliceRecipe("markers", markers=(3,), snap_radius=3))
    assert result.adjustments[0].chosen_frame == 6 or result.adjustments[0].chosen_frame == 4
    # Frame 4 has only one crossing; frame 6 has two and is preferred.
    assert result.adjustments[0].chosen_frame == 6
    assert result.adjustments[0].channels_crossing == 2
    result = resolve_slices(audio, SliceRecipe("markers", markers=(3, 5), snap_radius=5, min_frames=2))
    assert all(s.frames >= 2 for s in result.slices)
    assert result.slices[0].start_frame == 0 and result.slices[-1].stop_frame == 8
    assert all(a.stop_frame == b.start_frame for a, b in zip(result.slices, result.slices[1:]))


@pytest.mark.parametrize("factory", [lambda: SliceRecipe("unknown"), lambda: SliceRecipe("whole", count=2),
    lambda: SliceRecipe("equal", count=0), lambda: SliceRecipe("markers", markers=(2, 2)),
    lambda: SliceRecipe("markers", markers=(3, 2)), lambda: SliceRecipe("markers", markers=(True,)),
    lambda: SliceRecipe("explicit"), lambda: SliceRecipe("explicit", slices=(SampleSlice(0, 1),), snap_radius=1),
    lambda: SliceRecipe("equal", markers=(3,)), lambda: SliceRecipe("equal", min_frames=0)])
def test_invalid_recipe(factory):
    with pytest.raises(SequenceError):
        factory()


def test_slice_bounds_and_budget(monkeypatch):
    audio = make_buffer(np.ones(8, dtype=np.float32), 8000)
    for recipe in (SliceRecipe("equal", count=9), SliceRecipe("markers", markers=(8,)),
                   SliceRecipe("markers", markers=(1,), min_frames=2),
                   SliceRecipe("explicit", slices=(SampleSlice(0, 9),))):
        with pytest.raises(SequenceError):
            resolve_slices(audio, recipe)
    from sonumio.audio_core import sample_project_authoring as module
    monkeypatch.setattr(module, "MAX_BOUNDARY_SEARCH", 2)
    with pytest.raises(AudioLimitError, match="refinement"):
        resolve_slices(audio, SliceRecipe("markers", markers=(4,), snap_radius=3))


def draft_fixture():
    project, sources = project_fixture()
    draft = ProjectDraft(project.sequence, tuple(DraftSource(s.name, s.sha256) for s in project.sources),
                         tuple(DraftTrack(t.name, t.source, SliceRecipe("explicit", slices=t.slices), t.gain) for t in project.tracks),
                         project.routes, project.channels, project.gain)
    return draft, project, sources


def test_author_draft_exact_project_and_roundtrip():
    draft, project, sources = draft_fixture()
    assert parse_draft(encode_draft(draft)) == draft
    result = author_project(draft, sources)
    assert result.project == project
    assert result.summary()["source_identities_verified"]
    assert result.summary()["slice_reports"]["first"]["mode"] == "explicit"
    np.testing.assert_array_equal(result.project.render(sources).audio.samples, project.render(sources).audio.samples)


def test_draft_integrity_and_sample_clock():
    draft, project, sources = draft_fixture()
    with pytest.raises(AudioIntegrityError, match="digest"):
        author_project(draft, {"one": sources["two"], "two": sources["one"]})
    with pytest.raises(SequenceError, match="exactly match"):
        author_project(draft, {"one": sources["one"]})
    with pytest.raises(SequenceError, match="clocks"):
        author_project(draft, {**sources, "one": make_buffer(sources["one"].samples, 16000)})


@pytest.mark.parametrize("update", [lambda d: d.update(format="bad"), lambda d: d.pop("sequence"),
    lambda d: d.update(score={}), lambda d: d["sources"][0].update(expected_sha256="bad"),
    lambda d: d["tracks"][0].update(source="unknown"), lambda d: d["tracks"][0]["recipe"].update(unknown=1),
    lambda d: d["routes"][0].update(track="unknown"), lambda d: d["routes"][0].update(placement="b")])
def test_draft_schema(update):
    draft, _, _ = draft_fixture()
    raw = json.loads(encode_draft(draft))
    update(raw)
    with pytest.raises(SequenceError):
        parse_draft(json.dumps(raw).encode())


def test_author_grid_score_directly():
    score = score_fixture()
    raw = {"format":"sonumio-sample-project-draft-v1", "score":json.loads(encode_grid_score(score)),
           "sources":[{"name":"kit"}], "tracks":[{"name":"drums","source":"kit","recipe":{"mode":"equal","count":3}}],
           "routes":[{"placement":"main","track":"drums"},{"placement":"finish","track":"drums"}], "channels":1}
    draft = parse_draft(json.dumps(raw).encode())
    assert draft.sequence == score.compile()
    audio = make_buffer(np.array([.25,-.25,.5,-.5,.75,-.75], dtype=np.float32), 8000)
    result = author_project(draft, {"kit":audio})
    assert len(result.project.tracks[0].slices) == 3
    assert result.project.render({"kit":audio}).report.event_count == 12


def test_cli_author_wavs(tmp_path, capsys):
    draft, project, sources = draft_fixture()
    path = tmp_path / "draft.json"
    path.write_bytes(encode_draft(draft))
    output = tmp_path / "project.zip"
    args = ["author", str(path), "--output", str(output)]
    for name, audio in sources.items():
        wav = tmp_path / f"{name}.wav"
        wav.write_bytes(encode_wav_bytes(audio))
        args += ["--source", f"{name}={wav}"]
    assert main(args + ["--expected-output-sha256", "0" * 64]) == 2
    assert not output.exists()
    capsys.readouterr()
    assert main(args) == 0
    assert read_bundle(output).project == project
    report = json.loads(capsys.readouterr().out)
    assert report["events"] == 2 and report["frames"] == 8000
