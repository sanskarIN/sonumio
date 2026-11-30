from dataclasses import replace
import json

import numpy as np
import pytest

from sonumio.audio_core.contracts import make_buffer
from sonumio.audio_core.errors import AudioLimitError
from sonumio.audio_core.sample_project_compare import compare_manifests, compare_pcm, compare_projects, schedule_snapshot
from sonumio.audio_core.sample_project_cli import main
from sonumio.audio_core.sample_sequence import SequenceError, TempoMap, TempoPoint, Step
from sonumio.audio_core.sample_sequence_bundle import create_bundle, verify_bundle
from sonumio.audio_core.sample_sequence_edit import rename_pattern
from sonumio.audio_core.sample_sequence_preview import FrameRegion
from sonumio.audio_core.sample_sequence_project import SourceIdentity
from sonumio.audio_core.sample_sequence_tracks import PlacementRoute
from test_audio_core_sample_sequence_project import project_fixture


def verified(project, sources):
    return verify_bundle(create_bundle(project, sources))


def test_identical_project_and_pcm():
    project, sources = project_fixture()
    bundle = verified(project, sources)
    report = compare_projects(bundle, bundle, region=FrameRegion(0, 8000))
    assert not report.manifest.changed
    assert report.schedule.unchanged_count == 2
    assert not report.schedule.changes
    assert report.pcm.full_output_compared
    assert report.pcm.differing_frames == report.pcm.bitwise_differing_frames == 0
    assert report.pcm.before_pcm_sha256 == report.pcm.after_pcm_sha256
    assert report.pcm.channels[0].rms_error == 0
    assert report.pcm.channels[0].signal_to_error_db is None
    assert report.pcm.first_differing_frame is None
    assert report.as_dict()["pcm"]["sample_bits_equal"]
    assert not report.as_dict()["schedule"]["pcm_equivalence_proven"]


def test_pattern_rename_manifest_only():
    project, sources = project_fixture()
    renamed = replace(project, sequence=rename_pattern(project.sequence, "beat", "renamed"))
    report = compare_projects(verified(project, sources), verified(renamed, sources), region=FrameRegion(0, 8))
    assert report.manifest.changed
    assert report.manifest.summary()["entity_counts"] == {"pattern": {"added": 1, "removed": 1, "modified": 0},
                                                           "placement": {"added": 0, "removed": 0, "modified": 2}}
    assert report.schedule.before_sha256 == report.schedule.after_sha256
    assert report.schedule.unchanged_count == 2
    assert report.pcm.differing_frames == 0
    assert not report.pcm.full_output_compared


def test_track_gain_and_source_replacement_detected():
    project, sources = project_fixture()
    new_source = make_buffer(np.array([.5, -.5, .75], dtype=np.float32), 8000)
    updated_sources = {**sources, "one": new_source}
    modified = replace(project, sources=(SourceIdentity.from_audio("one", new_source), project.sources[1]),
                       tracks=(project.tracks[0], replace(project.tracks[1], gain=.25)))
    report = compare_projects(verified(project, sources), verified(modified, updated_sources), region=FrameRegion(0, 8000))
    assert dict(report.schedule.changed_fields) == {"source_sha256": 1, "track_gain": 1}
    assert report.schedule.modified_count == 2
    assert report.pcm.differing_frames == 3
    assert report.pcm.first_differing_frame == 0
    assert report.pcm.last_differing_frame == 4002
    assert report.pcm.channels[0].peak_absolute_error == .25
    assert report.pcm.channels[0].differing_samples == 3
    expected_error = project.render(sources).audio.samples.astype(np.float64) - modified.render(updated_sources).audio.samples.astype(np.float64)
    assert report.pcm.channels[0].rms_error == pytest.approx(np.sqrt(np.mean(expected_error ** 2)))
    assert report.pcm.channels[0].signal_to_error_db is not None


def test_tempo_event_removal_and_route_changes():
    project, sources = project_fixture()
    original = project.sequence.patterns[0]
    new_pattern = replace(original, steps=(Step(0, 0, chance_per_mille=0), Step(2, 0, fade_frames=0)))
    modified = replace(project, sequence=replace(project.sequence, patterns=(new_pattern,),
                            tempo=TempoMap(480, (TempoPoint(0, 60000),))),
                            routes=(PlacementRoute("a", "second"), project.routes[1]))
    report = compare_projects(verified(project, sources), verified(modified, sources))
    assert report.schedule.added_count == 2
    assert report.schedule.removed_count == 2
    assert report.schedule.modified_count == 0
    assert {c.field for c in report.schedule.settings} == {"frames", "candidate_count", "skipped_count"}
    assert report.pcm is None
    details = report.as_dict(details=True)
    assert len(details["schedule"]["changes"]) == 4
    assert {c["kind"] for c in details["manifest"]["entities"]} == {"pattern", "route"}


def test_master_gain_separate_from_voice_changes():
    project, sources = project_fixture()
    after = replace(project, gain=.5)
    report = compare_projects(verified(project, sources), verified(after, sources), region=FrameRegion(0, 3))
    assert report.schedule.unchanged_count == 2
    assert {c.field for c in report.schedule.settings} == {"master_gain"}
    assert report.pcm.channels[0].peak_absolute_error == .375
    assert report.pcm.differing_frames == 3
    assert report.pcm.channels[0].signal_to_error_db == pytest.approx(20 * np.log10(2))


def test_order_changes_do_not_assume_pcm_changes():
    project, sources = project_fixture()
    after = replace(project, tracks=project.tracks[::-1], sources=project.sources[::-1], routes=project.routes[::-1],
                    sequence=replace(project.sequence, placements=project.sequence.placements[::-1]))
    diff = compare_manifests(project, after)
    assert diff.changed and not diff.entities
    assert {c.field for c in diff.order_changes} == {"track", "source", "route", "placement"}
    report = compare_projects(verified(project, sources), verified(after, sources), region=FrameRegion(0, 8000))
    assert not report.schedule.order_changed
    assert report.schedule.before_sha256 == report.schedule.after_sha256
    assert report.pcm.differing_frames == 0


def test_pcm_incompatible_clock_topology_and_bounds(monkeypatch):
    project, sources = project_fixture()
    bundle = verified(project, sources)
    other = verified(replace(project, channels=2), sources)
    with pytest.raises(SequenceError, match="topology"):
        compare_pcm(bundle, other, FrameRegion(0, 1))
    with pytest.raises(SequenceError, match="inside both"):
        compare_pcm(bundle, bundle, FrameRegion(0, 8001))
    from sonumio.audio_core import sample_project_compare as module
    monkeypatch.setattr(module, "MAX_PCM_COMPARISON_SAMPLES", 2)
    with pytest.raises(AudioLimitError, match="sample budget"):
        compare_pcm(bundle, bundle, FrameRegion(0, 3))


def test_source_rename_keeps_effective_schedule():
    project, sources = project_fixture()
    renamed = replace(project, sources=(replace(project.sources[0], name="new"), project.sources[1]),
                      tracks=(replace(project.tracks[0], source="new"), project.tracks[1]))
    a = verified(project, sources)
    b = verified(renamed, {"new": sources["one"], "two": sources["two"]})
    assert schedule_snapshot(a).sha256 == schedule_snapshot(b).sha256


def test_cli_comparison(tmp_path, capsys):
    project, sources = project_fixture()
    a, b = tmp_path / "before.zip", tmp_path / "after.zip"
    a.write_bytes(create_bundle(project, sources))
    b.write_bytes(create_bundle(replace(project, gain=.5), sources))
    assert main(["compare", str(a), str(b), "--region", "0", "3", "--details"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["manifest"]["changed"] and report["pcm_compared"]
    assert report["pcm"]["differing_frames"] == 3
    assert main(["compare", str(a), str(b), "--region", "0", "9000"]) == 2
    assert "inside both" in capsys.readouterr().err
