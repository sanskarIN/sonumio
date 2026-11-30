from dataclasses import replace

import numpy as np
import pytest

from sonumio.audio_core.contracts import make_buffer
from sonumio.audio_core.errors import AudioLimitError, AudioIntegrityError
from sonumio.audio_core.sample_sequence import Pattern, Placement, SequenceError, SequencePlan, Step, TempoMap, TempoPoint
from sonumio.audio_core.sample_sequence_preview import (
    FrameRegion, GainPoint, GainCurve, TrackControl, PreviewOptions, render_preview, preview_project,
)
from sonumio.audio_core.sample_sequence_tracks import PlacementRoute, SampleTrack, render_multitrack
from sonumio.audio_core.sample_slicer import SampleSlice
from test_audio_core_sample_sequence_project import project_fixture


def fixture(channels=2, stereo_source=False):
    rng = np.random.default_rng(451)
    source = make_buffer(rng.uniform(-.9, .9, (2 if stereo_source else 1, 91)).astype(np.float32), 8000)
    other = make_buffer(rng.uniform(-.9, .9, 91).astype(np.float32), 8000)
    patterns = (
        Pattern("a", 20, (Step(0, 0, rate=.7, reverse=True, fade_frames=21),
                          Step(1, 1, rate=1.33, fade_frames=13),
                          Step(2, 1, chance_per_mille=0))),
        Pattern("b", 20, (Step(2, 0, pan=.4 if channels == 2 else 0., rate=.125, fade_frames=90),
                          Step(10, 1, rate=4, reverse=True, fade_frames=2))),
    )
    plan = SequencePlan(TempoMap(100, (TempoPoint(0, 120000), TempoPoint(30, 130000))),
                        100, patterns, (Placement("pa", "a", 0, repeats=2),
                                        Placement("pb", "b", 20, repeats=2)), seed=42)
    slices = (SampleSlice(2, 50), SampleSlice(51, 90))
    tracks = (SampleTrack("z", source, slices, .82), SampleTrack("a", other, slices, .72))
    routes = (PlacementRoute("pa", "z"), PlacementRoute("pb", "a"))
    return plan, tracks, routes


@pytest.mark.parametrize("channels,stereo", [(1, False), (2, False), (2, True)])
@pytest.mark.parametrize("start,stop", [(0, 1), (1, 20), (20, 60), (45, 160), (400, 1300), (2000, 3500)])
def test_region_exact_crop(channels, stereo, start, stop):
    plan, tracks, routes = fixture(channels, stereo)
    full = render_multitrack(plan, tracks, routes, channels=channels, gain=.71)
    region = FrameRegion(start, stop)
    preview = render_preview(plan, tracks, routes, PreviewOptions(region), channels=channels, gain=.71)
    np.testing.assert_array_equal(preview.audio.samples, full.audio.samples[:, start:stop])
    assert preview.report.region == region
    assert preview.report.full_event_count == full.report.event_count
    assert preview.report.skipped_count == full.report.skipped_count
    assert preview.stems == ()


def test_reconstruct_master_from_stems_and_partition_invariance():
    plan, tracks, routes = fixture()
    full = render_multitrack(plan, tracks, routes, gain=.71)
    result = render_preview(plan, tracks, routes, PreviewOptions(FrameRegion(0, full.audio.frames), retain_stems=True), gain=.71)
    assert [s.name for s in result.stems] == ["a", "z"]
    reconstructed = np.zeros_like(result.audio.samples, dtype=np.float64)
    for stem in result.stems:
        reconstructed += stem.audio.samples
    np.testing.assert_array_equal((reconstructed * .71).astype(np.float32), full.audio.samples)
    assert result.report.as_dict()["stem_stage"] == "post-track/pre-master"
    curve = GainCurve((GainPoint(2, .1), GainPoint(850, 1.3), GainPoint(1600, .9)))
    controls = (TrackControl("a", gain=.7, curve=curve),)
    options = PreviewOptions(FrameRegion(0, 1800), controls, curve, True)
    whole = render_preview(plan, tracks, routes, options)
    parts = [render_preview(plan, tracks, routes, replace(options, region=FrameRegion(a, b)))
             for a,b in [(0, 17), (17, 832), (832, 1800)]]
    np.testing.assert_array_equal(np.concatenate([p.audio.samples for p in parts], axis=1), whole.audio.samples)
    for i in range(2):
        np.testing.assert_array_equal(np.concatenate([p.stems[i].audio.samples for p in parts], axis=1), whole.stems[i].audio.samples)


def test_solo_mute_and_master_automation():
    project, sources = project_fixture()
    region = FrameRegion(3998, 4005)
    options = PreviewOptions(region, (TrackControl("second", solo=True, gain=2),),
                             GainCurve((GainPoint(4000, 0), GainPoint(4002, 1))), True)
    result = preview_project(project, sources, options)
    expected = np.zeros(7, dtype=np.float32)
    expected[2:5] = sources["two"].samples[0] * np.array([0., .5, 1.], dtype=np.float32)
    np.testing.assert_array_equal(result.audio.samples[0], expected)
    assert not result.report.tracks[0].active
    assert result.report.tracks[1].active
    assert result.report.region_voice_count == 1
    assert result.report.rendered_voice_frames == 3
    assert np.count_nonzero(result.stems[0].audio.samples) == 0
    both = preview_project(project, sources, replace(options, controls=(TrackControl("second", solo=True, mute=True),)))
    assert not np.any(both.audio.samples)


def test_gain_curve_absolute_frames_and_hold():
    points = (GainPoint(2, 0), GainPoint(4, 1), GainPoint(6, .5))
    region = FrameRegion(0, 8)
    np.testing.assert_array_equal(GainCurve(points).values(region), [0, 0, 0, .5, 1, .75, .5, .5])
    np.testing.assert_array_equal(GainCurve(points, "hold").values(region), [0, 0, 0, 0, 1, 1, .5, .5])
    assert FrameRegion(2, 5).intersection(5, 8) is None
    assert FrameRegion(2, 5).intersection(0, 3) == (2, 3)
    project, _ = project_fixture()
    assert FrameRegion.from_ticks(project.sequence, 8000, 480, 960) == FrameRegion(4000, 8000)


@pytest.mark.parametrize("factory", [lambda: FrameRegion(2, 2), lambda: FrameRegion(True, 3),
    lambda: GainPoint(-1, 1), lambda: GainPoint(0, float("nan")), lambda: GainPoint(0, 3),
    lambda: GainCurve(()), lambda: GainCurve((GainPoint(2, 1), GainPoint(1, 1))),
    lambda: GainCurve((GainPoint(0, 1),), "cubic"), lambda: TrackControl("a", mute=1),
    lambda: TrackControl("a", curve=1), lambda: PreviewOptions(FrameRegion(0, 1), retain_stems=1),
    lambda: PreviewOptions(FrameRegion(0, 1), (TrackControl("a"), TrackControl("a")))])
def test_invalid_options(factory):
    with pytest.raises(SequenceError):
        factory()


def test_reject_invalid_geometry_and_source_and_limits(monkeypatch):
    project, sources = project_fixture()
    with pytest.raises(SequenceError, match="unknown"):
        preview_project(project, sources, PreviewOptions(FrameRegion(0, 1), (TrackControl("missing"),)))
    with pytest.raises(SequenceError, match="region exceeds"):
        preview_project(project, sources, PreviewOptions(FrameRegion(0, 8001)))
    with pytest.raises(SequenceError, match="outside compiled"):
        preview_project(project, sources, PreviewOptions(FrameRegion(0, 1), master_curve=GainCurve((GainPoint(8000, 1),))))
    with pytest.raises(AudioIntegrityError):
        preview_project(project, {"one": sources["two"], "two": sources["one"]}, PreviewOptions(FrameRegion(0, 1)))
    from sonumio.audio_core import sample_sequence_preview as module
    monkeypatch.setattr(module, "MAX_REGION_WORK_BYTES", 10)
    with pytest.raises(AudioLimitError, match="memory"):
        preview_project(project, sources, PreviewOptions(FrameRegion(0, 10)))
