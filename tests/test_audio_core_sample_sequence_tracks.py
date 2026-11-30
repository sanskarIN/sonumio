from dataclasses import replace

import numpy as np
import pytest

from sonumio.audio_core.contracts import AudioLayout, make_buffer
from sonumio.audio_core.errors import AudioContractError, AudioLimitError
from sonumio.audio_core.sample_sequence import (
    Pattern, Placement, SequenceError, SequencePlan, Step, TempoMap, TempoPoint,
)
from sonumio.audio_core.sample_sequence_tracks import (
    PlacementRoute, SampleTrack, render_multitrack,
)
from sonumio.audio_core.sample_slicer import SampleSlice


def fixture():
    a = SampleTrack("kick", make_buffer(np.array([.5, 1.], dtype=np.float32), 8000),
                    (SampleSlice(0, 2),), .5)
    b = SampleTrack("snare", make_buffer(np.array([.25, .75], dtype=np.float32), 8000),
                    (SampleSlice(0, 2),), 1.)
    pattern = Pattern("beat", 480, (Step(0, 0, fade_frames=0),))
    plan = SequencePlan(TempoMap(480, (TempoPoint(0, 120000),)), 960, (pattern,),
                        (Placement("a", "beat", 0, 2), Placement("b", "beat", 0, 1)))
    routes = (PlacementRoute("a", "kick"), PlacementRoute("b", "snare"))
    return plan, (a, b), routes


def test_multi_source_exact_mix_and_report():
    plan, tracks, routes = fixture()
    result = render_multitrack(plan, tracks, routes, channels=1, gain=1.)
    expected = np.zeros(8000, dtype=np.float32)
    expected[:2] = [.5, 1.25]
    expected[4000:4002] = [.25, .5]
    np.testing.assert_array_equal(result.audio.samples[0], expected)
    report = result.report
    assert report.output_peak == 1.25
    assert report.overrange_fraction == 1 / 8000
    assert report.output_rms == pytest.approx(np.sqrt(np.mean(expected.astype(np.float64)**2)))
    assert report.peak_polyphony == 2
    assert report.event_count == 3
    assert [(t.track, t.events, t.peak) for t in report.tracks] == [("kick", 2, .5), ("snare", 1, .75)]
    assert report.as_dict()["clipping_applied"] is False


def test_input_order_independence_and_master_gain():
    plan, tracks, routes = fixture()
    before = [t.source.samples.copy() for t in tracks]
    a = render_multitrack(plan, tracks, routes, channels=1, gain=.4)
    b = render_multitrack(replace(plan, placements=plan.placements[::-1]), tracks[::-1],
                          routes[::-1], channels=1, gain=.4)
    np.testing.assert_array_equal(a.audio.samples, b.audio.samples)
    assert a.report == b.report
    assert a.report.output_peak == .5
    assert a.report.overrange_fraction == 0
    for t, expected in zip(tracks, before):
        np.testing.assert_array_equal(t.source.samples, expected)


def test_standard_mono_and_stereo_mix():
    plan, tracks, routes = fixture()
    stereo = make_buffer(np.array([[.25, .75], [.5, 1.]], dtype=np.float32), 8000)
    result = render_multitrack(plan, (tracks[0], replace(tracks[1], source=stereo)), routes, gain=1.)
    np.testing.assert_allclose(result.audio.samples[:, :2],
        stereo.samples + np.array([.25, .5]) / np.sqrt(2), rtol=1e-6)
    assert result.audio.channels == 2


@pytest.mark.parametrize("routes", [(), (PlacementRoute("a", "kick"),),
    (PlacementRoute("a", "kick"), PlacementRoute("a", "snare")),
    (PlacementRoute("a", "kick"), PlacementRoute("b", "unknown")),
    (PlacementRoute("a", "kick"), PlacementRoute("c", "snare"))])
def test_invalid_routes(routes):
    plan, tracks, _ = fixture()
    with pytest.raises(SequenceError):
        render_multitrack(plan, tracks, routes)


def test_track_contracts_and_clock_rejection():
    plan, tracks, routes = fixture()
    with pytest.raises(SequenceError, match="duplicate track"):
        render_multitrack(plan, (tracks[0], tracks[0]), routes)
    wrong_rate = make_buffer(np.ones(2, dtype=np.float32), 16000)
    with pytest.raises(SequenceError, match="sample rates"):
        render_multitrack(plan, (tracks[0], replace(tracks[1], source=wrong_rate)), routes)
    stereo = make_buffer(np.ones((2, 2), dtype=np.float32), 8000)
    with pytest.raises(SequenceError, match="downmix"):
        render_multitrack(plan, (tracks[0], replace(tracks[1], source=stereo)), routes, channels=1)
    custom = make_buffer(np.ones((2, 2), dtype=np.float32), 8000,
                         layout=AudioLayout(2, "stereo", ("R", "L")))
    with pytest.raises(SequenceError, match="layout"):
        render_multitrack(plan, (tracks[0], replace(tracks[1], source=custom)), routes)
    with pytest.raises(SequenceError, match="slice exceeds"):
        replace(tracks[0], slices=(SampleSlice(0, 3),))


def test_global_voice_limit_across_tracks():
    plan, tracks, routes = fixture()
    p = replace(plan.patterns[0], steps=tuple(Step(0, 0) for _ in range(33)))
    with pytest.raises(AudioLimitError, match="global active voice"):
        render_multitrack(replace(plan, patterns=(p,)), tracks, routes)


def test_global_voice_limit_half_open_boundary():
    plan, tracks, routes = fixture()
    # The first 64 voices end exactly where the next 64 begin.
    p = Pattern("beat", 480, tuple(Step(0, 0, fade_frames=0) for _ in range(32)) +
                tuple(Step(1, 0, fade_frames=0) for _ in range(32)))
    result = render_multitrack(replace(plan, patterns=(p,)), tracks, routes)
    assert result.report.peak_polyphony == 64


def test_missing_slice_and_voice_tail_rejected_before_render():
    plan, tracks, routes = fixture()
    missing = replace(plan.patterns[0], steps=(Step(0, 1),))
    with pytest.raises(AudioContractError, match="missing track slice"):
        render_multitrack(replace(plan, patterns=(missing,)), tracks, routes)
    tail = replace(plan.patterns[0], steps=(Step(479, 0, rate=.125, fade_frames=0),))
    p = replace(plan, patterns=(tail,))
    with pytest.raises(AudioContractError, match="extends past"):
        render_multitrack(p, tracks, routes)
    assert render_multitrack(p, tracks, routes, tail_frames=20).audio.frames == 8020


def test_skipped_and_unused_tracks_are_silent():
    plan, tracks, routes = fixture()
    p = replace(plan.patterns[0], steps=(Step(0, 0, chance_per_mille=0),))
    result = render_multitrack(replace(plan, patterns=(p,)), tracks, routes)
    assert result.report.peak_polyphony == 0
    assert result.report.skipped_count == 3
    assert result.report.output_peak == 0
    assert all(t.events == 0 and t.rms == 0 for t in result.report.tracks)
    assert not np.any(result.audio.samples)


def test_budget_rejection_before_render(monkeypatch):
    from sonumio.audio_core import sample_sequence_tracks as module
    plan, tracks, routes = fixture()
    def forbidden(*args, **kwargs):
        raise AssertionError("render must not begin before budget validation")
    monkeypatch.setattr(module, "render_sampler", forbidden)
    monkeypatch.setattr(module, "MAX_TRACK_OUTPUT_SAMPLES", 1)
    with pytest.raises(AudioLimitError, match="output sample work"):
        render_multitrack(plan, tracks, routes)
    monkeypatch.setattr(module, "MAX_TRACK_OUTPUT_SAMPLES", 35_000_000)
    monkeypatch.setattr(module, "MAX_SAMPLER_WORK_BYTES", 1)
    with pytest.raises(AudioLimitError, match="sampler work memory"):
        render_multitrack(plan, tracks, routes)
    monkeypatch.setattr(module, "MAX_SAMPLER_WORK_BYTES", 192 * 1024 * 1024)
    monkeypatch.setattr(module, "MAX_MIX_WORK_BYTES", 1)
    with pytest.raises(AudioLimitError, match="mix memory"):
        render_multitrack(plan, tracks, routes)


def test_timeline_geometry_matches_render_without_synthesis(monkeypatch):
    from sonumio.audio_core import sample_sequence_tracks as module
    plan, tracks, routes = fixture()
    actual = render_multitrack(plan, tracks, routes, channels=1, gain=1.)
    def fail(*args, **kwargs):
        raise AssertionError("timeline must not synthesize PCM")
    monkeypatch.setattr(module, "render_sampler", fail)
    report = module.inspect_multitrack(plan, tracks, routes, channels=1)
    assert report.frames == actual.audio.frames == 8000
    assert report.peak_polyphony == actual.report.peak_polyphony == 2
    assert report.event_count == actual.report.event_count == 3
    assert report.scheduled_voice_frames == 6
    assert report.occupied_frames == 4
    assert report.output_pcm_bytes == 32000
    assert report.routed_source_bytes == 16
    assert [(v.track, v.start_frame, v.stop_frame) for v in report.voices] == [
        ("kick", 0, 2), ("snare", 0, 2), ("kick", 4000, 4002)]
    assert [(t.track, t.occupied_frames, t.first_frame, t.last_stop_frame) for t in report.tracks] == [
        ("kick", 4, 0, 4002), ("snare", 2, 0, 2)]
    assert report.as_dict()["pcm_rendered"] is False
    assert "voices" not in report.as_dict()
    assert len(report.as_dict(include_voices=True)["voices"]) == 3
    with pytest.raises(SequenceError):
        report.as_dict(include_voices=1)


def test_timeline_empty_and_zero_velocity():
    from sonumio.audio_core.sample_sequence_tracks import inspect_multitrack
    plan, tracks, routes = fixture()
    empty = inspect_multitrack(replace(plan, placements=()), tracks, (), channels=1)
    assert empty.event_count == empty.occupied_frames == empty.peak_polyphony == 0
    assert all(t.first_frame is None and t.last_stop_frame is None for t in empty.tracks)
    pattern = replace(plan.patterns[0], steps=(replace(plan.patterns[0].steps[0], velocity=0),))
    silent = inspect_multitrack(replace(plan, patterns=(pattern,)), tracks, routes, channels=1)
    assert silent.occupied_frames == 4
    assert all(v.velocity == 0 for v in silent.voices)


def test_timeline_fractional_playback_and_tail():
    from sonumio.audio_core.sample_sequence_tracks import inspect_multitrack
    plan, tracks, routes = fixture()
    pattern = replace(plan.patterns[0], steps=(Step(479, 0, rate=.125, reverse=True, fade_frames=0),))
    changed = replace(plan, patterns=(pattern,))
    with pytest.raises(AudioContractError, match="extends past"):
        inspect_multitrack(changed, tracks, routes, channels=1)
    report = inspect_multitrack(changed, tracks, routes, channels=1, tail_frames=16)
    assert report.frames == 8016
    assert all(v.stop_frame - v.start_frame == 16 and v.reversed for v in report.voices)
    assert report.scheduled_voice_frames == 48
    assert report.occupied_frames == 32


def test_timeline_input_order_independence():
    from sonumio.audio_core.sample_sequence_tracks import inspect_multitrack
    plan, tracks, routes = fixture()
    a = inspect_multitrack(plan, tracks, routes)
    b = inspect_multitrack(replace(plan, placements=plan.placements[::-1]), tracks[::-1], routes[::-1])
    assert a == b
