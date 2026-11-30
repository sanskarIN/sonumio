"""Integration checks using the existing Sonumio PCM and sampler contracts."""
import numpy as np
import pytest

from sonumio.audio_core.contracts import make_buffer
from sonumio.audio_core.errors import AudioContractError, AudioLimitError
from sonumio.audio_core.sample_slicer import SampleSlice
from sonumio.audio_core.sample_sequence import (
    Pattern, Placement, SequencePlan, Step, TempoMap, TempoPoint, render_sequence,
)


def plan(steps, *, length=480, repeats=1):
    return SequencePlan(TempoMap(480, (TempoPoint(0, 120000),)), length * repeats,
                        (Pattern("beat", length, steps),),
                        (Placement("part", "beat", 0, repeats),))


def test_render_exact_repeat_reverse_gain_and_immutable_source():
    original = np.array([.25, .5, .75, 1.], dtype=np.float32)
    source = make_buffer(original, 8000)
    before = source.samples.copy()
    slices = (SampleSlice(0, 4),)
    p = plan((Step(0, 0, velocity=.5, fade_frames=0),
              Step(240, 0, reverse=True, fade_frames=0)), repeats=2)
    compiled, result = render_sequence(source, slices, p, channels=1, gain=.5)
    assert compiled.frames == result.audio.frames == 8000
    assert [e.frame for e in compiled.events] == [0, 2000, 4000, 6000]
    expected = np.zeros(8000, dtype=np.float32)
    expected[0:4] = expected[4000:4004] = original * .25
    expected[2000:2004] = expected[6000:6004] = original[::-1] * .5
    np.testing.assert_array_equal(result.audio.samples[0], expected)
    np.testing.assert_array_equal(source.samples, before)
    assert result.report.trigger_count == 4
    assert result.report.peak_polyphony == 1


def test_render_mono_pan_and_fractional_rate():
    source = make_buffer(np.array([.2, .4, .6, .8], dtype=np.float32), 8000)
    p = plan((Step(0, 0, pan=-1, rate=.5, fade_frames=0),
              Step(0, 0, pan=1, rate=2, fade_frames=0)))
    _, result = render_sequence(source, (SampleSlice(0, 4),), p, gain=1)
    np.testing.assert_allclose(result.audio.samples[0, :8], [.2, .3, .4, .5, .6, .7, .8, .8])
    np.testing.assert_allclose(result.audio.samples[1, :8], [.2, .6, 0, 0, 0, 0, 0, 0], atol=1e-7)
    assert result.report.peak_polyphony == 2


def test_renderer_rejects_missing_slice_and_wrong_topology():
    source = make_buffer(np.ones(4, dtype=np.float32), 8000)
    with pytest.raises(AudioContractError, match="nonexistent slice"):
        render_sequence(source, (SampleSlice(0, 4),), plan((Step(0, 1),)))
    stereo = make_buffer(np.ones((2, 4), dtype=np.float32), 8000)
    with pytest.raises(AudioContractError, match="Stereo source pan"):
        render_sequence(stereo, (SampleSlice(0, 4),), plan((Step(0, 0, pan=.5),)))


def test_explicit_tail_preserves_full_voice():
    source = make_buffer(np.ones(20, dtype=np.float32), 8000)
    slices = (SampleSlice(0, 20),)
    p = plan((Step(479, 0, fade_frames=0),))
    with pytest.raises(AudioContractError, match="extends past"):
        render_sequence(source, slices, p, channels=1)
    compiled, rendered = render_sequence(source, slices, p, channels=1, tail_frames=20)
    event = compiled.events[0]
    assert event.frame == 3992
    np.testing.assert_array_equal(rendered.audio.samples[0, event.frame:event.frame + 20], .5)
    assert rendered.audio.frames == 4020


def test_polyphony_limit_is_inherited():
    source = make_buffer(np.ones(4, dtype=np.float32), 8000)
    p = plan(tuple(Step(0, 0) for _ in range(65)))
    with pytest.raises(AudioLimitError, match="active voice"):
        render_sequence(source, (SampleSlice(0, 4),), p)


def test_no_accepted_events_produce_silence():
    source = make_buffer(np.ones(4, dtype=np.float32), 8000)
    compiled, result = render_sequence(source, (SampleSlice(0, 4),),
                                       plan((Step(0, 0, chance_per_mille=0),)))
    assert compiled.skipped_count == 1
    assert result.report.trigger_count == 0
    assert not np.any(result.audio.samples)
