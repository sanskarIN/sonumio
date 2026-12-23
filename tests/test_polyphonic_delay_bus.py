"""Source integration of the existing causal stereo feedback delay."""
import json

import numpy as np
import pytest

import sonumio.audio_core.polyphonic_synthesis as synth
from sonumio.audio_core.polyphonic_synthesis_io import parse_plan, render_wav


@pytest.mark.parametrize("feedback", [-.55, 0., .55])
def test_shared_bus_echo_sign_channel_isolation_and_shutdown(feedback):
    rate = 24000
    settings = synth.Settings(rate, 2, 1, master_gain=1.)
    model = synth.SpectrumTimbre((synth.SpectralPartial(1., 1., .25),), synth.Envelope(0.,0.,1.,0.))
    note = synth.Note("one frame", 0, 1, 69, 127, "sine", -1.)
    delay = synth.DelayBus(19, .45, feedback)
    def render(bus, split):
        r = synth.PolyphonicRenderer([note], settings, timbres={"sine":model}, delay_bus=bus)
        return r, np.concatenate(tuple(r.blocks(split)))
    dry, signal = render(None, 1)
    delayed, result = render(delay, 7)
    _, long = render(delay, 733)
    np.testing.assert_array_equal(result.view(np.uint64), long.view(np.uint64))
    assert signal[0,0] != 0. and np.count_nonzero(result[:,1]) == 0
    dry_gain, wet_gain, tail = delay._parameters(rate)
    # Independent impulse oracle. Between echoes the renderer must emit zeros.
    expected = np.zeros_like(result)
    expected[0,0] = dry_gain*signal[0,0]
    for index in range(1, 1+tail//delay.frames):
        expected[index*delay.frames,0] = wet_gain*signal[0,0]*feedback**(index-1)
    np.testing.assert_allclose(result, expected, rtol=2e-15, atol=1e-18)
    assert delayed.frames == dry.frames + tail
    assert delayed.stats.clipping == 0 and np.isfinite(result).all()
    first_omitted_bound = wet_gain*abs(feedback)**(tail//delay.frames)/(1.-abs(feedback))
    assert first_omitted_bound <= 1e-4
    assert delayed.render_block(13).shape == (0,2)


def _mixed_scores():
    notes = [
        synth.Note("low", 0, 800, 38, 116, "sub_bass", -.4),
        synth.Note("electric", 35, 1000, 62, 107, "fm_keys", .3),
        synth.Note("string", 98, 1020, 48, 120, "string", -.8),
        synth.Note("bell", 160, 600, 81, 110, "bell", .4),
        synth.Note("late", 401, 1100, 54, 120, "keys"),
    ]
    return notes, synth.Settings(24000, 2, 4, master_gain=1., gain_mode="score")


def test_mixed_all_models_delay_and_zero_wet_legacy_pcm():
    notes, settings = _mixed_scores()
    def fresh(delay=None):
        return synth.PolyphonicRenderer(notes, settings, delay_bus=delay)
    dry, baseline = render_wav(fresh(), 187)
    bypass = fresh(synth.DelayBus(903, 0., .95))
    assert bypass._delay is None
    zero, no_op = render_wav(bypass, 807)
    assert dry == zero and baseline["sha256"] == no_op["sha256"]
    config = synth.DelayBus(317, .34, -.7)
    first, wet = render_wav(fresh(config), 187)
    second, _ = render_wav(fresh(config), 807)
    assert first == second and first != dry
    assert wet["frames"] > baseline["frames"] and wet["clipping"] == 0
    assert wet["peak"] <= 1.


@pytest.mark.parametrize("params", [
    {"frames": True}, {"frames": 1, "wet": -.1}, {"frames": 1, "wet": "0.3"},
    {"frames": 1, "feedback": .951}, {"frames": 1, "feedback": float("inf")},
    {"frames": 1, "wet": float("nan")}, {"frames": 1, "extra": 0}, {},
])
def test_malformed_delay_schema(params):
    document = {"format":"sonumio-polyphonic-score-v1","notes": [],"delay_bus":params}
    with pytest.raises(synth.SynthesisError):
        parse_plan(json.dumps(document).encode())


def test_delay_work_duration_tails_and_ring_bounded(monkeypatch):
    settings = synth.Settings(24000, 2)
    notes = [synth.Note("one",0,3,69,instrument="sine")]
    with pytest.raises(synth.SynthesisError, match="one second"):
        synth.PolyphonicRenderer(notes, settings, delay_bus=synth.DelayBus(24001))
    with pytest.raises(synth.SynthesisError, match="eight seconds"):
        synth.PolyphonicRenderer(notes, settings, delay_bus=synth.DelayBus(24000,.5,.95))
    with pytest.raises(synth.SynthesisError, match="duration budget"):
        synth.PolyphonicRenderer(notes, settings, duration_frames=120*24000,
                                delay_bus=synth.DelayBus(1,.5,0.))
    direct = synth.PolyphonicRenderer(notes, synth.Settings(96000),
                                     delay_bus=synth.DelayBus(96000,.5,0.))
    assert direct._delay._history.shape == (2,96000)
    assert direct._delay._history.nbytes == 1536000
    monkeypatch.setattr(synth, "MAX_WORK", 5000)
    synth.PolyphonicRenderer(notes, settings)
    with pytest.raises(synth.SynthesisError, match="work exceeds"):
        synth.PolyphonicRenderer(notes, settings, delay_bus=synth.DelayBus(100,.5,0.))
