import math

import numpy as np
import pytest

from sonumio.audio_core.bounded_stereo_reverb import (
    MAX_BLOCK_FRAMES, MAX_STATE_BYTES, StereoReverb, StereoReverbConfig,
)


def config(**changes):
    common = dict(
        sample_rate=8000, wet=1, rt60_seconds=.25, damping=0, diffusion=0,
        stereo_spread_seconds=0, comb_delays_seconds=(.001,),
        diffuser_delays_seconds=(),
    )
    return StereoReverbConfig(**(common | changes))


def impulse(length, amplitude=.75):
    signal = np.zeros((2, length))
    signal[0, 0] = amplitude
    return signal


def gain(cfg, length=8):
    return 10.0 ** (-3.0 * length / (cfg.sample_rate * cfg.rt60_seconds))


def test_closed_form_single_comb_impulse():
    cfg = config()
    output = StereoReverb(cfg).process(impulse(41))
    first = output[0, 8]
    expected = .75 * (1.0 - gain(cfg)) * (1.0 - 2.0**-42)
    assert first == pytest.approx(expected, abs=1e-15)
    for order in range(1, 6):
        assert output[0, 8 * order] == pytest.approx(expected * gain(cfg)**(order-1), abs=1e-15)
    assert np.count_nonzero(output[0]) == 5
    assert np.count_nonzero(output[1]) == 0


def test_damping_shapes_first_return_without_moving_the_direct_tap():
    cfg = config(damping=.5)
    output = StereoReverb(cfg).process(impulse(24))
    first = output[0, 8]
    assert first == StereoReverb(config()).process(impulse(24))[0, 8]
    assert output[0, 16] / first == pytest.approx(.5 * gain(cfg))
    assert output[0, 17] / first == pytest.approx(.25 * gain(cfg))
    assert output[0, 18] / first == pytest.approx(.125 * gain(cfg))


def test_diffuser_feedthrough_and_first_lag():
    cfg = config(diffusion=.5, diffuser_delays_seconds=(.0005,))
    dry_comb = StereoReverb(config()).process(impulse(20))[0, 8]
    out = StereoReverb(cfg).process(impulse(15))[0]
    assert not np.any(out[:8])
    assert out[8] == pytest.approx(-.5 * dry_comb / 2, abs=1e-15)
    assert out[12] == pytest.approx(.75 * dry_comb / 2, abs=1e-15)
    assert np.count_nonzero(out) == 2


def test_right_spread_shifts_the_mirrored_impulse_and_does_not_crossfeed():
    cfg = config(stereo_spread_seconds=.0005)
    excitation = np.repeat(impulse(24)[0:1], 2, axis=0)
    output = StereoReverb(cfg).process(excitation)
    assert tuple(np.flatnonzero(output[0])[:2]) == (8, 16)
    assert tuple(np.flatnonzero(output[1])[:2]) == (12,)
    assert not np.any(StereoReverb(cfg).process(impulse(24))[1])
    right_only = StereoReverb(cfg).process(impulse(24)[::-1])
    assert not np.any(right_only[0])


def test_wet_mix_preserves_instant_dry_and_matches_wet_scaling():
    x = impulse(56)
    mixed = StereoReverb(config(wet=.25)).process(x)
    expected = .75 * x + .25 * StereoReverb(config()).process(x)
    assert np.array_equal(mixed, expected)
    assert mixed[0, 0] == .5625


def test_wet_zero_is_owned_exact_bypass_and_has_no_tail_or_history():
    fx = StereoReverb(config(wet=0))
    original = np.array([[.5, -.8], [-0.0, 1.0]], dtype=np.float32)
    out = fx.process(original)
    assert out.dtype == np.float64
    assert np.array_equal(out, original)
    assert np.signbit(out[1, 0])
    assert not np.shares_memory(out, original)
    assert fx.state_bytes == 0
    assert fx.remaining_tail_peak_bound() == 0
    assert list(fx.drain(100)) == []


def split_process(fx, source, steps):
    rendered = []
    cursor = 0
    for step in steps:
        part = source[:, cursor:cursor+step]
        rendered.append(fx.process(part))
        cursor += part.shape[1]
    assert cursor == source.shape[1]
    return np.concatenate(rendered, axis=1)


def test_partition_independent_state_and_signal():
    cfg = config(
        damping=.77, diffusion=.64, wet=.71, stereo_spread_seconds=.0008,
        comb_delays_seconds=(.001, .003, .0044), diffuser_delays_seconds=(.0007, .0011),
    )
    x = np.random.default_rng(796).uniform(-1, 1, size=(2, 407))
    original = x.copy()
    a, b = StereoReverb(cfg), StereoReverb(cfg)
    full = a.process(x)
    split = split_process(b, x, [1, 0, 13, 61, 9, 320, 200])
    assert np.array_equal(x, original)
    assert np.array_equal(split, full)
    assert a.remaining_tail_peak_bound() == b.remaining_tail_peak_bound()
    assert np.array_equal(a.process(np.zeros((2, 77))), b.process(np.zeros((2, 77))))


def test_tail_bound_dominates_actual_silence_and_drain_can_resume():
    cfg = config(
        damping=.64, diffusion=.5, wet=.82, rt60_seconds=.06,
        comb_delays_seconds=(.001, .003), diffuser_delays_seconds=(.0005,),
    )
    a, b = StereoReverb(cfg), StereoReverb(cfg)
    a.process(impulse(17))
    b.process(impulse(17))
    bound = a.remaining_tail_peak_bound()
    direct = b.process(np.zeros((2, 137)))
    assert bound > 0
    assert np.max(np.abs(direct)) <= bound
    first = list(a.drain(137, block_frames=23, threshold=1e-7))
    assert sum(block.shape[1] for block in first) == 137
    assert np.array_equal(np.concatenate(first, axis=1), direct)
    list(a.drain(1200, block_frames=16, threshold=1e-6))
    assert a.remaining_tail_peak_bound() <= 1e-6
    assert np.max(np.abs(a.process(np.zeros((2, 200))))) <= 1e-6


def test_reset_discards_both_feedback_and_damping_state():
    cfg = config(damping=.55, diffusion=.6, diffuser_delays_seconds=(.001,))
    active = StereoReverb(cfg)
    active.process(impulse(31))
    assert active.remaining_tail_peak_bound() > 0
    allocated = active.state_bytes
    active.reset()
    assert active.remaining_tail_peak_bound() == 0
    assert active.state_bytes == allocated
    audible = impulse(68)
    assert np.array_equal(active.process(audible), StereoReverb(cfg).process(audible))


def test_invalid_input_does_not_advance_state():
    cfg = config(damping=.6)
    actual, expected = StereoReverb(cfg), StereoReverb(cfg)
    actual.process(impulse(10))
    expected.process(impulse(10))
    for x in (
        np.zeros((1, 10)), np.zeros((2, 10), dtype=np.int16),
        np.array([[np.nan], [0.0]]), np.array([[np.inf], [0.0]]),
        np.array([[1.00001], [0.0]]), np.zeros((2, MAX_BLOCK_FRAMES + 1)),
    ):
        with pytest.raises(ValueError):
            actual.process(x)
    onward = np.zeros((2, 38))
    assert np.array_equal(actual.process(onward), expected.process(onward))


@pytest.mark.parametrize("bad", [
    {"wet": float("nan")}, {"sample_rate": True}, {"damping": 1},
    {"diffusion": .8}, {"rt60_seconds": float("inf")},
    {"comb_delays_seconds": ()}, {"comb_delays_seconds": [.02]},
    {"diffuser_delays_seconds": (.00001,)}, {"stereo_spread_seconds": -.001},
])
def test_config_rejects_out_of_domain_parameters(bad):
    with pytest.raises(ValueError):
        config(**bad)


def test_full_scale_input_remains_bounded_with_max_feedback_parameters():
    cfg = config(
        rt60_seconds=10, damping=.95, diffusion=.75, wet=.95,
        comb_delays_seconds=(.001, .002, .008), diffuser_delays_seconds=(.0005, .001),
    )
    a = StereoReverb(cfg)
    full = np.ones((2, 760))
    full[1, ::2] = -1
    result = a.process(full)
    assert np.isfinite(result).all()
    assert np.max(np.abs(result)) <= 1
    assert 0 < a.state_bytes <= MAX_STATE_BYTES
    assert math.isfinite(a.remaining_tail_peak_bound())


def test_tail_buffers_and_limits_are_explicit():
    fx = StereoReverb(config())
    with pytest.raises(ValueError, match="max_frames"):
        list(fx.drain(30 * 8000 + 1))
    with pytest.raises(ValueError, match="block_frames"):
        list(fx.drain(8, block_frames=0))
    with pytest.raises(ValueError, match="threshold"):
        list(fx.drain(8, threshold=0))
    fx.process(impulse(1))
    chunks = list(fx.drain(3, block_frames=2))
    assert [chunk.shape[1] for chunk in chunks] == [2, 1]
    assert fx.remaining_tail_peak_bound() > 0
