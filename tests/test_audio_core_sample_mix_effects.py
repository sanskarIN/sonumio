from dataclasses import replace

import numpy as np
import pytest

from sonumio.audio_core.errors import AudioLimitError
from sonumio.audio_core.sample_mix_effects import (
    ChannelMatrix, DelayInsert, FIRInsert, GainInsert, InsertProcessor,
    OnePoleFilter, PeakCompressor, StereoBalance, insert_cost,
)
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_preview import GainCurve, GainPoint


@pytest.mark.parametrize("insert", [
    GainInsert(.8, GainCurve((GainPoint(0, .5), GainPoint(51, 1.5)))),
    StereoBalance(-.25), ChannelMatrix(((.75, .25), (-.5, 1.))),
    FIRInsert((.5, -.25, .125)), DelayInsert(13, .4, .7, -.6),
    DelayInsert(1, .8, .1, .4), PeakCompressor(.15, 3, 1, 4, .8),
    OnePoleFilter(900), OnePoleFilter(700, "highpass"),
])
def test_exact_partition_invariance(insert):
    source = np.random.default_rng(444).normal(0, .4, (2, 263))
    original = source.copy()
    whole = InsertProcessor(insert, 2, 8000).process(source, 0)
    processor = InsertProcessor(insert, 2, 8000)
    bounds = [0, 1, 2, 15, 59, 60, 128, 263]
    actual = np.concatenate([processor.process(source[:, a:b], a) for a, b in zip(bounds, bounds[1:])], axis=1)
    np.testing.assert_array_equal(actual, whole)
    np.testing.assert_array_equal(source, original)
    assert processor.position == 263


def test_fir_against_convolution_and_impulse():
    source = np.array([[1., -.5, .1, 0, 0, 0], [.2, -.3, 0, .7, 0, 0]])
    taps = (.5, .25, -.125, .0625)
    result = InsertProcessor(FIRInsert(taps), 2, 8000).process(source, 0)
    for ch in range(2):
        np.testing.assert_allclose(result[ch], np.convolve(source[ch], taps)[:6], atol=1e-16)
    impulse = np.zeros((1, 8)); impulse[0, 0] = 1
    np.testing.assert_array_equal(InsertProcessor(FIRInsert(taps), 1, 8000).process(impulse, 0),
                                  [[*taps, 0, 0, 0, 0]])


@pytest.mark.parametrize("delay", [1, 2, 5, 20])
@pytest.mark.parametrize("feedback", [-.5, 0., .5])
def test_delay_against_scalar_reference(delay, feedback):
    source = np.random.default_rng(1).normal(0, .2, (2, 49))
    expected = np.empty_like(source)
    state = np.zeros((2, 49))
    for n in range(49):
        old = state[:, n-delay] if n >= delay else np.zeros(2)
        expected[:, n] = source[:, n] * .5 + old * .75
        state[:, n] = source[:, n] + feedback * old
    actual = InsertProcessor(DelayInsert(delay, .5, .75, feedback), 2, 8000).process(source, 0)
    np.testing.assert_array_equal(actual, expected)


def test_linked_compressor_zero_attack_static_curve():
    source = np.array([[1., .25, .125], [.125, -.25, 0]])
    actual = InsertProcessor(PeakCompressor(.25, 2., 0, 0), 2, 8000).process(source, 0)
    np.testing.assert_array_equal(actual, [[.5, .25, .125], [.0625, -.25, 0]])
    unity = InsertProcessor(PeakCompressor(ratio=1), 2, 8000).process(source, 0)
    np.testing.assert_array_equal(unity, source)


def test_low_high_complement_and_dc():
    source = np.ones((1, 300))
    low = InsertProcessor(OnePoleFilter(1000), 1, 8000).process(source, 0)
    high = InsertProcessor(OnePoleFilter(1000, "highpass"), 1, 8000).process(source, 0)
    np.testing.assert_allclose(low + high, source, atol=1e-16)
    assert low[0, -1] > .999999
    assert high[0, -1] < 1e-9


def test_matrix_and_balance():
    samples = np.array([[.5, -.2], [-.4, .7]])
    np.testing.assert_array_equal(InsertProcessor(ChannelMatrix(((0, 1), (1, 0))), 2, 8000).process(samples, 0), samples[::-1])
    np.testing.assert_array_equal(InsertProcessor(StereoBalance(1), 2, 8000).process(samples, 0), samples * [[0], [1]])
    np.testing.assert_array_equal(InsertProcessor(StereoBalance(0), 2, 8000).process(samples, 0), samples)


@pytest.mark.parametrize("make", [lambda: GainInsert(True), lambda: GainInsert(float('nan')),
    lambda: GainInsert(curve={}), lambda: StereoBalance(2), lambda: ChannelMatrix(((1, 2),)),
    lambda: ChannelMatrix(((1, float('inf')), (0, 1))), lambda: FIRInsert(()),
    lambda: FIRInsert((4, 4, 4)), lambda: FIRInsert([1]), lambda: DelayInsert(0),
    lambda: DelayInsert(2, feedback=1), lambda: PeakCompressor(ratio=.5),
    lambda: PeakCompressor(threshold=0), lambda: OnePoleFilter(0), lambda: OnePoleFilter(100, 'bandpass')])
def test_invalid_insert(make):
    with pytest.raises(SequenceError):
        make()


@pytest.mark.parametrize("insert,channels", [(StereoBalance(), 1), (ChannelMatrix(((1.,),)), 2), (OnePoleFilter(4000), 1)])
def test_invalid_geometry(insert, channels):
    with pytest.raises(SequenceError):
        InsertProcessor(insert, channels, 8000)


def test_clock_and_failure_state():
    processor = InsertProcessor(GainInsert(4), 1, 8000)
    source = np.ones((1, 3))
    with pytest.raises(SequenceError):
        processor.process(source, 1)
    processor.process(source, 0)
    with pytest.raises(SequenceError):
        processor.process(source, 0)
    with pytest.raises(AudioLimitError):
        processor.process(source * 1e12, 3)
    with pytest.raises(SequenceError, match="failed"):
        processor.process(source, 3)


@pytest.mark.parametrize("source", [np.zeros((1, 0)), np.ones((1, 2), dtype=np.float32),
    np.ones((2, 2)), np.array([[float('nan')]]), np.ones((1, 65537))])
def test_invalid_block(source):
    with pytest.raises((SequenceError, AudioLimitError)):
        InsertProcessor(GainInsert(), 1, 8000).process(source, 0)


def test_state_estimates():
    assert insert_cost(DelayInsert(20), 2)[0] == 320
    assert insert_cost(FIRInsert((1, .5, .25)), 1)[0] == 16
    assert insert_cost(PeakCompressor(), 2)[0] == 8
