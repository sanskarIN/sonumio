"""Deterministic pure WAV-alignment correlation and limit regressions."""
from __future__ import annotations

from dataclasses import replace
import math
import numpy as np
import pytest

from sonumio.audio_core.errors import AudioContractError, AudioLimitError
from sonumio.audio_core.release_alignment import (
    AlignmentSettings, correlate_window, frame_windows, evaluate_alignment,
    MAX_LAG_FRAMES, MAX_WORK_PRODUCTS, AlignmentWindow,
)


def make_pair(*, lag=0, gain=1.,noise=.0,polarity=1.,length=4096,max_lag=256,
              channels=1,seed=13):
    rng=np.random.default_rng(seed)
    reference=rng.normal(0,.2,size=(channels,length+4*max_lag+2*abs(lag)+4)).astype(np.float32)
    start=2*max_lag+abs(lag)
    original=reference[:,start:start+length].copy()
    candidate=reference[:,start-max_lag-lag:start+length+max_lag-lag].copy()
    if noise:
        candidate+=rng.normal(0,noise,size=candidate.shape).astype(np.float32)
    candidate*=gain*polarity
    return original,candidate


def test_exact_identical_zero_lag():
    a,b=make_pair()
    result=correlate_window(a,b)
    assert result.usable
    assert result.signed_lag_frames==0
    assert result.signed_correlation==pytest.approx(1.,abs=1e-10)
    assert result.amplitude_ratio==pytest.approx(1.,abs=1e-10)
    assert result.centered_residual_rms<1e-6


@pytest.mark.parametrize('lag',[-250,-129,-1,0,1,19,129,250])
def test_integer_lag_sign_and_exactness(lag):
    a,b=make_pair(lag=lag)
    res=correlate_window(a,b)
    assert res.signed_lag_frames==lag
    assert res.signed_correlation==pytest.approx(1.,abs=1e-10)


@pytest.mark.parametrize('gain', [.1,.4,1.5,2.])
def test_gain_is_signed_centered_least_squares(gain):
    a,b=make_pair(lag=40,gain=gain)
    res=correlate_window(a,b)
    assert res.signed_lag_frames==40
    assert res.amplitude_ratio==pytest.approx(gain,rel=1e-6)


def test_negative_polarity_is_explicit():
    a,b=make_pair(lag=7,polarity=-1.)
    res=correlate_window(a,b)
    assert res.signed_lag_frames==7
    assert res.signed_correlation<-.9999
    assert res.amplitude_ratio==pytest.approx(-1.,abs=1e-9)
    limits=AlignmentSettings(allow_polarity_inversion=False)
    assert [x.code for x in evaluate_alignment(limits,(res,))]==['polarity-inversion']


def test_mild_noise_does_not_destroy_lag():
    a,b=make_pair(lag=-23,noise=.01)
    res=correlate_window(a,b)
    assert res.signed_lag_frames==-23
    assert res.absolute_correlation>.99
    assert res.centered_residual_rms>0


def test_stereo_uses_both_channels():
    a,b=make_pair(lag=8,channels=2,gain=.75)
    res=correlate_window(a,b)
    assert res.signed_lag_frames==8
    assert res.amplitude_ratio==pytest.approx(.75,rel=1e-6)


def test_silence_is_unmeasurable_not_perfect():
    a=np.zeros((2,4096),dtype=np.float32)
    b=np.zeros((2,4096+512),dtype=np.float32)
    report=correlate_window(a,b)
    assert not report.usable
    assert report.signed_correlation is None
    assert report.signed_lag_frames is None
    assert evaluate_alignment(AlignmentSettings(minimum_abs_correlation=.9),(report,))[0].code=='no-usable-reference'


def test_constant_dc_is_not_a_valid_reference():
    a=np.ones((1,4096),dtype=np.float32)
    b=np.ones((1,4608),dtype=np.float32)
    assert not correlate_window(a,b).usable


def test_lag_gate_and_correlation_gate():
    a,b=make_pair(lag=70,noise=.04)
    report=correlate_window(a,b)
    limits=AlignmentSettings(maximum_abs_lag_frames=8,
                             minimum_abs_correlation=.99999)
    findings=evaluate_alignment(limits,(report,))
    assert {f.code for f in findings}=={'lag-exceeds-limit','correlation-below-limit'}


def test_drift_spread_gate():
    base=AlignmentWindow(0,4096,1,.9,.9,1.,.1,.3,True)
    other=replace(base,start_frame=5000,stop_frame=9096,signed_lag_frames=10)
    result=evaluate_alignment(AlignmentSettings(maximum_window_lag_spread=5),(base,other))
    assert [f.code for f in result]==['variable-release-lag']
    assert result[0].measured==9


@pytest.mark.parametrize('name,bad',[
    ('window_frames',0),('window_frames',257),('window_frames',16384),
    ('window_frames',True),('max_lag_frames',-1),('max_lag_frames',1025),
    ('max_lag_frames',True),('packet_frames',0),('packet_frames',65537),
    ('minimum_reference_rms',float('nan')),
    ('minimum_reference_rms',-1),('minimum_reference_rms',True),
    ('maximum_abs_lag_frames',-1),('maximum_abs_lag_frames',1.5),
    ('minimum_abs_correlation',float('inf')),
    ('minimum_abs_correlation',1.1),
    ('maximum_window_lag_spread',-1),
    ('allow_polarity_inversion',0),
])
def test_settings_invalid_inputs(name,bad):
    with pytest.raises(AudioContractError):AlignmentSettings(**{name:bad})


def test_window_origins_cover_three_stable_regions():
    s=AlignmentSettings(window_frames=4096,max_lag_frames=256)
    points=frame_windows(48000,s)
    assert len(points)==3
    assert points[0]==256
    assert points[-1]==48000-4096-256
    assert points[0]<points[1]<points[2]
    assert points==frame_windows(48000,s)


def test_short_stream_rejected_before_decode():
    s=AlignmentSettings()
    with pytest.raises(AudioLimitError):s.preflight(4096,1)
    with pytest.raises(AudioContractError):s.preflight(5000,3)


@pytest.mark.parametrize('mutator',[
    lambda a,b:(a,np.zeros((1,4000),dtype=np.float32)),
    lambda a,b:(np.zeros((3,4096),dtype=np.float32),b),
    lambda a,b:(np.full((1,4096),np.nan,dtype=np.float32),b),
    lambda a,b:(a,np.full_like(b,np.inf)),
    lambda a,b:(a.astype(np.int16),b),
])
def test_invalid_numeric_windows_are_rejected(mutator):
    a,b=make_pair()
    a,b=mutator(a,b)
    with pytest.raises(AudioContractError):correlate_window(a,b)
