import math

import numpy as np
import pytest

from sonumio.audio_core.sample_mix_biquad import BiquadInsert, BiquadCoefficients, BiquadState, design_biquad, MODES, GAIN_MODES
from sonumio.audio_core.sample_mix_dynamics import NoiseGate, SoftSaturation, StereoWidth
from sonumio.audio_core.sample_mix_effects import InsertProcessor, insert_cost
from sonumio.audio_core.sample_mix_io import insert_object, parse_insert
from sonumio.audio_core.sample_sequence import SequenceError


@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('rate',[8000,48000,192000])
def test_biquad_stable_and_impulse_agrees_with_transfer(mode,rate):
    config=BiquadInsert(mode,1000,gain_db=6 if mode in GAIN_MODES else 0)
    coef=design_biquad(config,rate)
    assert coef.pole_radius<1
    impulse=np.zeros((1,8192)); impulse[0,0]=1
    actual=BiquadState(coef,1).process(impulse)[0]
    freq=np.fft.rfftfreq(len(actual),1/rate)
    expected=coef.response(freq,rate)
    np.testing.assert_allclose(np.fft.rfft(actual),expected,atol=2e-9,rtol=2e-9)


def test_filter_reference_frequency_values():
    rate=8000
    points=np.array([0.,1000.,4000.])
    lp=abs(design_biquad(BiquadInsert('lowpass',1000),rate).response(points,rate))
    hp=abs(design_biquad(BiquadInsert('highpass',1000),rate).response(points,rate))
    np.testing.assert_allclose(lp,[1,math.sqrt(.5),0],atol=1e-12)
    np.testing.assert_allclose(hp,[0,math.sqrt(.5),1],atol=1e-12)
    bp=abs(design_biquad(BiquadInsert('bandpass',1000),rate).response(points,rate))
    np.testing.assert_allclose(bp,[0,1,0],atol=1e-12)
    notch=abs(design_biquad(BiquadInsert('notch',1000),rate).response(points,rate))
    np.testing.assert_allclose(notch,[1,0,1],atol=1e-12)
    ap=abs(design_biquad(BiquadInsert('allpass',1000),rate).response(np.linspace(0,4000,200),rate))
    np.testing.assert_allclose(ap,1,atol=1e-12)
    for gain in (-12,6,24):
        linear=10**(gain/20)
        for mode,expected in [('peaking',[1,linear,1]),('lowshelf',[linear,math.sqrt(linear),1]),('highshelf',[1,math.sqrt(linear),linear])]:
            value=abs(design_biquad(BiquadInsert(mode,1000,gain_db=gain),rate).response(points,rate))
            np.testing.assert_allclose(value,expected,atol=1e-12)


@pytest.mark.parametrize('mode',GAIN_MODES)
def test_zero_db_is_exactly_transparent(mode):
    source=np.random.default_rng(9).normal(size=(2,201))
    out=InsertProcessor(BiquadInsert(mode,1000),2,8000).process(source,0)
    np.testing.assert_array_equal(out,source)


@pytest.mark.parametrize('config', [BiquadInsert('peaking',500,q=4,gain_db=12),
    BiquadInsert('highshelf',1500,gain_db=-12,shelf_slope=.5), NoiseGate(.4,.2,1,3,5,.1),
    SoftSaturation(4,.65),StereoWidth(.5),StereoWidth(2)])
def test_partition_and_json(config):
    samples=np.random.default_rng(42).normal(0,.4,(2,417))
    first=InsertProcessor(config,2,8000).process(samples,0)
    p=InsertProcessor(config,2,8000)
    edges=[0,1,2,30,37,100,169,416,417]
    parts=np.concatenate([p.process(samples[:,a:b],a) for a,b in zip(edges,edges[1:])],axis=1)
    np.testing.assert_array_equal(parts,first)
    import json
    assert parse_insert(json.loads(json.dumps(insert_object(config))))==config
    assert insert_cost(config,2)[1]>0


def test_gate_hold_hysteresis_and_linked_floor():
    config=NoiseGate(open_threshold=.5,close_threshold=.2,attack_ms=0,release_ms=0,hold_ms=.25,floor=.1)
    source=np.array([[.3,.6,.3,.1,.1,.1,.3,.6],[.1,.1,.1,.1,.1,.1,.1,.1]])
    out=InsertProcessor(config,2,8000).process(source,0)
    np.testing.assert_allclose(out,source*np.array([.1,1,1,1,1,.1,.1,1])[None,:],atol=1e-16)


def test_gate_smoothing_and_saturation_behavior():
    source=np.ones((1,100))
    gate=InsertProcessor(NoiseGate(attack_ms=2,release_ms=2,hold_ms=0),1,8000)
    out=gate.process(source,0)
    assert 0<out[0,0]<out[0,-1]<1
    after=gate.process(np.full((1,100),.01),100)
    assert 0<after[0,-1]<after[0,0]<.01
    source=np.array([[-2.,-1.,-.5,0,.5,1.,2.]])
    wet=InsertProcessor(SoftSaturation(3),1,8000).process(source,0)
    np.testing.assert_allclose(wet,-wet[:,::-1],atol=1e-16)
    np.testing.assert_allclose(wet[0,[1,3,5]],[-1,0,1],atol=1e-16)
    assert wet[0,-1]<2 and wet[0,4]>.5
    np.testing.assert_array_equal(InsertProcessor(SoftSaturation(3,0),1,8000).process(source,0),source)


def test_width_exact_identity_dual_mono_and_side_gain():
    source=np.array([[.5,-.5,1],[0,.5,-1.]])
    for width in (0,1,2):
        out=InsertProcessor(StereoWidth(width),2,8000).process(source,0)
        np.testing.assert_allclose(out[0]+out[1],source[0]+source[1])
        np.testing.assert_allclose(out[0]-out[1],width*(source[0]-source[1]))


@pytest.mark.parametrize('make',[lambda: BiquadInsert('bad',1000),lambda: BiquadInsert('lowpass',0),
    lambda: BiquadInsert('lowpass',1000,q=0),lambda: BiquadInsert('highpass',1000,gain_db=3),
    lambda: BiquadInsert('lowshelf',1000,q=1),lambda: BiquadInsert('notch',1000,shelf_slope=.5),
    lambda: BiquadCoefficients(1,0,0,-2,1),lambda: NoiseGate(.2,.3),lambda: NoiseGate(hold_ms=-1),
    lambda: SoftSaturation(0),lambda: StereoWidth(3)])
def test_reject_invalid_filter_or_dynamics(make):
    with pytest.raises(SequenceError):
        make()


def test_nyquist_and_channel_validation():
    with pytest.raises(SequenceError):
        design_biquad(BiquadInsert('lowpass',4000),8000)
    with pytest.raises(SequenceError):
        InsertProcessor(StereoWidth(),1,8000)
    coef=design_biquad(BiquadInsert('lowpass',1000),8000)
    with pytest.raises(SequenceError):
        coef.response(np.array([4001.]),8000)
