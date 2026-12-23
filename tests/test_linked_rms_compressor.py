"""Numerical behavior, clocks and invariants for normalized RMS compression."""
from math import exp, sqrt
from struct import pack

import pytest

from sonumio.audio_core.linked_rms_compressor import (
    DynamicsError, LinkedRmsCompressor, LinkedRmsSettings, MAX_BLOCK, MAX_SECONDS,
)


def bits(values):
    return pack(">"+"d"*len(values),*values)


def test_hard_knee_threshold_and_independent_ratio():
    c = LinkedRmsCompressor(24000,1,LinkedRmsSettings(-20.,4.,0.,0.,0.))
    blocks = ((0.,),(.1,),(.2,),(1.,))
    out = c.process(blocks,start_frame=0)
    assert out.gains[:2] == (1.,1.)
    assert out.gains[2] == pytest.approx(2**(-.75),abs=2e-15)
    assert out.samples[3][0] == pytest.approx(10**(-.75),abs=2e-15)
    assert out.peak_gain_reduction_db == pytest.approx(15.)
    assert out.start_frame==0 and out.end_frame==4 and out.detector_rms==1.


def test_soft_knee_is_continuous_at_both_edges_and_reduces_gradually():
    config = LinkedRmsSettings(-18.,3.,0.,0.,8.)
    compressor = LinkedRmsCompressor(24000,1,config)
    levels = (-22.000001,-22.,-21.999999,-18.,-14.000001,-14.,-13.999999)
    result = compressor.process(tuple((10**(level/20.),) for level in levels))
    assert 0. < result.gains[-1] <= result.gains[-2] <= result.gains[3] < 1.
    assert result.gains[:2] == pytest.approx((1.,1.))
    for a,b in ((0,2),(4,6)):
        assert abs(result.gains[a]-result.gains[b])<2e-7
    midpoint_reduction = (1./3.-1.)*4.**2/16.
    assert result.gains[3] == pytest.approx(10**(midpoint_reduction/20.))


def test_linked_detector_uses_power_average_and_shared_gain():
    settings = LinkedRmsSettings(-24.,4.,0.,0.,0.)
    stereo = LinkedRmsCompressor(48000,2,settings)
    mono = LinkedRmsCompressor(48000,1,settings)
    mono_out = mono.process(((.75,),))
    a = stereo.process(((.75,.75),))
    assert a.detector_rms == mono_out.detector_rms == .75
    assert a.gains == mono_out.gains
    b = stereo.process(((.8,-.4),))
    assert b.detector_rms == pytest.approx(sqrt((.8**2+.4**2)/2))
    assert b.samples[0] == pytest.approx((.8*b.gains[0],-.4*b.gains[0]))
    assert b.samples[0][0]/b.samples[0][1] == pytest.approx(-2.)


def test_impulse_attack_and_release_follow_closed_form_power_decay():
    settings = LinkedRmsSettings(-36.,5.,.002,.015,2.)
    c = LinkedRmsCompressor(24000,2,settings)
    attack = exp(-1./(.002*24000))
    release = exp(-1./(.015*24000))
    impulse = c.process(((1.,-1.),))
    assert impulse.detector_rms == pytest.approx(sqrt(1.-attack))
    assert impulse.gains[0] < 1.
    decay = c.process(((0.,0.),)*60,start_frame=1)
    assert decay.detector_rms == pytest.approx(sqrt((1.-attack)*release**60),rel=1e-13)
    assert decay.gains == tuple(sorted(decay.gains))
    assert decay.samples == ((0.,0.),)*60


def test_explicit_bypass_preserves_signed_samples_and_tracks_power():
    config = LinkedRmsSettings(-32.,3.,.001,.03,4.)
    bypassed = LinkedRmsCompressor(24000,2,config)
    active = LinkedRmsCompressor(24000,2,config)
    frames = ((1.,-0.),(-.3,.7),(-0.,0.))*37
    noop = bypassed.process(frames,bypass=True)
    compressed = active.process(frames)
    assert noop.bypassed and noop.peak_gain_reduction_db==0.
    assert bits(sum(noop.samples,())) == bits(sum(frames,()))
    assert noop.detector_rms == compressed.detector_rms
    assert noop.end_frame==len(frames)
    assert bypassed.process(((.31,-.2),)) == active.process(((.31,-.2),))


@pytest.mark.parametrize("block_size",(1,17,139,511))
def test_agreement_across_fixed_block_layouts(block_size):
    source = tuple(((((n*11)%33)-16)/16.,-(((n*3)%17)-8)/8.) for n in range(721))
    settings = LinkedRmsSettings(-16.,7.,.001,.013,9.)
    pick = LinkedRmsCompressor(24000,2,settings)
    expect = pick.process(source)
    c = LinkedRmsCompressor(24000,2,settings)
    samples, gains = [], []
    for age in range(0,len(source),block_size):
        out = c.process(source[age:age+block_size],start_frame=age)
        samples.extend(out.samples)
        gains.extend(out.gains)
    assert bits(tuple(s for row in samples for s in row)) == bits(sum(expect.samples,()))
    assert bits(gains) == bits(expect.gains)
    assert c.detector_rms == expect.detector_rms
    assert all(-1. <= s <= 1. for row in samples for s in row)


@pytest.mark.parametrize("kwargs", [
    {"ratio":.99}, {"ratio":41}, {"threshold_dbfs":1.},
    {"attack_seconds":True}, {"attack_seconds":-1.},
    {"release_seconds":float("nan")}, {"knee_db":float("inf")},
])
def test_fail_closed_settings(kwargs):
    with pytest.raises(DynamicsError):
        LinkedRmsSettings(**kwargs)


@pytest.mark.parametrize("block,kwargs",[
    ([(0.,0.)],{}), (((0.,),),{}), (((0.,0.),(.5,float("nan"))),{}),
    (((0.,0.),(.5,float("inf"))),{}), (((0.,0.),(.5,1.01)),{}),
    (((0.,0.),(.5,False)),{}), (((0.,0.),),{"bypass":1}),
    (((0.,0.),),{"start_frame":0}), (((0.,0.),)*(MAX_BLOCK+1),{}),
])
def test_invalid_block_does_not_advance_detector_or_cursor(block,kwargs):
    c=LinkedRmsCompressor(24000,2)
    c.process(((.92,.1),)*10)
    state=c.position,c.detector_rms
    with pytest.raises(DynamicsError):
        c.process(block,**kwargs)
    assert state==(c.position,c.detector_rms)


def test_ratio_one_and_clock_boundary():
    c=LinkedRmsCompressor(24000,2,LinkedRmsSettings(ratio=1.))
    c.reset(start_frame=MAX_SECONDS*24000-1)
    out=c.process(((.8,-0.),))
    assert out.samples==((.8,-0.),) and bits(out.samples[0])==bits((.8,-0.))
    assert out.gains==(1.,) and c.detector_rms>.0 and not out.bypassed
    with pytest.raises(DynamicsError,match="duration"):
        c.process(((0.,0.),))
    c.reset()
    assert c.position==0 and c.detector_rms==0.


def test_legacy_vector_hard_and_soft_curve_operation_order():
    import numpy as np
    from sonumio.audio_core.dynamics import CompressorConfig, _compression_db
    for knee in (0.,6.,17.):
        settings=CompressorConfig(threshold_dbfs=-21.3,ratio=4.7,knee_db=knee)
        levels=np.linspace(-96.,0.,129,dtype=np.float64)
        delta=levels-settings.threshold_dbfs
        slope=1/settings.ratio-1
        if knee:
            expected=np.where(delta<=-knee/2,0,np.where(delta>=knee/2,
                slope*delta,slope*((delta+knee/2)**2)/(2*knee)))
        else:
            expected=np.maximum(delta,0)*slope
        np.testing.assert_array_equal(_compression_db(levels,settings).view(np.uint64),
                                      expected.view(np.uint64))
