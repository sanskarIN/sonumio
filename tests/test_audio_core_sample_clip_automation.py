import numpy as np
import pytest

from sonumio.audio_core.sample_clip_automation import (
    crop_gain_curve,gain_at,gain_statistics,move_gain_point,ramp_gain,
    remove_gain_point,scale_gain_range,set_gain_point,
)
from sonumio.audio_core.sample_clip_model import ClipGainCurve,ClipGainPoint,ClipRegion
from sonumio.audio_core.sample_sequence import SequenceError


def curve():
    return ClipGainCurve(tuple(ClipGainPoint(f,v) for f,v in [(5,.25),(20,2.),(35,.5),(47,1.)]))


def values(c,frames=60):
    return np.array([gain_at(c,i,frames) for i in range(frames)])


def test_point_insert_move_remove():
    c=curve()
    added=set_gain_point(c,12,.8,60)
    moved=move_gain_point(added,12,13,60)
    assert [p.frame for p in moved.points]==[5,13,20,35,47]
    assert remove_gain_point(moved,13,60)==c
    assert remove_gain_point(ClipGainCurve((ClipGainPoint(0,1.),)),0,60) is None


def test_move_collision_guard():
    c=curve()
    with pytest.raises(SequenceError):
        move_gain_point(c,5,20,60)
    assert move_gain_point(c,5,20,60,overwrite=True).points[0]==ClipGainPoint(20,.25)


@pytest.mark.parametrize("start,stop",[(0,60),(0,12),(10,20),(10,11),(30,60),(59,60)])
def test_ramp_isolated(start,stop):
    c=curve()
    a,b=.3,.7 if stop-start>1 else .3
    edited=ramp_gain(c,ClipRegion(start,stop),a,b,60)
    expected=values(c)
    expected[start:stop]=np.linspace(a,b,stop-start)
    np.testing.assert_allclose(values(edited),expected,rtol=0,atol=1e-14)


@pytest.mark.parametrize("start,stop,factor",[(0,60,0),(5,20,.4),(12,43,1.1),(47,60,2),(9,10,.5)])
def test_scale_range_isolated(start,stop,factor):
    c=curve()
    expected=values(c)
    expected[start:stop]*=factor
    np.testing.assert_allclose(values(scale_gain_range(c,ClipRegion(start,stop),factor,60)),
                               expected,rtol=0,atol=1e-14)


@pytest.mark.parametrize("start,stop",[(0,60),(5,35),(8,11),(25,60),(59,60)])
def test_crop_preserves_values(start,stop):
    c=curve()
    cropped=crop_gain_curve(c,ClipRegion(start,stop),60)
    np.testing.assert_allclose(values(cropped,stop-start),values(c)[start:stop],
                               rtol=0,atol=1e-14)


@pytest.mark.parametrize("start,stop",[(0,60),(2,4),(5,21),(17,48),(20,21),(59,60)])
def test_statistics_independent_numpy_oracle(start,stop):
    c=curve()
    report=gain_statistics(c,ClipRegion(start,stop),60)
    expected=values(c)[start:stop]
    assert report["minimum"]==pytest.approx(np.min(expected))
    assert report["maximum"]==pytest.approx(np.max(expected))
    assert report["mean"]==pytest.approx(np.mean(expected))
    assert report["rms"]==pytest.approx(np.sqrt(np.mean(expected**2)))


def test_unity_curve_and_single_frame():
    assert gain_statistics(None,ClipRegion(0,1000),1000)=={
        "frames":1000,"minimum":1.,"maximum":1.,"mean":1.,"rms":1.}
    with pytest.raises(SequenceError):
        ramp_gain(None,ClipRegion(0,1),0,1,60)


def test_reject_out_of_range_points_and_scaling():
    with pytest.raises(SequenceError):
        set_gain_point(None,60,1,60)
    with pytest.raises(SequenceError):
        scale_gain_range(curve(),ClipRegion(0,60),4,60)
