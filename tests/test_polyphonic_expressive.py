"""Independent acceptance tests for expressive control and adaptive band limiting."""
from __future__ import annotations

from dataclasses import asdict
import json
import math

import numpy as np
import pytest

from sonumio.audio_core.polyphonic_synthesis import (
    Envelope, Note, Settings, SynthesisError, Timbre, PolyphonicRenderer,
    _compile,
)
from sonumio.audio_core.polyphonic_pitch import PitchPoint
from sonumio.audio_core.polyphonic_expression import ExpressionPoint, ExpressionTrajectory
from sonumio.audio_core.polyphonic_synthesis_io import FORMAT, parse_plan, render_wav


def note_bank(amps=(1.,), attack=0., release=0.):
    return {'sine': Timbre(tuple(amps), 0., 0., 0., Envelope(attack, 0., 1., release))}


def render(notes, settings, bank, block=512):
    r=PolyphonicRenderer(notes,settings,timbres=bank)
    return np.concatenate(list(r.blocks(block))),r


@pytest.mark.parametrize('rate', [24000, 44100, 48000, 96000])
def test_expression_endpoints_c1_bounds_immutable(rate):
    step=rate//4
    traj=ExpressionTrajectory.compile((ExpressionPoint(0,0.),ExpressionPoint(step,.85),
                                        ExpressionPoint(step*2,.15),ExpressionPoint(step*3,1.)),rate,rate)
    x=np.arange(rate+100,dtype=np.float64)
    y=traj.evaluate(x)
    assert y.min()>=0 and y.max()<=1
    assert np.array_equal(y[[0,step,step*2,step*3,rate]], [0.,.85,.15,1.,1.])
    for point in (step,step*2,step*3):
        assert abs((y[point]-y[point-1])-(y[point+1]-y[point])) < 1e-6
    with pytest.raises(ValueError): traj.frames.setflags(write=True)
    with pytest.raises(ValueError): traj.levels.setflags(write=True)


@pytest.mark.parametrize('block', [1,7,64,257,4096])
def test_expression_and_pitch_block_partition_independence(block):
    rate=24000
    notes=[Note('one',0,1600,60,127,'sine',pitch_curve=(PitchPoint(0,-100),PitchPoint(480,400)),
                expression_curve=(ExpressionPoint(0,0.),ExpressionPoint(300,.85),ExpressionPoint(1200,.2))),
           Note('two',200,1300,60,105,'sine',pan=.2,
                expression_curve=(ExpressionPoint(0,.4),ExpressionPoint(600,1.)))]
    settings=Settings(rate,2,2,gain_mode='score',bandlimit_mode='adaptive',seed=221)
    bank=note_bank((1.,.5,.1),release=.02)
    y,r=render(notes,settings,bank,block); ref,q=render(notes,settings,bank,4096)
    assert np.max(np.abs(y-ref))<1e-12
    assert np.isfinite(y).all() and not r.stats.clipping
    assert r.stats.summary()['peak']==q.stats.summary()['peak']


def test_expression_matches_independent_formula():
    rate=24000; a=240; b=720
    n=Note('n',0,2400,69,127,'sine',expression_curve=(
        ExpressionPoint(0,.25),ExpressionPoint(a,1.),ExpressionPoint(b,.1)))
    settings=Settings(rate,1,1,seed=7)
    bank=note_bank()
    actual,r=render([n],settings,bank)
    v=_compile(n,0,settings,bank['sine'])
    age=np.arange(r.frames)
    x=np.clip(age/a,0,1); u=np.clip((age-a)/(b-a),0,1)
    gain=np.where(age<a,.25+.75*(3*x*x-2*x*x*x),
                  np.where(age<b,1-.9*(3*u*u-2*u*u*u),.1))
    expected=.45*np.sin(2*np.pi*v.frequency*age/rate)*gain
    assert np.max(np.abs(actual[:,0]-expected))<1e-12


def test_expression_per_note_mutes_and_releases():
    rate=24000
    muted=Note('mute',0,1200,65,127,'sine',expression_curve=(ExpressionPoint(0,0.),))
    active=Note('audible',0,1200,69,127,'sine')
    settings=Settings(rate,1,2,gain_mode='score')
    bank=note_bank(release=.1)
    both,_=render([muted,active],settings,bank)
    only,_=render([active],settings,bank)
    # Both scores have different static gains, but amplitude shape is unchanged.
    reference=np.divide(both[:,0],only[:,0],out=np.full(len(both),np.nan),where=only[:,0]!=0)
    finite=np.isfinite(reference)
    assert np.allclose(reference[finite], .5, atol=1e-12)
    assert np.all(both[-5:,0]!=0) or np.linalg.norm(both[1201:,0])>0


@pytest.mark.parametrize('mode', ['conservative','adaptive'])
def test_modes_constant_pitch_reference_identical(mode):
    rate=48000
    n=Note('tone',0,2000,72,127,'sine')
    s=Settings(rate,1,1,bandlimit_mode=mode)
    bank=note_bank(tuple(1/k for k in range(1,20)))
    x,r=render([n],s,bank)
    other,_=render([n],Settings(rate,1,1),bank)
    assert np.max(np.abs(x-other))<2e-12
    assert r.stats.clipping==0


def test_adaptive_mode_higher_low_pitch_brightness_bounded():
    rate=24000
    curve=(PitchPoint(0,-1200),PitchPoint(rate//2,1200))
    n=Note('glide',0,rate,96,127,'sine',pitch_curve=curve)
    bank=note_bank(tuple(1/k for k in range(1,17)),attack=.003,release=.1)
    a,ra=render([n],Settings(rate,1,1,bandlimit_mode='adaptive'),bank)
    c,rc=render([n],Settings(rate,1,1),bank)
    assert len(ra._pending[0].partials)>len(rc._pending[0].partials)
    early=slice(rate//20,rate//8)
    # Adaptive mode preserves significant energy from harmonics while low.
    assert np.mean((a[early,0]-c[early,0])**2)>1e-5
    assert np.max(np.abs(a))<1 and not ra.stats.clipping
    assert ra.mix_gain==rc.mix_gain


def test_adaptive_taper_matches_direct_math_at_audio_samples():
    rate=24000
    curve=(PitchPoint(0,-1200),PitchPoint(2400,1200))
    n=Note('glide',0,4000,96,127,'sine',vibrato_depth=.01,vibrato_hz=4.,pitch_curve=curve)
    bank=note_bank(tuple(1/k for k in range(1,17)))
    settings=Settings(rate,1,1,bandlimit_mode='adaptive',seed=23)
    actual,r=render([n],settings,bank,block=33)
    v=_compile(n,0,settings,bank['sine'])
    age=np.arange(r.frames)
    t=age/rate
    integral=v.trajectory.integrated_frames(age)
    w=2*np.pi*n.vibrato_hz
    cycles=v.frequency/rate*integral + v.frequency*n.vibrato_depth/w*(
        np.cos(v.phase)-np.cos(w*t+v.phase))
    inst=v.frequency*(v.trajectory.instantaneous_ratio(age)+n.vibrato_depth*np.sin(w*t+v.phase))
    expected=np.zeros(r.frames)
    for k,coef,_ in v.partials:
        u=np.clip(((k*inst + v.vibrato_margin)/rate-.38)/.07,0.,1.)
        expected += coef*(1-u*u*(3-2*u))*np.sin(2*np.pi*k*cycles)
    expected*=.45
    assert np.max(np.abs(expected-actual[:,0]))<3e-12


@pytest.mark.parametrize('points', [
    (ExpressionPoint(1,.5),),
    (ExpressionPoint(0,1.),ExpressionPoint(2,0.)),
    (ExpressionPoint(0,1.),ExpressionPoint(3000,0.)),
    (ExpressionPoint(0,float('nan')),),
    (ExpressionPoint(0,1.1),),
    (ExpressionPoint(False,.5),),
    (ExpressionPoint(0,.2),ExpressionPoint(0,.5)),
])
def test_invalid_expression_curve(points):
    with pytest.raises(SynthesisError):
        PolyphonicRenderer([Note('bad',0,2400,60,expression_curve=points)],Settings(48000))


@pytest.mark.parametrize('invalid',[
    {'expression_curve':{}},
    {'expression_curve':[{'frame':0,'level':1.1}]},
    {'expression_curve':[{'frame':0,'level':.5,'extra':1}]},
    {'expression_curve':[{'frame':0,'level':'bad'}]},
])
def test_invalid_expression_json(invalid):
    score={'format':FORMAT,'notes':[dict(identity='one',start=0,stop=2400,key=69,**invalid)]}
    with pytest.raises(SynthesisError): parse_plan(json.dumps(score).encode())


def test_json_expression_modes_wav_roundtrip():
    note=Note('x',0,2500,96,127,'sine',pitch_curve=(PitchPoint(0,-1200),PitchPoint(1200,1200)),
              expression_curve=(ExpressionPoint(0,.15),ExpressionPoint(500,.95)))
    score={'format':FORMAT,'settings':{'sample_rate':24000,'channels':2,'polyphony':1,
                                      'bandlimit_mode':'adaptive','gain_mode':'score'},'notes':[asdict(note)]}
    raw=json.dumps(score).encode()
    one,report=render_wav(parse_plan(raw),block_frames=1)
    two,_=render_wav(parse_plan(raw),block_frames=701)
    assert one==two and report['bandlimit_mode']=='adaptive' and report['gain_mode']=='score'
    assert not report['clipping'] and report['sha256']


def test_adaptive_upper_bound_many_voices_and_pans():
    rate=24000
    notes=[Note(str(i),0,rate//4,84,127,'sine',pan=(i%9-4)/4,
                pitch_curve=(PitchPoint(0,-1100),PitchPoint(rate//8,600))) for i in range(48)]
    settings=Settings(rate,2,48,master_gain=.96,gain_mode='score',bandlimit_mode='adaptive')
    signal,r=render(notes,settings,note_bank((1.,.8,.6,.5,.4,.3,.2,.1)))
    assert signal.shape[1]==2 and np.max(np.abs(signal))<=settings.master_gain+1e-10
    assert not r.stats.clipping and np.isfinite(signal).all()


def test_randomized_short_score_partition_and_bounds():
    rng=np.random.default_rng(1989)
    rate=24000
    bank=note_bank((1.,.5,.2),release=.002)
    for iteration in range(20):
        notes=[]
        for i in range(8):
            start=int(rng.integers(0,400)); stop=start+int(rng.integers(120,700))
            notes.append(Note(str(i),start,stop,int(rng.integers(40,90)),int(rng.integers(1,128)),'sine',
                pan=float(rng.uniform(-1,1)),expression_curve=(ExpressionPoint(0,float(rng.uniform(.05,1.))),)))
        s=Settings(rate,2,4,seed=iteration,gain_mode='score',bandlimit_mode='adaptive')
        a,r=render(notes,s,bank,block=int(rng.integers(1,80)))
        b,q=render(notes,s,bank,block=16384)
        assert np.array_equal(a,b), iteration
        assert np.max(np.abs(a))<=s.master_gain+1e-9
        assert r.stats.stolen==q.stats.stolen and r.stats.dropped==q.stats.dropped
