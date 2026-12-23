"""Independent round-2 numerical and adversarial checks of production DSP."""
import json
import math
from dataclasses import asdict

import numpy as np
import pytest

from sonumio.audio_core.polyphonic_synthesis import (
    Envelope, Note, Settings, Timbre, PolyphonicRenderer, SynthesisError,
    _compile, note_frequency,
)
from sonumio.audio_core.polyphonic_pitch import PitchPoint, PitchTrajectory
from sonumio.audio_core.polyphonic_synthesis_io import FORMAT, parse_plan, render_wav


def render(notes, settings, block=4096, **kw):
    renderer = PolyphonicRenderer(notes, settings, **kw)
    return np.concatenate(list(renderer.blocks(block))), renderer


def flat(coefficients=(1.,), attack=0., release=0.):
    return Timbre(coefficients, 0., 0., 0., Envelope(attack, 0., 1., release))


@pytest.mark.parametrize('rate', [24000,44100,48000,96000])
def test_pitch_primitive_against_gauss_quadrature(rate):
    points = (PitchPoint(0,-300),PitchPoint(rate//4,900),PitchPoint(rate//2,-600))
    trajectory = PitchTrajectory.compile(points,rate,rate)
    # Independent 4-node Gaussian quadrature, exact for cubic segments.
    nodes, weights = np.polynomial.legendre.leggauss(4)
    def reference(end):
        value=0.
        for i, p in enumerate(points):
            a=p.frame
            if end <= a: break
            b=min(end,points[i+1].frame) if i+1<len(points) else end
            x=(a+b)/2+(b-a)/2*nodes
            r=2**(p.cents/1200)
            if i+1<len(points):
                u=(x-a)/(points[i+1].frame-a)
                r=r+(2**(points[i+1].cents/1200)-r)*(3*u**2-2*u**3)
            value+=(b-a)/2*np.sum(weights*r)
        return value
    ages=np.array([0,1,rate/8,rate//4-1,rate//4,rate//4+1,rate//2,rate*.9,rate*1.2])
    error=np.max(np.abs(trajectory.integrated_frames(ages)-np.array([reference(x) for x in ages])))*440/rate
    assert error <= 2e-8
    assert np.all((trajectory.instantaneous_ratio(ages)>=trajectory.minimum)&(trajectory.instantaneous_ratio(ages)<=trajectory.maximum))
    with pytest.raises(ValueError): trajectory.frames.setflags(write=True)


@pytest.mark.parametrize('rate',[44100,48000,96000])
def test_high_register_automation_oversampled_reference(rate):
    points=(PitchPoint(0,-600),PitchPoint(rate//4,400),PitchPoint(rate//2,-200))
    n=Note('high',0,rate*3//4,105,127,'sine',vibrato_depth=.02,vibrato_hz=7.,pitch_curve=points)
    s=Settings(rate,1,1,seed=17)
    bank={'sine':flat((1.,.6,.4,.3,.2,.1),.05,.25)}
    y,r=render([n],s,timbres=bank)
    voice=_compile(n,0,s,bank['sine'])
    assert all(k*voice.frequency*(voice.trajectory.maximum+n.vibrato_depth)+8*n.vibrato_hz < .45*rate for k,_,_ in voice.partials)
    # Same physical trajectory sampled four times faster; direct sine sum
    # and independent piecewise primitive expressed in seconds.
    t=np.arange(r.frames*4)/(rate*4)
    cycles=np.zeros_like(t)
    for i,p in enumerate(points):
        begin=p.frame/rate; ratio=2**(p.cents/1200)
        if i+1<len(points):
            duration=(points[i+1].frame-p.frame)/rate
            u=np.clip((t-begin)/duration,0,1)
            delta=2**(points[i+1].cents/1200)-ratio
            cycles+=duration*(ratio*u+delta*(u**3-.5*u**4))
        else: cycles+=np.maximum(t-begin,0)*ratio
    w=2*np.pi*n.vibrato_hz
    cycles=voice.frequency*(cycles+n.vibrato_depth/w*(math.cos(voice.phase)-np.cos(w*t+voice.phase)))
    a=np.clip(t/.05,0,1); b=np.clip((t-.75)/.25,0,1)
    env=(3*a*a-2*a*a*a)*(1-3*b*b+2*b*b*b)
    ref=sum(c*np.sin(2*np.pi*k*cycles) for k,c,_ in voice.partials)*env*.45
    spectrum=np.fft.rfft(ref); spectrum[rate//2:]=0
    lp=np.fft.irfft(spectrum,n=len(ref))[::4]
    relative=np.linalg.norm(y[:,0]-lp)/np.linalg.norm(lp)
    # 44.1k uses rounded envelope frames, exact for .05/.25 seconds.
    assert relative < 1e-6


@pytest.mark.parametrize('block',[1,17,113,1024,16384])
def test_automation_and_score_gain_partition(block):
    points=(PitchPoint(0,0),PitchPoint(130,200),PitchPoint(390,-300))
    notes=[Note('a',0,650,60,127,'sine',-.5,pitch_curve=points),
           Note('b',200,850,64,90,'sine',.3,pitch_curve=points),
           Note('c',400,1050,67,110,'sine',.7,pitch_curve=points)]
    settings=Settings(24000,2,2,gain_mode='score')
    bank={'sine':flat((1.,.3),.003,.01)}
    a,r=render(notes,settings,block=block,timbres=bank)
    b,q=render(notes,settings,block=4096,timbres=bank)
    assert np.max(np.abs(a-b))<=2e-12 and r.stats.stolen==q.stats.stolen==1
    assert r.mix_gain==q.mix_gain and r.stats.clipping==0


@pytest.mark.parametrize('channels',[1,2])
def test_score_gain_constant_dynamics_and_sparse_headroom(channels):
    n=Note('a',0,24000,69,127,'sine')
    bank={'sine':flat()}
    a,r=render([n],Settings(24000,channels,16),timbres=bank)
    b,q=render([n],Settings(24000,channels,16,gain_mode='score'),timbres=bank)
    assert q.mix_gain/r.mix_gain>=8
    assert np.max(np.abs(b-a*(q.mix_gain/r.mix_gain)))<=2e-12
    assert np.max(np.abs(b))<=q.settings.master_gain+1e-12


@pytest.mark.parametrize('channels',[1,2])
@pytest.mark.parametrize('polyphony',[1,4,16,64])
def test_score_gain_adversarial_coherent_voices(channels,polyphony):
    notes=[Note(str(i), (i//polyphony)*240, 2000+i, 69,127,'sine',-1.) for i in range(polyphony*3)]
    bank={'sine':flat((1.,.8,.4,-.2),.002,.01)}
    s=Settings(24000,channels,polyphony,master_gain=.93,gain_mode='score')
    y,r=render(notes,s,block=37,timbres=bank)
    assert np.max(np.abs(y)) <= s.master_gain+1e-10
    assert r.stats.peak_active<=polyphony and r.stats.peak_tails<=polyphony
    assert r.stats.clipping==0 and r.stats.stolen==polyphony*2


def test_sparse_harmonics_reference_and_budget():
    rate=48000; n=Note('sparse',0,rate,36,127,'sine')
    bank={'sine':flat((1.,)+(0.,)*30+(-.7,))}
    s=Settings(rate,1,1)
    y,_=render([n],s,timbres=bank)
    v=_compile(n,0,s,bank['sine'])
    assert v.direct_partials and v.work_per_frame==8
    phase=2*np.pi*np.remainder(v.frequency*np.arange(rate)/rate,1.)
    expected=sum(c*np.sin(k*phase) for k,c,_ in v.partials)*.45
    assert np.max(np.abs(y[:,0]-expected))<=2e-12
    # 64 long sparse notes previously counted as only 2 partials/frame.
    with pytest.raises(SynthesisError,match='work'):
        PolyphonicRenderer([Note(str(i),0,rate*90,36,127,'sine') for i in range(64)],Settings(rate),timbres=bank)


@pytest.mark.parametrize('curve',[
    (PitchPoint(1,0),), (PitchPoint(0,0),PitchPoint(1,100)),
    (PitchPoint(0,0),PitchPoint(2000,10)), (PitchPoint(0,float('nan')),),
    (PitchPoint(0,1201),), (PitchPoint(False,0),),
])
def test_invalid_pitch_points(curve):
    with pytest.raises(SynthesisError):
        PolyphonicRenderer([Note('bad',0,1000,60,pitch_curve=curve)],Settings(48000))


def test_pitch_curve_rejects_out_of_band_and_bad_json():
    with pytest.raises(SynthesisError,match='fundamental'):
        PolyphonicRenderer([Note('bad',0,1000,127,pitch_curve=(PitchPoint(0,1200),))],Settings(24000))
    plan={'format':FORMAT,'notes':[{'identity':'n','start':0,'stop':1000,'key':60,'pitch_curve':{}}]}
    with pytest.raises(SynthesisError): parse_plan(json.dumps(plan).encode())
    plan['notes'][0]['pitch_curve']=[{'frame':0,'cents':0,'extra':1}]
    with pytest.raises(SynthesisError): parse_plan(json.dumps(plan).encode())


def test_automated_score_wav_and_legacy_json_defaults():
    n=Note('x',0,2400,60,127,'sine',pitch_curve=(PitchPoint(0,0),PitchPoint(1200,700)))
    plan={'format':FORMAT,'notes':[asdict(n)],'settings':{'sample_rate':24000,'gain_mode':'score','polyphony':8}}
    raw=json.dumps(plan).encode()
    data,report=render_wav(parse_plan(raw),31)
    other,_=render_wav(parse_plan(raw),4096)
    assert data==other and report['gain_mode']=='score' and report['mix_gain']>.8
    plan['notes'][0].pop('pitch_curve'); plan['settings'].pop('gain_mode')
    _,report=render_wav(parse_plan(json.dumps(plan).encode()))
    assert report['gain_mode']=='fixed' and report['mix_gain']==.9/16
