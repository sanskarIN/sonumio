from dataclasses import replace
import math

import numpy as np
import pytest

from sonumio.audio_core.sample_mix_effects import DelayInsert, InsertProcessor, insert_cost
from sonumio.audio_core.sample_mix_io import insert_object, parse_insert, parse_recipe
from sonumio.audio_core.sample_mix_modulation import ModulatedDelayInsert, RingModInsert, TremoloInsert
from sonumio.audio_core.sample_mix_response import insert_response
from sonumio.audio_core.sample_mix_render import PreparedMix
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_preview import FrameRegion
from test_audio_core_sample_mix_archive import fixture


@pytest.mark.parametrize('effect',[TremoloInsert(17,.7,.25,.5),TremoloInsert(19,.7,.1,.3,'triangle'),
    RingModInsert(370,.8,.25,.5),ModulatedDelayInsert(4.5,3.,13.,.5,.7,-.6,.17,.25),
    ModulatedDelayInsert(3.,2.,14.,.2,.8,.6,0.,.5,'triangle','cross'),ModulatedDelayInsert(1.,0.,0.,.2,.8,.4)])
def test_exact_partition_invariance_and_roundtrip(effect):
    x=np.random.default_rng(40).normal(0,.4,(2,541)); before=x.copy()
    a=InsertProcessor(effect,2,8000).process(x,0); state=InsertProcessor(effect,2,8000)
    edges=[0,1,2,4,31,57,123,291,540,541]
    b=np.concatenate([state.process(x[:,i:j],i) for i,j in zip(edges,edges[1:])],axis=1)
    np.testing.assert_array_equal(a,b); np.testing.assert_array_equal(x,before)
    assert parse_insert(insert_object(effect))==effect


@pytest.mark.parametrize('waveform',['sine','triangle'])
@pytest.mark.parametrize('feedback_mode',['independent','cross'])
def test_variable_delay_against_unbounded_scalar_oracle(waveform,feedback_mode):
    rate=8000; n=257
    e=ModulatedDelayInsert(6.,4.,100,.2,.7,.5,.1,.25,waveform,feedback_mode)
    x=np.random.default_rng(13).normal(0,.3,(2,n)); memory=np.zeros_like(x); y=np.zeros_like(x)
    for i in range(n):
        delayed=[]
        for ch in range(2):
            phase=(i*e.frequency_hz/rate+e.phase+ch*e.stereo_phase)%1
            wave=math.sin(2*math.pi*phase) if waveform=='sine' else 1-4*abs(phase-.5)
            d=e.center_frames+e.depth_frames*wave; k=int(d); f=d-k
            recent=memory[ch,i-k] if i>=k else 0.
            older=memory[ch,i-k-1] if i>k else 0.
            delayed.append(recent*(1-f)+older*f)
        for ch in range(2):
            y[ch,i]=e.dry*x[ch,i]+e.wet*delayed[ch]
            memory[ch,i]=x[ch,i]+e.feedback*delayed[1-ch if feedback_mode=='cross' else ch]
    a=InsertProcessor(e,2,rate).process(x,0)
    np.testing.assert_allclose(a,y,rtol=1e-13,atol=2e-15)


def test_integer_delay_equivalent_and_fractional_impulse():
    x=np.random.default_rng(4).normal(0,.2,(2,301))
    e=ModulatedDelayInsert(5.,0.,0.,.3,.6,-.4)
    np.testing.assert_array_equal(InsertProcessor(e,2,8000).process(x,0),InsertProcessor(DelayInsert(5,.3,.6,-.4),2,8000).process(x,0))
    x=np.zeros((1,12)); x[0,0]=1
    y=InsertProcessor(ModulatedDelayInsert(3.25,dry=0,wet=1),1,8000).process(x,0)
    assert y.tolist()==[[0,0,0,.75,.25,0,0,0,0,0,0,0]]


@pytest.mark.parametrize('effect',[TremoloInsert(0,.7,.2,.4),RingModInsert(0,1,.25,.5),
    ModulatedDelayInsert(5.25,1.,0.,.4,.6,.35,.12,.25,'sine','cross'),
    ModulatedDelayInsert(5.25,0.,10.,.3,.9,-.5),ModulatedDelayInsert(9,3,10,wet=0),
    TremoloInsert(12,0),RingModInsert(440,0)])
def test_static_response_matches_fft(effect):
    n=1024; freq=np.fft.rfftfreq(n,1/8000); h=insert_response(effect,freq,2,8000)
    for ch in range(2):
        x=np.zeros((2,n)); x[ch,0]=1
        y=InsertProcessor(effect,2,8000).process(x,0)
        np.testing.assert_allclose(np.fft.rfft(y,axis=1).T,h[:,:,ch],rtol=1e-10,atol=1e-10)


@pytest.mark.parametrize('effect',[TremoloInsert(),RingModInsert(),ModulatedDelayInsert(10,4)])
def test_time_varying_response_not_claimed(effect):
    with pytest.raises(SequenceError,match='time-varying'):
        insert_response(effect,np.array([0.,100.]),2,8000)


def test_tremolo_and_ring_sidebands():
    rate=8000; n=8000; t=np.arange(n)/rate
    trem=InsertProcessor(TremoloInsert(5,1),1,rate).process(np.ones((1,n)),0)[0]
    np.testing.assert_allclose(trem,.5-.5*np.sin(2*np.pi*5*t),atol=5e-15)
    carrier=np.cos(2*np.pi*500*t)[None,:]
    ring=InsertProcessor(RingModInsert(100),1,rate).process(carrier,0)
    bins=np.abs(np.fft.rfft(ring[0]))*2/n
    assert bins[400]==pytest.approx(.5) and bins[600]==pytest.approx(.5)
    bins[[400,600]]=0; assert bins.max()<1e-12


@pytest.mark.parametrize('factory',[lambda:TremoloInsert(depth=1.1),lambda:TremoloInsert(waveform='square'),lambda:TremoloInsert(phase=-1),lambda:RingModInsert(mix=-1),lambda:ModulatedDelayInsert(1,.1),lambda:ModulatedDelayInsert(384000,1),lambda:ModulatedDelayInsert(10,feedback=1),lambda:ModulatedDelayInsert(10,feedback_mode='cycle')])
def test_invalid_effect(factory):
    with pytest.raises(SequenceError): factory()


@pytest.mark.parametrize('effect',[TremoloInsert(stereo_phase=.25),RingModInsert(stereo_phase=.1),ModulatedDelayInsert(5,feedback_mode='cross'),RingModInsert(4000)])
def test_mono_or_nyquist_rejection(effect):
    with pytest.raises(SequenceError): InsertProcessor(effect,1,8000)


def test_graph_region_state_and_recipe():
    b,r=fixture(); a,other,m=r.graph.nodes
    a=replace(a,inserts=(ModulatedDelayInsert(4,2,31,feedback=.4),TremoloInsert(21,.4),RingModInsert(120,.3)))
    r=replace(r,graph=replace(r.graph,nodes=(a,other,m)))
    assert parse_recipe(r.encode())==r
    full=PreparedMix(b.project,b.sources,r.graph,r.options).render()
    partial=PreparedMix(b.project,b.sources,r.graph,replace(r.options,region=FrameRegion(3,13),block_frames=2)).render()
    np.testing.assert_array_equal(partial.audio.samples,full.audio.samples[:,3:])
    assert insert_cost(a.inserts[0],1)[0]==(math.ceil(6)+1)*8
