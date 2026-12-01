from dataclasses import replace
import json

import numpy as np
import pytest

from sonumio.audio_core.contracts import make_buffer
from sonumio.audio_core.errors import AudioLimitError
from sonumio.audio_core.sample_mix_convolution import ConvolutionInsert, MAX_IR_TAPS
from sonumio.audio_core.sample_mix_effects import InsertProcessor, insert_cost
from sonumio.audio_core.sample_mix_graph import estimate_mix
from sonumio.audio_core.sample_mix_io import parse_insert, insert_object, parse_recipe
from sonumio.audio_core.sample_mix_render import PreparedMix
from sonumio.audio_core.sample_mix_response import insert_response, analyze_graph_response, ResponsePlan
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_preview import FrameRegion
from test_audio_core_sample_mix_archive import fixture


@pytest.mark.parametrize('partition',[32,64,128,512])
@pytest.mark.parametrize('taps_count',[1,31,32,33,65,127,300,700])
def test_hybrid_matches_direct_convolution_and_partitioning(partition,taps_count):
    rng=np.random.default_rng(5)
    taps=tuple(map(float,rng.normal(0,.01,taps_count)))
    e=ConvolutionInsert(taps,partition,.2,.8); n=1245
    x=rng.normal(0,.3,(2,n)); original=x.copy()
    actual=InsertProcessor(e,2,8000).process(x,0)
    expected=.2*x+.8*np.array([np.convolve(ch,taps)[:n] for ch in x])
    np.testing.assert_allclose(actual,expected,rtol=1e-12,atol=2e-15)
    s=InsertProcessor(e,2,8000); limits=sorted({0,1,31,32,33,63,64,65,127,128,129,256,511,512,513,n})
    out=np.concatenate([s.process(x[:,a:b],a) for a,b in zip(limits,limits[1:])],axis=1)
    np.testing.assert_array_equal(out,actual); np.testing.assert_array_equal(x,original)


def test_no_added_block_latency_and_tail_tap():
    taps=np.zeros(193); taps[0]=.5; taps[31]=.25; taps[32]=.1; taps[127]=-.3; taps[-1]=.4
    x=np.zeros((1,256)); x[0,0]=1
    result=InsertProcessor(ConvolutionInsert(tuple(map(float,taps)),32),1,8000).process(x,0)
    np.testing.assert_allclose(result[0,:193],taps,atol=1e-15)
    assert result[0,0]==.5 and result[0,31]==.25
    np.testing.assert_allclose(result[0,193:],0,atol=1e-15)


def test_long_impulse_response_and_clock_binding():
    taps=np.zeros(MAX_IR_TAPS,dtype=np.float32); taps[[0,1000,-1]]=[.25,.5,.125]
    audio=make_buffer(taps,8000); e=ConvolutionInsert.from_impulse(audio,expected_rate=8000,partition_frames=128)
    x=np.zeros((1,MAX_IR_TAPS)); x[0,0]=1
    actual=InsertProcessor(e,1,8000).process(x,0)
    np.testing.assert_allclose(actual[0],taps,atol=1e-15)
    with pytest.raises(SequenceError): ConvolutionInsert.from_impulse(audio,expected_rate=16000)
    with pytest.raises(SequenceError): ConvolutionInsert.from_impulse(make_buffer(np.zeros((2,3),dtype=np.float32),8000),expected_rate=8000)
    assert e.tail_partitions==127 and insert_cost(e,1)[0]>127*129*16


@pytest.mark.parametrize('effect',[ConvolutionInsert((.25,),32,.1,.6),ConvolutionInsert(tuple([.01]*199),32,.2,.7),ConvolutionInsert(tuple([.005]*700),128,wet=0)])
def test_response_matches_impulse(effect):
    n=1024; x=np.zeros((2,n)); x[0,0]=1; freq=np.fft.rfftfreq(n,1/8000)
    result=InsertProcessor(effect,2,8000).process(x,0)
    h=insert_response(effect,freq,2,8000)
    np.testing.assert_allclose(np.fft.rfft(result,axis=1).T,h[:,:,0],rtol=2e-10,atol=1e-13)
    assert parse_insert(json.loads(json.dumps(insert_object(effect))))==effect


@pytest.mark.parametrize('factory',[lambda:ConvolutionInsert(()),lambda:ConvolutionInsert([.5]),lambda:ConvolutionInsert((float('nan'),)),lambda:ConvolutionInsert((5.,)),lambda:ConvolutionInsert(tuple([4.]*9)),lambda:ConvolutionInsert((.5,),48),lambda:ConvolutionInsert((.5,),16),lambda:ConvolutionInsert((.5,),1024),lambda:ConvolutionInsert((.5,),wet=-1)])
def test_invalid_convolution(factory):
    with pytest.raises(SequenceError): factory()


def test_graph_causal_crop_and_bounds(monkeypatch):
    import sonumio.audio_core.sample_mix_graph as gmod
    import sonumio.audio_core.sample_mix_response as rmod
    b,r=fixture(); a,other,m=r.graph.nodes
    taps=tuple([.02]*65); e=ConvolutionInsert(taps,32)
    r=replace(r,graph=replace(r.graph,nodes=(replace(a,inserts=(e,)),other,m)),options=replace(r.options,region=FrameRegion(0,80)))
    assert parse_recipe(r.encode())==r
    whole=PreparedMix(b.project,b.sources,r.graph,r.options).render()
    part=PreparedMix(b.project,b.sources,r.graph,replace(r.options,region=FrameRegion(30,80),block_frames=7)).render()
    np.testing.assert_array_equal(part.audio.samples,whole.audio.samples[:,30:])
    assert np.max(np.abs(part.audio.samples))>0
    monkeypatch.setattr(gmod,'MAX_GRAPH_STATE_BYTES',1)
    with pytest.raises(AudioLimitError): estimate_mix(r.graph,1,8000,80,5)
    monkeypatch.setattr(rmod,'MAX_RESPONSE_WORK',100)
    with pytest.raises(AudioLimitError): analyze_graph_response(r.graph,ResponsePlan((0.,100.)),1,8000)
