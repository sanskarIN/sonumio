from dataclasses import replace
import json
import math

import numpy as np
import pytest

from sonumio.audio_core.errors import AudioIntegrityError, AudioLimitError
from sonumio.audio_core.sample_mix_alignment import align_graph,align_recipe
from sonumio.audio_core.sample_mix_effects import DelayInsert,InsertProcessor,KeyedCompressor,insert_cost
from sonumio.audio_core.sample_mix_graph import MixGraph,MixNode,MixEdge,GraphProcessor,estimate_mix
from sonumio.audio_core.sample_mix_io import insert_object,parse_insert,parse_recipe
from sonumio.audio_core.sample_mix_latency import LatencyDelayInsert,LookaheadLimiterInsert
from sonumio.audio_core.sample_mix_render import PreparedMix
from sonumio.audio_core.sample_mix_response import analyze_graph_response,ResponsePlan
from sonumio.audio_core.sample_project_cli import main
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_bundle import create_bundle
from sonumio.audio_core.sample_sequence_preview import FrameRegion,GainCurve,GainPoint
from test_audio_core_sample_mix_archive import fixture


@pytest.mark.parametrize('lookahead',[0,1,4,33,900])
@pytest.mark.parametrize('release',[0,2.5,200])
def test_limiter_window_oracle_and_partition_invariance(lookahead,release):
    n=513; rate=8000; ceiling=.3; x=np.random.default_rng(33).normal(0,.7,(2,n)); gain=1.
    a=math.exp(-1/(release*rate/1000)) if release else 0.
    expected=np.zeros_like(x)
    for i in range(n):
        maximum=np.max(np.abs(x[:,max(0,i-lookahead):i+1])); needed=min(1.,ceiling/maximum) if maximum else 1.
        gain=needed if needed<gain else min(needed,a*gain+(1-a)*needed)
        if i>=lookahead:
            expected[:,i]=x[:,i-lookahead]*gain
    effect=LookaheadLimiterInsert(ceiling,lookahead,release)
    whole=InsertProcessor(effect,2,rate).process(x,0)
    np.testing.assert_allclose(whole,expected,rtol=2e-15,atol=1e-16)
    assert np.max(np.abs(whole))<=ceiling
    state=InsertProcessor(effect,2,rate); parts=[0,1,4,33,51,200,512,513]
    np.testing.assert_array_equal(np.concatenate([state.process(x[:,a:b],a) for a,b in zip(parts,parts[1:])],axis=1),whole)
    assert parse_insert(json.loads(json.dumps(insert_object(effect))))==effect


@pytest.mark.parametrize('latency',[0,1,7,100])
def test_declared_delay_exact(latency):
    x=np.arange(36,dtype=np.float64).reshape(2,18)
    effect=LatencyDelayInsert(latency); expected=np.pad(x,((0,0),(latency,0)))[:,:18]
    state=InsertProcessor(effect,2,8000)
    actual=np.concatenate([state.process(x[:,:5],0),state.process(x[:,5:],5)],axis=1)
    np.testing.assert_array_equal(actual,expected)
    assert insert_cost(effect,2)[0]==latency*16


def graph_fixture():
    return MixGraph((MixNode('a','first'),MixNode('b','second',inserts=(LatencyDelayInsert(3),)),
                     MixNode('fx',inserts=(LatencyDelayInsert(5),)),MixNode('m',inserts=(LatencyDelayInsert(2),))),
                    (MixEdge('a','m'),MixEdge('b','m',delay_frames=1),MixEdge('a','fx'),MixEdge('b','fx',tap='pre'),MixEdge('fx','m')),'m')


def test_alignment_parallel_and_nested_paths():
    graph=graph_fixture(); report=align_graph(graph); g=report.graph
    assert report.master_latency_frames==10
    assert [s.additional_delay_frames for s in report.sends]==[8,4,3,0,0]
    assert report.added_delay_frames==15
    assert align_graph(g).graph==g and align_graph(g).added_delay_frames==0
    n=64; x=np.zeros((1,n)); x[0,0]=1
    y=GraphProcessor(g,1,8000,n).process({'first':x,'second':x},0).samples
    assert y[0,10]==4 and np.count_nonzero(y)==1
    freqs=tuple(map(float,np.fft.rfftfreq(n,1/8000)))
    response=analyze_graph_response(g,ResponsePlan(freqs),1,8000)
    for name in ('first','second'):
        samples=GraphProcessor(g,1,8000,n).process({'first':x if name=='first' else x*0,'second':x if name=='second' else x*0},0).samples
        h=next(t for t in response.transfers if t.track==name)
        np.testing.assert_allclose(np.fft.rfft(samples[0]),np.array(h.values)[:,0,0],atol=1e-13)


def test_limiter_latency_and_musical_delay_not_compensated():
    g=MixGraph((MixNode('a','first',inserts=(LookaheadLimiterInsert(lookahead_frames=5),)),
                MixNode('b','second',inserts=(DelayInsert(17),)),MixNode('m')),
               (MixEdge('a','m'),MixEdge('b','m')),'m')
    r=align_graph(g)
    assert r.master_latency_frames==5 and r.graph.edges[1].delay_frames==5
    keyed=replace(g,nodes=(replace(g.nodes[0],inserts=(KeyedCompressor('b'),)),*g.nodes[1:]))
    with pytest.raises(SequenceError,match='detector'):align_graph(keyed)


def test_delay_after_automation_and_partition_invariance():
    curve=GainCurve((GainPoint(0,0),GainPoint(5,1)),mode='linear')
    g=MixGraph((MixNode('a','first'),MixNode('m')),(MixEdge('a','m',curve=curve,delay_frames=3),),'m')
    x=np.ones((1,13)); whole=GraphProcessor(g,1,8000,13).process({'first':x},0).samples
    expect=np.zeros((1,13)); expect[0,3:]=curve.values(FrameRegion(0,10))
    np.testing.assert_array_equal(whole,expect)
    p=GraphProcessor(g,1,8000,13,4)
    y=np.concatenate([p.process({'first':x[:,i:min(i+4,13)]},i).samples for i in range(0,13,4)],axis=1)
    np.testing.assert_array_equal(y,expect)


def test_alignment_recipe_and_budget(monkeypatch):
    import sonumio.audio_core.sample_mix_graph as module
    b,r=fixture(); r=replace(r,graph=graph_fixture(),options=replace(r.options,retain_nodes=('a','fx')))
    aligned=align_recipe(b,r,expected_recipe_sha256=r.sha256)
    assert parse_recipe(aligned.recipe.encode())==aligned.recipe
    assert aligned.as_dict()['output_extended'] is False
    with pytest.raises(AudioIntegrityError):align_recipe(b,r,expected_recipe_sha256='0'*64)
    with pytest.raises(AudioIntegrityError):align_recipe(b,r,expected_recipe_sha256=r.sha256,expected_result_sha256='0'*64)
    whole=PreparedMix(b.project,b.sources,aligned.recipe.graph,r.options).render()
    part=PreparedMix(b.project,b.sources,aligned.recipe.graph,replace(r.options,region=FrameRegion(8,13),block_frames=2)).render()
    np.testing.assert_array_equal(part.audio.samples,whole.audio.samples[:,8:])
    monkeypatch.setattr(module,'MAX_GRAPH_STATE_BYTES',50)
    with pytest.raises(AudioLimitError):align_recipe(b,r,expected_recipe_sha256=r.sha256)


def test_cli_align(tmp_path,capsys):
    b,r=fixture(); r=replace(r,graph=graph_fixture(),options=replace(r.options,retain_nodes=()))
    source=tmp_path/'b.zip'; source.write_bytes(create_bundle(b.project,b.sources)); recipe=tmp_path/'r.json';recipe.write_bytes(r.encode());out=tmp_path/'a.json'
    args=['mix-align-latency',str(source),str(recipe),'--expected-recipe-sha256',r.sha256]
    assert main(args+['--estimate-only'])==0
    report=json.loads(capsys.readouterr().out); assert report['master_latency_frames']==10
    assert main(args+['--output',str(out)])==0
    assert parse_recipe(out.read_bytes()).sha256==report['recipe_sha256']
