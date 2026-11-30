from dataclasses import replace
import json

import numpy as np
import pytest

from sonumio.audio_core.sample_mix_dynamics import NoiseGate
from sonumio.audio_core.sample_mix_effects import KeyedCompressor, KeyedGate, PeakCompressor, GainInsert, InsertProcessor
from sonumio.audio_core.sample_mix_graph import MixGraph, MixNode, MixEdge, GraphProcessor
from sonumio.audio_core.sample_mix_io import MixRecipe, parse_recipe, parse_insert, insert_object
from sonumio.audio_core.sample_mix_edit import apply_mix_edits
from sonumio.audio_core.sample_mix_render import MixRenderOptions, inspect_mix
from sonumio.audio_core.sample_mix_response import ResponsePlan, analyze_graph_response
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_preview import FrameRegion, GainPoint, GainCurve
from test_audio_core_sample_mix_archive import fixture
from test_audio_core_sample_mix_edit import transaction


def keyed_graph(insert, key_gain=0., key_mute=False, send_curve=None):
    return MixGraph((MixNode('a-program','program',(insert,)), MixNode('z-key','key',gain=key_gain,mute=key_mute), MixNode('m')),
                    (MixEdge('a-program','m',curve=send_curve),MixEdge('z-key','m',gain=0.)), 'm')


def test_keyed_compression_reference_and_tap_semantics():
    config=PeakCompressor(.25,2,0,0)
    source=np.array([[.5,.5,.5,.5]])
    key=np.array([[1.,.25,0.,.5]])
    for tap,expected in [('pre',source*np.array([[.5,1,1,2**-.5]])),('post',source)]:
        graph=keyed_graph(KeyedCompressor('z-key',config,tap))
        assert graph.topological_order()==('z-key','a-program','m')
        result=GraphProcessor(graph,1,8000,4).process({'program':source,'key':key},0)
        np.testing.assert_allclose(result.samples,expected,atol=1e-16)
    muted=keyed_graph(KeyedCompressor('z-key',config,'pre'),key_mute=True)
    np.testing.assert_array_equal(GraphProcessor(muted,1,8000,4).process({'program':source,'key':key},0).samples,source)


def test_keyed_gate_independent_detector():
    source=np.ones((2,5))*.2
    key=np.array([[0.,0.,.6,.1,0.],[0.,.7,0.,.3,0.]])
    graph=keyed_graph(KeyedGate('z-key',NoiseGate(.5,.2,0,0,0,0),'pre'))
    out=GraphProcessor(graph,2,8000,5).process({'program':source,'key':key},0).samples
    np.testing.assert_array_equal(out,source*np.array([[0,1,1,1,0]]))


@pytest.mark.parametrize('config',[KeyedCompressor('z-key',PeakCompressor(.15,3,2,8),'pre'),
    KeyedGate('z-key',NoiseGate(.25,.15,1,2,3,.1),'pre')])
def test_partition_and_automated_send(config):
    graph=keyed_graph(config,send_curve=GainCurve((GainPoint(0,0),GainPoint(37,1),GainPoint(99,.2))))
    source={name:np.random.default_rng(i).normal(0,.3,(2,100)) for i,name in enumerate(graph.track_names)}
    whole=GraphProcessor(graph,2,8000,100).process(source,0).samples
    p=GraphProcessor(graph,2,8000,100)
    bounds=[0,1,7,8,47,48,100]
    parts=[p.process({name:values[:,a:b] for name,values in source.items()},a).samples for a,b in zip(bounds,bounds[1:])]
    np.testing.assert_array_equal(np.concatenate(parts,axis=1),whole)
    recipe=MixRecipe('0'*64,graph,MixRenderOptions(FrameRegion(0,100)))
    assert parse_recipe(recipe.encode())==recipe
    assert parse_insert(json.loads(json.dumps(insert_object(config))))==config


@pytest.mark.parametrize('key',['missing','a-program','m'])
def test_invalid_key_dependencies(key):
    with pytest.raises(SequenceError,match='key'):
        keyed_graph(KeyedGate(key))


def test_audio_and_sidechain_cycle_detected():
    with pytest.raises(SequenceError,match='cycle'):
        MixGraph((MixNode('a','source',(KeyedCompressor('bus'),)),MixNode('bus'),MixNode('m')),
                 (MixEdge('a','bus'),MixEdge('bus','m')), 'm')
    with pytest.raises(SequenceError,match='cycle'):
        MixGraph((MixNode('a','source',(KeyedCompressor('b'),)),MixNode('b','key',(KeyedGate('a'),)),MixNode('m')),
                 (MixEdge('a','m'),MixEdge('b','m')), 'm')


def test_insert_detector_geometry_checks():
    p=InsertProcessor(KeyedGate('key'),1,8000)
    source=np.ones((1,3))
    with pytest.raises(SequenceError):
        p.process(source,0)
    with pytest.raises(SequenceError):
        p.process(source,0,detector=np.ones((1,2)))
    assert p.position==0
    p.process(source,0,detector=source)
    with pytest.raises(SequenceError):
        InsertProcessor(GainInsert(),1,8000).process(source,0,detector=source)


def test_edit_renames_sidechain_and_edits_send_curve():
    bundle,recipe=fixture()
    graph=replace(recipe.graph,nodes=(replace(recipe.graph.nodes[0],inserts=(KeyedCompressor('b'),)),*recipe.graph.nodes[1:]))
    recipe=replace(recipe,graph=graph)
    ops=[{'op':'node-rename','name':'b','new_name':'kick'},
         {'op':'send-set','source':'a','target':'m','tap':'post','curve':{'points':[{'frame':0,'gain':.5},{'frame':5,'gain':1.}]}}]
    result=apply_mix_edits(recipe,transaction(recipe,ops),bundle=bundle).recipe
    assert result.graph.nodes[0].inserts[0].key_node=='kick'
    assert result.options.retain_nodes==('kick','a')
    assert result.graph.edges[0].curve.points[-1].gain==1
    with pytest.raises(SequenceError,match='key'):
        apply_mix_edits(result,transaction(result,[{'op':'options-set','options':{'region':{'start':0,'stop':10}}},
            {'op':'send-remove','source':'kick','target':'m','tap':'post'},{'op':'node-remove','name':'kick'}]))
    bad=replace(result,graph=replace(result.graph,edges=(replace(result.graph.edges[0],curve=GainCurve((GainPoint(8000,1),))),*result.graph.edges[1:])))
    with pytest.raises(SequenceError,match='send automation'):
        inspect_mix(bundle.project,bad.graph,bad.options)


def test_frequency_response_rejects_dynamic_keys_and_sends():
    for insert in (KeyedCompressor('z-key'),KeyedGate('z-key')):
        with pytest.raises(SequenceError,match='nonlinear'):
            analyze_graph_response(keyed_graph(insert),ResponsePlan((0.,100.)),1,8000)
    transparent=KeyedCompressor('z-key',PeakCompressor(ratio=1,makeup=.5))
    graph=keyed_graph(transparent)
    report=analyze_graph_response(graph,ResponsePlan((0.,)),1,8000)
    assert next(t for t in report.transfers if t.track=='program').values==(((.5+0j,),),)
    with pytest.raises(SequenceError,match='time-varying'):
        analyze_graph_response(keyed_graph(transparent,send_curve=GainCurve((GainPoint(0,0),GainPoint(2,1)))),ResponsePlan((0.,)),1,8000)
