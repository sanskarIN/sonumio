from dataclasses import replace

import numpy as np
import pytest

from sonumio.audio_core.errors import AudioLimitError
from sonumio.audio_core.sample_mix_effects import DelayInsert, FIRInsert, GainInsert, PeakCompressor
from sonumio.audio_core.sample_mix_graph import MixNode, MixEdge, MixGraph, GraphProcessor, estimate_mix
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_preview import GainCurve, GainPoint


def graph_fixture():
    return MixGraph((MixNode('a', 'drums', (GainInsert(2),), .5),
                     MixNode('b', 'bass'), MixNode('fx', inserts=(DelayInsert(2, 0, 1),)),
                     MixNode('master', gain=.5)),
                    (MixEdge('a','master'), MixEdge('b','master'),
                     MixEdge('a','fx', .25, 'pre'), MixEdge('fx','master')), 'master')


def test_send_reference_and_pre_fader():
    graph = graph_fixture()
    drums = np.array([[1., 0, 0, 0]])
    bass = np.array([[0., .5, 0, 0]])
    processor = GraphProcessor(graph, 1, 8000, 4, retain_nodes=('a', 'fx'))
    result = processor.process({'drums': drums, 'bass': bass}, 0)
    np.testing.assert_array_equal(result.samples, [[.5, .25, .25, 0]])
    np.testing.assert_array_equal(result.nodes['a'], drums)
    np.testing.assert_array_equal(result.nodes['fx'], [[0, 0, .5, 0]])
    assert graph.topological_order() == ('a', 'b', 'fx', 'master')
    assert graph.track_names == ('bass', 'drums')


def test_muted_nodes_suppress_pre_and_post():
    graph = graph_fixture()
    graph = replace(graph, nodes=(replace(graph.nodes[0], mute=True), *graph.nodes[1:]))
    result = GraphProcessor(graph, 1, 8000, 4).process({'drums': np.ones((1, 4)), 'bass': np.zeros((1, 4))}, 0)
    assert not np.any(result.samples)


def test_same_target_pre_and_post_add_and_curve_only_affects_post():
    graph = MixGraph((MixNode('a','t', gain=.5, curve=GainCurve((GainPoint(0,0), GainPoint(2,2)))), MixNode('m')),
                     (MixEdge('a','m',tap='pre'), MixEdge('a','m',tap='post')), 'm')
    block = GraphProcessor(graph, 1, 8000, 3).process({'t': np.ones((1,3))}, 0)
    np.testing.assert_array_equal(block.samples, [[1,1.5,2]])


def test_partition_and_declaration_order_independence():
    graph = graph_fixture()
    graph = replace(graph, nodes=(*graph.nodes[:3], replace(graph.nodes[3], inserts=(FIRInsert((.5,.25)), PeakCompressor(.2,2,0,4)))))
    inputs = {name: np.random.default_rng(i).normal(0,.3,(2,97)) for i,name in enumerate(graph.track_names)}
    whole = GraphProcessor(graph,2,8000,97).process(inputs,0).samples
    reverse = replace(graph,nodes=graph.nodes[::-1],edges=graph.edges[::-1])
    actual = GraphProcessor(reverse,2,8000,97).process(inputs,0).samples
    np.testing.assert_array_equal(whole,actual)
    processor = GraphProcessor(graph,2,8000,97)
    bounds = [0,1,4,9,44,97]
    chunks = [processor.process({name: value[:,a:b] for name,value in inputs.items()},a).samples for a,b in zip(bounds,bounds[1:])]
    np.testing.assert_array_equal(np.concatenate(chunks,axis=1),whole)


@pytest.mark.parametrize('change', [
    lambda g: replace(g, master='unknown'),
    lambda g: replace(g, master='a'),
    lambda g: replace(g, nodes=(*g.nodes, g.nodes[0])),
    lambda g: replace(g, nodes=(*g.nodes, MixNode('stray'))),
    lambda g: replace(g, nodes=(*g.nodes, MixNode('stray','bass'))),
    lambda g: replace(g, edges=(*g.edges, g.edges[0])),
    lambda g: replace(g, edges=(*g.edges, MixEdge('unknown','master'))),
    lambda g: replace(g, edges=(*g.edges, MixEdge('master','fx'))),
    lambda g: replace(g, edges=(*g.edges, MixEdge('fx','a'))),
    lambda g: replace(g, edges=tuple(e for e in g.edges if e.source!='fx')),
    lambda g: replace(g, edges=tuple(e for e in g.edges if e.target!='fx')),
])
def test_invalid_topologies(change):
    with pytest.raises(SequenceError):
        change(graph_fixture())


def test_explicit_cycle_detected():
    with pytest.raises(SequenceError,match='cycle'):
        MixGraph((MixNode('t','t'), MixNode('x'), MixNode('y'), MixNode('m')),
                 (MixEdge('t','x'), MixEdge('x','y'), MixEdge('y','x'), MixEdge('y','m')), 'm')


def test_preflight_limits(monkeypatch):
    import sonumio.audio_core.sample_mix_graph as module
    g = graph_fixture()
    budget = estimate_mix(g, 2, 8000, 100, 10)
    assert budget.state_bytes == 32
    assert budget.work_units > 0
    for attr in ('MAX_GRAPH_STATE_BYTES', 'MAX_GRAPH_BLOCK_BYTES', 'MAX_GRAPH_WORK'):
        with monkeypatch.context() as context:
            context.setattr(module, attr, 1)
            with pytest.raises(AudioLimitError):
                estimate_mix(g,2,8000,100,10)


def test_strict_block_contract():
    p = GraphProcessor(graph_fixture(),1,8000,8,4)
    values = {'drums': np.zeros((1,4)), 'bass': np.zeros((1,4))}
    with pytest.raises(SequenceError):
        p.process({'drums': values['drums']}, 0)
    with pytest.raises(SequenceError):
        p.process(values, 1)
    with pytest.raises(SequenceError):
        p.process({**values,'bass':np.zeros((1,3))},0)
    with pytest.raises(AudioLimitError):
        p.process({key:np.zeros((1,5)) for key in values},0)
    assert p.position == 0
    p.process(values,0); p.process(values,4)
    with pytest.raises(AudioLimitError):
        p.process(values,8)


def test_failed_processing_cannot_be_reused():
    g = MixGraph.direct(('t',),gain=4)
    p = GraphProcessor(g,1,8000,2)
    with pytest.raises(AudioLimitError):
        p.process({'t':np.ones((1,2))*1e12},0)
    with pytest.raises(SequenceError,match='failed'):
        p.process({'t':np.ones((1,2))},0)
