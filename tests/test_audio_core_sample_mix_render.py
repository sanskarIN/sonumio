from dataclasses import replace
import json

import numpy as np
import pytest

from sonumio.audio_core.errors import AudioIntegrityError, AudioLimitError
from sonumio.audio_core.sample_mix_effects import ChannelMatrix, DelayInsert, FIRInsert, GainInsert, OnePoleFilter, PeakCompressor, StereoBalance
from sonumio.audio_core.sample_mix_graph import MixGraph, MixNode, MixEdge
from sonumio.audio_core.sample_mix_io import MixRecipe, parse_recipe, insert_object, parse_insert
from sonumio.audio_core.sample_mix_render import MixRenderOptions, PreparedMix, render_mix, inspect_mix
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_preview import FrameRegion, GainCurve, GainPoint
from test_audio_core_sample_sequence_project import project_fixture


def test_direct_graph_matches_existing_project():
    project, sources = project_fixture()
    project = replace(project, gain=.72)
    graph = MixGraph.direct(('first','second'),gain=project.gain)
    expected = project.render(sources).audio
    actual = render_mix(project,sources,graph,MixRenderOptions(FrameRegion(0,expected.frames),511))
    np.testing.assert_array_equal(expected.samples,actual.audio.samples)
    assert actual.report.as_dict()['project_master_gain_replaced']


def processed_graph():
    return MixGraph((MixNode('first','first',(DelayInsert(9, .5,.75,.5),)),
                     MixNode('second','second',(OnePoleFilter(1800),)),
                     MixNode('bus',inserts=(FIRInsert((.5,.5)),),gain=.8),
                     MixNode('master',inserts=(PeakCompressor(.2,3,0,10),),gain=.4)),
                    (MixEdge('first','bus'),MixEdge('second','bus'),MixEdge('bus','master')), 'master')


@pytest.mark.parametrize('size', [7,64,511,4096])
def test_preview_prefix_warmup_and_partition(size):
    project,sources=project_fixture(); graph=processed_graph()
    full=render_mix(project,sources,graph,MixRenderOptions(FrameRegion(0,8000),4096,('bus',)))
    region=FrameRegion(5,4100)
    opts=MixRenderOptions(region,size,('bus',))
    prepared=PreparedMix(project,sources,graph,opts)
    actual=prepared.render()
    np.testing.assert_array_equal(actual.audio.samples,full.audio.samples[:,5:4100])
    np.testing.assert_array_equal(actual.nodes[0][1].samples,full.nodes[0][1].samples[:,5:4100])
    np.testing.assert_array_equal(prepared.render().audio.samples,actual.audio.samples)
    assert actual.report.warmed_frames==5
    assert actual.report.processed_frames==4100
    assert inspect_mix(project,graph,opts)['source_verified'] is False


def test_preview_preserves_effect_tail():
    project,sources=project_fixture()
    graph=processed_graph()
    actual=render_mix(project,sources,graph,MixRenderOptions(FrameRegion(9,10),8))
    assert actual.audio.samples[0,0] != 0


def test_source_verification_and_render_bounds(monkeypatch):
    import sonumio.audio_core.sample_mix_render as module
    project,sources=project_fixture(); graph=processed_graph()
    opts=MixRenderOptions(FrameRegion(0,8000))
    with pytest.raises(AudioIntegrityError):
        PreparedMix(project,{'one':sources['two'],'two':sources['one']},graph,opts)
    with pytest.raises(SequenceError):
        inspect_mix(project,MixGraph.direct(('first',)),opts)
    with pytest.raises(SequenceError):
        inspect_mix(project,graph,replace(opts,region=FrameRegion(0,8001)))
    with pytest.raises(SequenceError):
        inspect_mix(project,graph,replace(opts,retain_nodes=('master',)))
    with pytest.raises(SequenceError):
        inspect_mix(project,graph,replace(opts,retain_nodes=('missing',)))
    with pytest.raises(SequenceError):
        inspect_mix(project,replace(graph,nodes=(*graph.nodes[:-1],replace(graph.nodes[-1],curve=GainCurve((GainPoint(8000,1),))))),opts)
    monkeypatch.setattr(module,'MAX_MIX_OUTPUT_BYTES',1)
    with pytest.raises(AudioLimitError):
        render_mix(project,sources,graph,opts)
    assert sum(b.audio.frames for b in PreparedMix(project,sources,graph,opts).blocks())==8000


@pytest.mark.parametrize('insert',[GainInsert(.4,GainCurve((GainPoint(0,.5),))),ChannelMatrix(((1,0),(0,1))),
    DelayInsert(11,.2,.3,.4),FIRInsert((.5,.25)),OnePoleFilter(500,'highpass'),PeakCompressor(),StereoBalance(.3)])
def test_effect_json_roundtrip(insert):
    assert parse_insert(json.loads(json.dumps(insert_object(insert))))==insert


def test_recipe_roundtrip():
    recipe=MixRecipe('a'*64,processed_graph(),MixRenderOptions(FrameRegion(20,30),4,('bus',)))
    assert parse_recipe(recipe.encode())==recipe
    assert parse_recipe(recipe.encode()).encode()==recipe.encode()


@pytest.mark.parametrize('raw',[b'{}',b'{"format":"x","format":"x"}',b'{"format":NaN}',b'\xff',b'[]'])
def test_invalid_recipe(raw):
    with pytest.raises(SequenceError):
        parse_recipe(raw)


@pytest.mark.parametrize('raw',[{'kind':'unknown'}, {'kind':'delay','frames':1,'typo':2}, {'kind':'gain','gain':True},
    {'kind':'matrix','rows':[[1],2]}, {'kind':'fir','taps':'not taps'}, {'kind':'compressor','attack_ms':float('nan')}])
def test_invalid_insert_json(raw):
    with pytest.raises(SequenceError):
        parse_insert(raw)
