from dataclasses import replace
import json
import math

import numpy as np
import pytest

from sonumio.audio_core.errors import AudioIntegrityError, AudioLimitError
from sonumio.audio_core.sample_mix_compare import compare_mix_audio, compare_mix_manifests
from sonumio.audio_core.sample_mix_effects import FIRInsert, GainInsert
from sonumio.audio_core.sample_mix_graph import MixEdge, MixNode
from sonumio.audio_core.sample_mix_render import render_mix
from sonumio.audio_core.sample_project_cli import main
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_bundle import create_bundle
from sonumio.audio_core.sample_sequence_preview import FrameRegion
from test_audio_core_sample_mix_archive import fixture


def test_manifest_distinguishes_insert_types_and_order():
    _,recipe=fixture()
    g=replace(recipe.graph,nodes=(replace(recipe.graph.nodes[0],inserts=(GainInsert(.5),)),*recipe.graph.nodes[1:]))
    changed=replace(recipe,graph=g)
    diff=compare_mix_manifests(recipe,changed)
    assert diff.as_dict()['entity_counts']=={'node':{'added':0,'removed':0,'modified':1}}
    fields=diff.as_dict(details=True)['entities'][0]['fields']
    assert fields[0]['field']=='inserts'
    assert fields[0]['before'][0]['kind']=='delay' and fields[0]['after'][0]['kind']=='gain'
    reordered=replace(recipe,graph=replace(recipe.graph,nodes=recipe.graph.nodes[::-1],edges=recipe.graph.edges[::-1]))
    diff=compare_mix_manifests(recipe,reordered)
    assert not diff.entities
    assert diff.as_dict()['order_changed']==['node','send']
    assert not compare_mix_manifests(recipe,recipe).as_dict()['changed']


def test_manifest_reports_added_removed_routes_and_changed_options():
    _,recipe=fixture()
    g=replace(recipe.graph,nodes=(*recipe.graph.nodes,MixNode('bus')),
              edges=(MixEdge('a','bus'),MixEdge('bus','m'),recipe.graph.edges[1]))
    changed=replace(recipe,graph=g,options=replace(recipe.options,block_frames=7))
    diff=compare_mix_manifests(recipe,changed).as_dict(details=True)
    assert diff['settings_changed']==['block_frames']
    assert diff['entity_counts']['node']['added']==1
    assert diff['entity_counts']['send']=={'added':2,'removed':1,'modified':0}


def test_declaration_reorder_audio_equal():
    bundle,recipe=fixture()
    reordered=replace(recipe,graph=replace(recipe.graph,nodes=recipe.graph.nodes[::-1],edges=recipe.graph.edges[::-1]))
    result=compare_mix_audio(bundle,recipe,reordered,nodes=('a','b'),block_frames=7)
    assert result.manifest.as_dict()['changed']
    assert result.master.samples_equal and all(node.samples_equal for node in result.nodes)
    assert result.master.channels[0].relative_delta_db is None
    assert result.master.channels[0].peak_delta_frame==recipe.options.region.start


def test_streaming_delta_matches_independent_array_math():
    bundle,recipe=fixture()
    region=FrameRegion(1,4100)
    recipe=replace(recipe,options=replace(recipe.options,region=region,block_frames=511))
    graph=replace(recipe.graph,nodes=(*recipe.graph.nodes[:-1],replace(recipe.graph.nodes[-1],gain=.25)))
    after=replace(recipe,graph=graph)
    before_pcm=render_mix(bundle.project,bundle.sources,recipe.graph,recipe.options).audio.samples.astype(np.float64)[0]
    after_pcm=render_mix(bundle.project,bundle.sources,after.graph,after.options).audio.samples.astype(np.float64)[0]
    delta=after_pcm-before_pcm
    first=compare_mix_audio(bundle,recipe,after,nodes=('a','b'),block_frames=71)
    second=compare_mix_audio(bundle,recipe,after,nodes=('a','b'),block_frames=4096)
    assert first.master==second.master and first.nodes==second.nodes
    c=first.master.channels[0]
    assert c.differing_frames==np.count_nonzero(delta)
    assert c.equal_frames+c.differing_frames==len(delta)
    assert c.peak_delta==np.max(np.abs(delta))
    assert c.peak_delta_frame==region.start+np.argmax(np.abs(delta))
    assert c.delta_rms==pytest.approx(np.sqrt(np.mean(delta*delta)))
    assert c.delta_dc_mean==pytest.approx(np.mean(delta))
    assert c.relative_delta_db==pytest.approx(20*math.log10(.5))
    assert c.cosine_similarity==pytest.approx(1)
    assert all(node.samples_equal for node in first.nodes)
    json.dumps(first.as_dict(details=True),allow_nan=False)


def test_null_silence_and_shared_region():
    bundle,recipe=fixture()
    muted=replace(recipe,graph=replace(recipe.graph,nodes=(*recipe.graph.nodes[:-1],replace(recipe.graph.nodes[-1],mute=True))),
                  options=replace(recipe.options,region=FrameRegion(1,12)))
    with pytest.raises(SequenceError,match='explicit shared region'):
        compare_mix_audio(bundle,recipe,muted)
    result=compare_mix_audio(bundle,recipe,muted,region=FrameRegion(1,12))
    assert result.master.channels[0].cosine_similarity is None
    assert result.master.channels[0].relative_delta_db==pytest.approx(0)
    with pytest.raises(SequenceError):
        compare_mix_audio(bundle,recipe,muted,region=FrameRegion(0,12))


def test_comparison_preflight_guards(monkeypatch):
    import sonumio.audio_core.sample_mix_compare as module
    bundle,recipe=fixture()
    with pytest.raises(AudioIntegrityError):
        compare_mix_audio(bundle,recipe,replace(recipe,bundle_sha256='0'*64))
    with pytest.raises(SequenceError):
        compare_mix_audio(bundle,recipe,recipe,nodes=('missing',))
    with pytest.raises(SequenceError):
        compare_mix_audio(bundle,recipe,recipe,nodes=('a','a'))
    monkeypatch.setattr(module,'MAX_COMPARE_WORK',1)
    with pytest.raises(AudioLimitError):
        compare_mix_audio(bundle,recipe,recipe)


def test_cli_compare(tmp_path,capsys):
    bundle,recipe=fixture()
    before=tmp_path/'before.json'; before.write_bytes(recipe.encode())
    after=tmp_path/'after.json'; after.write_bytes(replace(recipe,options=replace(recipe.options,block_frames=7)).encode())
    source=tmp_path/'source.zip'; source.write_bytes(create_bundle(bundle.project,bundle.sources))
    assert main(['mix-compare',str(before),str(after),'--details'])==0
    result=json.loads(capsys.readouterr().out)
    assert result['changed'] and not result['audio_compared']
    assert main(['mix-compare',str(before),str(after),'--bundle',str(source),'--node','a'])==0
    result=json.loads(capsys.readouterr().out)
    assert result['master']['samples_equal'] and result['nodes'][0]['samples_equal']
    assert main(['mix-compare',str(before),str(after),'--region','1','2'])==2
