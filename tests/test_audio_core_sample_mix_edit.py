from dataclasses import replace
from hashlib import sha256
import json

import numpy as np
import pytest

from sonumio.audio_core.errors import AudioIntegrityError
from sonumio.audio_core.sample_mix_edit import apply_mix_edits
from sonumio.audio_core.sample_mix_effects import DelayInsert, FIRInsert, GainInsert
from sonumio.audio_core.sample_mix_graph import MixEdge, MixNode
from sonumio.audio_core.sample_mix_io import parse_recipe
from sonumio.audio_core.sample_mix_render import render_mix
from sonumio.audio_core.sample_project_cli import main
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_bundle import create_bundle, verify_bundle
from test_audio_core_sample_mix_archive import fixture


def transaction(recipe, operations, **kwargs):
    return json.dumps({'format':'sonumio-mix-edit-v1','expected_recipe_sha256':recipe.sha256,
                       'operations':operations,**kwargs}).encode()


def test_route_transaction_inserts_bus_and_renames_node():
    bundle,recipe=fixture()
    original=recipe.encode()
    operations=[{'op':'node-add','node':{'name':'group','gain':.5,'inserts':[{'kind':'gain','gain':2}]}},
                {'op':'send-remove','source':'a','target':'m','tap':'post'},
                {'op':'send-add','edge':{'source':'a','target':'group'}},
                {'op':'send-add','edge':{'source':'group','target':'m'}},
                {'op':'node-rename','name':'a','new_name':'drums'},
                {'op':'node-rename','name':'m','new_name':'master'}]
    result=apply_mix_edits(recipe,transaction(recipe,operations),bundle=bundle)
    assert recipe.encode()==original
    assert result.changed and result.project_checked and result.operation_count==6
    assert result.recipe.graph.master=='master'
    assert result.recipe.options.retain_nodes==('b','drums')
    assert result.recipe.graph.track_names==recipe.graph.track_names
    before=render_mix(bundle.project,bundle.sources,recipe.graph,recipe.options)
    after=render_mix(bundle.project,bundle.sources,result.recipe.graph,result.recipe.options)
    np.testing.assert_array_equal(before.audio.samples,after.audio.samples)
    assert result.recipe.bundle_sha256==recipe.bundle_sha256
    assert result.summary()['audio_rendered'] is False


def test_effect_edit_order_and_automation():
    bundle,recipe=fixture()
    operations=[{'op':'insert-add','node':'a','index':1,'insert':{'kind':'fir','taps':[1,.25]}},
                {'op':'insert-add','node':'a','index':2,'insert':{'kind':'gain','gain':.7}},
                {'op':'insert-move','node':'a','index':2,'destination':0},
                {'op':'insert-replace','node':'a','index':1,'insert':{'kind':'delay','frames':2}},
                {'op':'insert-remove','node':'a','index':2},
                {'op':'node-set','name':'a','mute':True,'gain':.8,'curve':{'points':[{'frame':0,'gain':.5}]}},
                {'op':'send-set','source':'a','target':'m','tap':'post','gain':.2},
                {'op':'options-set','options':{'region':{'start':1,'stop':10},'retain_nodes':['a']}}]
    result=apply_mix_edits(recipe,transaction(recipe,operations),bundle=bundle)
    node=result.recipe.graph.nodes[0]
    assert node.inserts==(GainInsert(.7),DelayInsert(2))
    assert node.mute and node.gain==.8 and node.curve.points[0].gain==.5
    assert result.recipe.graph.edges[0].gain==.2
    assert result.recipe.options.region.frames==9
    assert not np.any(render_mix(bundle.project,bundle.sources,result.recipe.graph,result.recipe.options).audio.samples)
    cleared=apply_mix_edits(result.recipe,transaction(result.recipe,[{'op':'node-set','name':'a','curve':None}]))
    assert cleared.recipe.graph.nodes[0].curve is None


def test_replace_master_and_remove_old_bus():
    bundle,recipe=fixture()
    operations=[{'op':'node-add','node':{'name':'new-master','gain':.5}},
                {'op':'master-set','name':'new-master'},
                {'op':'send-remove','source':'a','target':'m','tap':'post'},
                {'op':'send-remove','source':'b','target':'m','tap':'post'},
                {'op':'send-add','edge':{'source':'a','target':'new-master'}},
                {'op':'send-add','edge':{'source':'b','target':'new-master'}},
                {'op':'node-remove','name':'m'}]
    result=apply_mix_edits(recipe,transaction(recipe,operations),bundle=bundle)
    assert result.recipe.graph.master=='new-master'
    assert len(result.recipe.graph.nodes)==3


@pytest.mark.parametrize('operation',[
    {'op':'unknown'}, {'op':'node-add','node':{'name':'a'}}, {'op':'node-remove','name':'a'},
    {'op':'node-remove','name':'missing'}, {'op':'node-rename','name':'a','new_name':'b'},
    {'op':'node-set','name':'a'}, {'op':'node-set','name':'a','mute':1},
    {'op':'node-set','name':'a','unexpected':1},
    {'op':'insert-add','node':'a','index':3,'insert':{'kind':'gain'}},
    {'op':'insert-remove','node':'b','index':0}, {'op':'insert-move','node':'a','index':0,'destination':1},
    {'op':'send-add','edge':{'source':'a','target':'m'}}, {'op':'send-add','edge':{'source':'a','target':'missing'}},
    {'op':'send-set','source':'a','target':'m','tap':'pre','gain':.5},
    {'op':'send-remove','source':'a','target':'m','tap':'post'},
    {'op':'node-add','node':{'name':'disconnected'}}, {'op':'master-set','name':'a'},
    {'op':'options-set','options':{'region':{'start':1,'stop':2},'retain_nodes':['missing']}},
])
def test_bad_operation_is_atomic(operation):
    bundle,recipe=fixture(); original=recipe.encode()
    with pytest.raises(SequenceError):
        apply_mix_edits(recipe,transaction(recipe,[{'op':'node-set','name':'a','gain':.4},operation]),bundle=bundle)
    assert recipe.encode()==original


def test_checksum_guards_and_preflight():
    bundle,recipe=fixture()
    operations=[{'op':'node-set','name':'a','gain':.6}]
    result=apply_mix_edits(recipe,transaction(recipe,operations))
    assert not result.project_checked
    assert apply_mix_edits(recipe,transaction(recipe,operations,expected_result_sha256=result.recipe.sha256)).recipe==result.recipe
    with pytest.raises(AudioIntegrityError):
        apply_mix_edits(recipe,transaction(recipe,operations,expected_result_sha256='0'*64))
    with pytest.raises(AudioIntegrityError):
        apply_mix_edits(result.recipe,transaction(recipe,operations))
    other=verify_bundle(create_bundle(replace(bundle.project,gain=.3),bundle.sources))
    with pytest.raises(AudioIntegrityError):
        apply_mix_edits(recipe,transaction(recipe,operations),bundle=other)
    with pytest.raises(SequenceError):
        apply_mix_edits(recipe,transaction(recipe,[{'op':'node-set','name':'a','track':'unknown'}]),bundle=bundle)
    with pytest.raises(SequenceError):
        apply_mix_edits(recipe,transaction(recipe,[{'op':'options-set','options':{'region':{'start':0,'stop':8001}}}]),bundle=bundle)
    nochange=apply_mix_edits(recipe,transaction(recipe,[{'op':'node-rename','name':'a','new_name':'a'}]))
    assert not nochange.changed


def test_cli_edit_guard_and_no_publication_on_failure(tmp_path,capsys):
    bundle,recipe=fixture()
    source=tmp_path/'source.zip'; source.write_bytes(create_bundle(bundle.project,bundle.sources))
    original=tmp_path/'recipe.json'; original.write_bytes(recipe.encode())
    script=tmp_path/'edit.json'; script.write_bytes(transaction(recipe,[{'op':'node-set','name':'a','gain':.6}]))
    output=tmp_path/'out.json'
    args=['mix-edit',str(source),str(original),str(script),'--output',str(output)]
    assert main(args+['--expected-output-sha256','0'*64])==2
    assert not output.exists()
    assert main(args)==0
    result=json.loads(capsys.readouterr().out)
    assert result['recipe_sha256']==sha256(output.read_bytes()).hexdigest()
    assert parse_recipe(output.read_bytes()).graph.nodes[0].gain==.6
    assert original.read_bytes()==recipe.encode()
    assert main(args)==2
