from dataclasses import replace
import json

import numpy as np
import pytest

from sonumio.audio_core.errors import AudioIntegrityError, AudioLimitError
from sonumio.audio_core.sample_mix_automation import (
    AutomationLane, AutomationScore, AutomationTarget, TickGainCurve, TickGainPoint,
    apply_automation, compile_gain_curve, parse_automation, FORMAT,
)
from sonumio.audio_core.sample_mix_effects import GainInsert
from sonumio.audio_core.sample_mix_io import parse_recipe
from sonumio.audio_core.sample_project_cli import main
from sonumio.audio_core.sample_sequence import SequenceError, TempoMap, TempoPoint
from sonumio.audio_core.sample_sequence_bundle import create_bundle
from sonumio.audio_core.sample_sequence_preview import FrameRegion, GainPoint
from test_audio_core_sample_mix_archive import fixture


def curve(*points, mode='linear', domain='tick'):
    return TickGainCurve(tuple(TickGainPoint(*p) for p in points), mode, domain)


def test_tick_ramp_splits_tempo_boundaries():
    tempo = TempoMap(100, (TempoPoint(0,120000),TempoPoint(100,60000)))
    authored = curve((0,0),(200,2))
    result = compile_gain_curve(authored,tempo,8000,length_ticks=201)
    assert result.curve.points == (GainPoint(0,0),GainPoint(4000,1),GainPoint(12000,2))
    assert result.tempo_knots_added == 1
    np.testing.assert_allclose(result.curve.values(FrameRegion(3999,4002)),[.99975,1,1.000125])
    frames = compile_gain_curve(replace(authored,domain='frame'),tempo,8000,length_ticks=201)
    assert frames.curve.points == (GainPoint(0,0),GainPoint(12000,2))
    assert frames.curve.values(FrameRegion(4000,4001))[0] == pytest.approx(2/3)
    hold = compile_gain_curve(replace(authored,mode='hold'),tempo,8000,length_ticks=201)
    assert hold.tempo_knots_added == 0
    assert hold.curve.values(FrameRegion(11999,12001)).tolist() == [0,2]


def test_endpoint_and_tail():
    tempo = TempoMap(100,(TempoPoint(0,120000),))
    with pytest.raises(SequenceError,match='outside project'):
        compile_gain_curve(curve((0,1),(100,2)),tempo,8000,length_ticks=100)
    assert compile_gain_curve(curve((0,1),(100,2)),tempo,8000,length_ticks=100,tail_frames=1).last_frame == 4000
    with pytest.raises(SequenceError,match='exceeds project'):
        compile_gain_curve(curve((101,1)),tempo,8000,length_ticks=100,tail_frames=1)


def test_quantization_collisions():
    tempo = TempoMap(9600,(TempoPoint(0,400000),))
    with pytest.raises(SequenceError,match='same sample'):
        compile_gain_curve(curve((0,0),(1,1)),tempo,8000,length_ticks=100)
    result = compile_gain_curve(curve((0,0),(1,1)),tempo,8000,length_ticks=100,collision='last')
    assert result.collapsed_points == 1
    assert result.curve.points == (GainPoint(0,1),)
    equal = compile_gain_curve(curve((0,1),(1,1)),tempo,8000,length_ticks=100)
    assert equal.collapsed_points == 1


def test_compiled_point_budget(monkeypatch):
    import sonumio.audio_core.sample_mix_automation as module
    authored = curve((0,0),(200,2))
    tempo = TempoMap(100,(TempoPoint(0,120000),TempoPoint(100,60000)))
    monkeypatch.setattr(module,'MAX_GAIN_POINTS',2)
    with pytest.raises(AudioLimitError):
        compile_gain_curve(authored,tempo,8000,length_ticks=201)


@pytest.mark.parametrize('points', [(),(TickGainPoint(0,1),TickGainPoint(0,2)),(TickGainPoint(3,1),TickGainPoint(1,1)),[]])
def test_invalid_curve(points):
    with pytest.raises(SequenceError):
        TickGainCurve(points)


@pytest.mark.parametrize('kwargs',[dict(kind='bad',node='a'),dict(kind='fader',node='a',tap='post'),dict(kind='insert-gain',node='a'),dict(kind='send',node='a',target='m'),dict(kind='send',node='a',target='m',tap='post',insert_index=0)])
def test_invalid_target(kwargs):
    with pytest.raises(SequenceError):
        AutomationTarget(**kwargs)


def test_apply_all_target_types_and_clear():
    bundle,recipe = fixture()
    a,b,m = recipe.graph.nodes
    recipe = replace(recipe,graph=replace(recipe.graph,nodes=(replace(a,inserts=(GainInsert(.5),)),b,m)))
    original = recipe.encode()
    lanes = (AutomationLane(AutomationTarget('fader','a'),curve((0,1),(480,.5))),
             AutomationLane(AutomationTarget('insert-gain','a',0),curve((0,.25))),
             AutomationLane(AutomationTarget('send','a',target='m',tap='post'),curve((0,0),(480,1))))
    score=AutomationScore(recipe.sha256,lanes)
    result=apply_automation(bundle,recipe,score)
    assert result.recipe.graph.nodes[0].curve.points[-1] == GainPoint(4000,.5)
    assert result.recipe.graph.nodes[0].inserts[0].curve.points == (GainPoint(0,.25),)
    assert result.recipe.graph.edges[0].curve.points[-1] == GainPoint(4000,1)
    assert result.as_dict()['changed']
    assert recipe.encode() == original
    assert parse_recipe(result.recipe.encode()) == result.recipe
    assert apply_automation(bundle,recipe,replace(score,expected_result_sha256=result.recipe.sha256)).recipe == result.recipe
    with pytest.raises(AudioIntegrityError,match='result digest'):
        apply_automation(bundle,recipe,replace(score,expected_result_sha256='0'*64))
    clear = AutomationScore(result.recipe.sha256,tuple(replace(lane,curve=None) for lane in lanes))
    assert apply_automation(bundle,result.recipe,clear).recipe == recipe


@pytest.mark.parametrize('target',[AutomationTarget('fader','missing'),AutomationTarget('insert-gain','a',0),AutomationTarget('send','a',target='m',tap='pre')])
def test_invalid_graph_target(target):
    bundle,recipe = fixture()
    with pytest.raises(SequenceError):
        apply_automation(bundle,recipe,AutomationScore(recipe.sha256,(AutomationLane(target,curve((0,1))),)))


def test_checksum_and_duplicate_guards():
    bundle,recipe=fixture()
    lane=AutomationLane(AutomationTarget('fader','a'),curve((0,1)))
    with pytest.raises(SequenceError,match='duplicate'):
        AutomationScore(recipe.sha256,(lane,lane))
    with pytest.raises(AudioIntegrityError):
        apply_automation(bundle,recipe,AutomationScore('0'*64,(lane,)))
    with pytest.raises(AudioIntegrityError):
        apply_automation(bundle,replace(recipe,bundle_sha256='0'*64),AutomationScore(recipe.sha256,(lane,)))


def score_json(recipe):
    return {'format':FORMAT,'expected_recipe_sha256':recipe.sha256,
            'meter':[{'bar':1,'numerator':4,'denominator':4}],
            'lanes':[{'target':{'kind':'fader','node':'a'},'curve':{'points':[{'tick':0,'gain':1},{'position':{'bar':1,'beat':2},'gain':.5}]}}]}


def test_meter_score_parse():
    bundle,recipe=fixture()
    score=parse_automation(json.dumps(score_json(recipe)).encode(),ppq=480)
    assert score.lanes[0].curve.points == (TickGainPoint(0,1),TickGainPoint(480,.5))
    assert apply_automation(bundle,recipe,score).recipe.graph.nodes[0].curve.points[-1] == GainPoint(4000,.5)


@pytest.mark.parametrize('edit',[lambda s:s.pop('meter'),lambda s:s.update(format='unknown'),lambda s:s.update(extra=1),lambda s:s['lanes'][0]['curve']['points'][0].update(position={'bar':1}),lambda s:s['lanes'][0]['curve']['points'][1].update(position={'bar':1,'beat':7}),lambda s:s['lanes'][0]['curve']['points'][0].pop('tick')])
def test_invalid_score(edit):
    _,recipe=fixture(); raw=score_json(recipe); edit(raw)
    with pytest.raises(SequenceError):
        parse_automation(json.dumps(raw).encode(),ppq=480)


def test_cli_atomic(tmp_path,capsys):
    bundle,recipe=fixture()
    p=tmp_path/'project.zip'; p.write_bytes(create_bundle(bundle.project,bundle.sources))
    r=tmp_path/'recipe.json'; r.write_bytes(recipe.encode())
    s=tmp_path/'score.json'; s.write_text(json.dumps(score_json(recipe)))
    o=tmp_path/'out.json'
    args=['mix-automate',str(p),str(r),str(s),'--output',str(o)]
    assert main(args)==0
    assert json.loads(capsys.readouterr().out)['changed']
    assert parse_recipe(o.read_bytes()).graph.nodes[0].curve.points[-1] == GainPoint(4000,.5)
    before=o.read_bytes()
    assert main(args)!=0
    assert o.read_bytes()==before
    assert r.read_bytes()==recipe.encode()
