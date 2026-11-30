from dataclasses import replace
import json

import numpy as np
import pytest

from sonumio.audio_core.errors import AudioIntegrityError, AudioLimitError
from sonumio.audio_core.sample_mix_gain_stage import (FORMAT, GainStagePolicy, LevelSummary, decide_gain,
    dbfs, parse_gain_stage, stage_master_gain)
from sonumio.audio_core.sample_mix_io import parse_recipe
from sonumio.audio_core.sample_mix_render import PreparedMix
from sonumio.audio_core.sample_project_cli import main
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_bundle import create_bundle
from sonumio.audio_core.sample_sequence_preview import FrameRegion
from test_audio_core_sample_mix_archive import fixture


def policy(recipe,**kwargs):
    args={'expected_recipe_sha256':recipe.sha256,'target_dbfs':-12.,'scope':'recipe'}; args.update(kwargs)
    return GainStagePolicy(**args)


def levels(peak,rms):
    return LevelSummary(FrameRegion(0,100),1,peak,rms,dbfs(peak),dbfs(rms),dbfs(peak/rms) if rms else None,0,(rms,))


@pytest.mark.parametrize('kind',['rms','peak'])
def test_gain_stage_target_and_actual_stem_invariance(kind):
    b,r=fixture(); old=r.encode()
    result=stage_master_gain(b,r,policy(r,target_kind=kind,require_target=True))
    assert result.target_met and result.ceiling_verified and not result.full_project_verified
    assert result.recipe.options==r.options and result.recipe.bundle_sha256==r.bundle_sha256
    assert r.encode()==old
    before=PreparedMix(b.project,b.sources,r.graph,r.options).render()
    after=PreparedMix(b.project,b.sources,result.recipe.graph,r.options).render()
    np.testing.assert_allclose(after.audio.samples,before.audio.samples*result.decision.multiplier,rtol=2e-7,atol=1e-9)
    for (_,a),(_,c) in zip(before.nodes,after.nodes): np.testing.assert_array_equal(a.samples,c.samples)
    x=after.audio.samples.astype(np.float64)
    assert result.after.rms==pytest.approx(np.sqrt(np.mean(x*x)))
    assert result.after.sample_peak==np.max(np.abs(x))


def test_peak_ceiling_subordinate_target():
    b,r=fixture(); p=policy(r,target_dbfs=0,ceiling_dbfs=-12)
    a=stage_master_gain(b,r,p)
    assert not a.target_met and a.ceiling_verified
    assert a.decision.limiting_factors==('sample-peak-ceiling',)
    assert a.after.peak_dbfs<=-12 and a.after.peak_dbfs> -12.001
    with pytest.raises(SequenceError,match='cannot be met'):
        stage_master_gain(b,r,replace(p,require_target=True))


def test_fader_range_and_boost_limit():
    _,r=fixture()
    a=decide_gain(levels(.01,.005),3.,policy(r,target_dbfs=-6,max_boost_db=36))
    assert a.proposed_gain==4 and a.limiting_factors==('fader-range',)
    a=decide_gain(levels(.01,.005),.5,policy(r,target_dbfs=-6,max_boost_db=0))
    assert a.proposed_gain==.5 and a.limiting_factors==('max-boost',)


def test_full_scope_measures_outside_preview():
    b,r=fixture(); a=stage_master_gain(b,r,policy(r,scope='full',target_kind='peak'))
    assert a.full_project_verified and a.before.region==FrameRegion(0,8000)
    assert a.recipe.options.region==r.options.region
    assert a.after.peak_dbfs==pytest.approx(-12,abs=.001)


def test_silence_does_not_increase_gain():
    b,r=fixture(); master=r.graph.nodes[-1]; graph=replace(r.graph,nodes=(*r.graph.nodes[:-1],replace(master,mute=True)))
    r=replace(r,graph=graph); a=stage_master_gain(b,r,policy(r))
    assert a.decision.silent and a.recipe==r and a.after.sample_peak==0
    assert a.target_error_db is None and not a.target_met
    with pytest.raises(SequenceError): stage_master_gain(b,r,policy(r,require_target=True))


def test_digest_and_aggregate_work_guard(monkeypatch):
    import sonumio.audio_core.sample_mix_gain_stage as module
    b,r=fixture()
    with pytest.raises(AudioIntegrityError): stage_master_gain(b,r,policy(r,expected_recipe_sha256='0'*64))
    with pytest.raises(AudioIntegrityError): stage_master_gain(b,r,policy(r,expected_result_sha256='0'*64))
    monkeypatch.setattr(module,'MAX_GAIN_STAGE_WORK',1)
    with pytest.raises(AudioLimitError): stage_master_gain(b,r,policy(r))


@pytest.mark.parametrize('field,value',[('target_dbfs',-121),('target_dbfs',True),('ceiling_dbfs',1),('max_boost_db',-1),('scope','auto'),('target_kind','lufs'),('require_target',1)])
def test_invalid_policy(field,value):
    _,r=fixture()
    with pytest.raises(SequenceError): policy(r,**{field:value})


def test_cli_two_pass_gain_stage(tmp_path,capsys):
    b,r=fixture(); p=tmp_path/'p.zip'; recipe=tmp_path/'r.json'; plan=tmp_path/'g.json'; out=tmp_path/'out.json'
    p.write_bytes(create_bundle(b.project,b.sources)); recipe.write_bytes(r.encode())
    raw={'format':FORMAT,'expected_recipe_sha256':r.sha256,'target_dbfs':-12,'target_kind':'peak','scope':'recipe'}
    plan.write_text(json.dumps(raw)); assert parse_gain_stage(plan.read_bytes()).target_kind=='peak'
    args=['mix-gain-stage',str(p),str(recipe),str(plan)]
    assert main(args+['--estimate-only'])==0
    report=json.loads(capsys.readouterr().out); assert report['target_met'] and report['output'] is None
    assert main(args+['--output',str(out)])==0
    assert parse_recipe(out.read_bytes()).sha256==report['recipe_sha256']
    saved=out.read_bytes(); assert main(args+['--output',str(out)])!=0
    assert out.read_bytes()==saved and recipe.read_bytes()==r.encode()
