from dataclasses import replace
import json

import numpy as np
import pytest

from sonumio.audio_core.sample_mix_archive import read_mix_archive
from sonumio.audio_core.sample_mix_freeze import read_freeze
from sonumio.audio_core.sample_mix_io import parse_recipe
from sonumio.audio_core.sample_mix_presets import (parse_preset, parse_preset_bank,
                                                   PresetApplication, PresetPlacement)
from sonumio.audio_core.sample_mix_quality import MixQualityPolicy, QualityRule, StreamLimits
from sonumio.audio_core.sample_mix_thaw import ThawPlan, ThawTrack
from sonumio.audio_core.sample_project_cli import main
from sonumio.audio_core.sample_sequence_bundle import create_bundle, read_bundle
from test_audio_core_sample_mix_archive import fixture


def files(tmp):
    b,r=fixture()
    source=tmp/'source.zip'; source.write_bytes(create_bundle(b.project,b.sources))
    recipe=tmp/'recipe.json'; recipe.write_bytes(r.encode())
    return b,r,source,recipe


def test_preset_capture_bank_apply_workflow(tmp_path,capsys):
    b,r,source,recipe=files(tmp_path)
    preset=tmp_path/'preset.json'
    assert main(['mix-preset-capture',str(source),str(recipe),'a','delay','--include-fader','--output',str(preset)])==0
    result=json.loads(capsys.readouterr().out)
    p=parse_preset(preset.read_bytes());assert result['sha256']==p.sha256
    bankfile=tmp_path/'bank.json'
    assert main(['mix-preset-bank',str(preset),'--output',str(bankfile)])==0
    bank=parse_preset_bank(bankfile.read_bytes());assert bank.presets==(p,)
    application=tmp_path/'application.json';application.write_bytes(PresetApplication(r.sha256,bank.sha256,(PresetPlacement('b','delay'),)).encode())
    output=tmp_path/'new-recipe.json'
    assert main(['mix-preset-apply',str(source),str(recipe),str(bankfile),str(application),'--output',str(output)])==0
    new=parse_recipe(output.read_bytes());assert new.graph.nodes[1].inserts==p.inserts
    assert recipe.read_bytes()==r.encode()


def test_freeze_thaw_workflow(tmp_path,capsys):
    b,r,source,recipe=files(tmp_path)
    args=['mix-freeze',str(source),str(recipe),'--select','full=@master','--select','bus=a']
    assert main([*args,'--estimate-only'])==0
    assert json.loads(capsys.readouterr().out)['render_verified'] is False
    freeze=tmp_path/'freeze.zip'
    assert main([*args,'--output',str(freeze)])==0
    capsys.readouterr()
    assert main(['mix-freeze-verify',str(freeze),'--project',str(source)])==0
    assert json.loads(capsys.readouterr().out)['render_replay_verified'] is True
    f=read_freeze(freeze);plan=tmp_path/'thaw.json'
    plan.write_bytes(ThawPlan(f.archive_sha256,(ThawTrack('full','master'),)).encode())
    assert main(['mix-thaw',str(freeze),str(plan),'--estimate-only'])==0
    assert json.loads(capsys.readouterr().out)['output_frames']==13
    project=tmp_path/'editable.zip'
    assert main(['mix-thaw',str(freeze),str(plan),'--output',str(project)])==0
    assert json.loads(capsys.readouterr().out)['playback_verified']
    np.testing.assert_array_equal(read_bundle(project).render().audio.samples,f.sources['full'].samples)


def test_quality_policy_cli_and_checked_export(tmp_path,capsys):
    b,r,source,recipe=files(tmp_path)
    policy=MixQualityPolicy(b.archive_sha256,r.sha256,4,(QualityRule(),))
    plan=tmp_path/'policy.json';plan.write_bytes(policy.encode())
    assert main(['mix-quality',str(source),str(recipe),str(plan),'--include-bins'])==0
    result=json.loads(capsys.readouterr().out);assert result['passed'];assert len(result['streams'][0]['waveform']['bins'])==4
    output=tmp_path/'delivery.zip';args=['mix-checked-export',str(source),str(recipe),str(plan),'--output',str(output)]
    assert main(args)==0
    report=json.loads(capsys.readouterr().out);assert report['quality']['passed']
    assert read_mix_archive(output,replay_bundle=b).replay_verified
    plan.write_bytes(replace(policy,rules=(QualityRule(None,StreamLimits(maximum_peak=0)),)).encode())
    old=output.read_bytes()
    assert main([*args,'--overwrite'])==2
    assert output.read_bytes()==old
    assert 'quality gate failed' in capsys.readouterr().err


@pytest.mark.parametrize('selection',['name','a=b=c','name=','name=missing'])
def test_freeze_cli_selection_rejected(tmp_path,selection):
    _,_,source,recipe=files(tmp_path)
    target=tmp_path/'freeze.zip'
    assert main(['mix-freeze',str(source),str(recipe),'--select',selection,'--output',str(target)])==2
    assert not target.exists()


def test_output_cannot_alias_input(tmp_path):
    _,_,source,recipe=files(tmp_path)
    old=recipe.read_bytes()
    assert main(['mix-preset-capture',str(source),str(recipe),'a','delay','--output',str(recipe),'--overwrite'])==2
    assert recipe.read_bytes()==old


def test_bank_edit_and_guarded_output(tmp_path,capsys):
    from sonumio.audio_core.sample_mix_preset_edit import BankOperation, BankEdit
    from sonumio.audio_core.sample_mix_presets import MixPreset, PresetBank
    p=MixPreset('one',8000,1,()); donor=MixPreset('two',8000,1,())
    b,d=PresetBank((p,)),PresetBank((donor,))
    bankfile=tmp_path/'bank.json';bankfile.write_bytes(b.encode())
    donorfile=tmp_path/'donor.json';donorfile.write_bytes(d.encode())
    tx=BankEdit(b.sha256,(BankOperation('import','copy',donor_name='two',donor_sha256=donor.sha256),),d.sha256)
    transaction=tmp_path/'tx.json';transaction.write_bytes(tx.encode())
    output=tmp_path/'new-bank.json'
    args=['mix-preset-bank-edit',str(bankfile),str(transaction),'--donor',str(donorfile),'--output',str(output)]
    assert main([*args,'--expected-output-sha256','0'*64])==2
    assert not output.exists()
    assert main(args)==0
    report=json.loads(capsys.readouterr().out)
    assert report['operation_count']==1
    assert parse_preset_bank(output.read_bytes()).presets==(p,replace(donor,name='copy'))
    assert bankfile.read_bytes()==b.encode()


def test_freeze_compare_cli_digest_binding(tmp_path,capsys):
    from sonumio.audio_core.sample_mix_freeze import FreezeSelection, create_freeze
    from sonumio.audio_core.sample_mix_freeze_compare import FrozenPair, FreezeComparePlan
    from hashlib import sha256
    b,r,_,_=files(tmp_path)
    data=create_freeze(b,r,(FreezeSelection('main'),))
    first=tmp_path/'first.zip';first.write_bytes(data)
    second=tmp_path/'second.zip';second.write_bytes(data)
    digest=sha256(data).hexdigest()
    plan=FreezeComparePlan(digest,digest,(FrozenPair('pair','main','main'),))
    planfile=tmp_path/'compare.json';planfile.write_bytes(plan.encode())
    args=['mix-freeze-compare',str(first),str(second),str(planfile),'--packet-frames','3']
    assert main(args)==0
    result=json.loads(capsys.readouterr().out)
    assert result['passed'] and result['pairs'][0]['bytes_equal']
    planfile.write_bytes(replace(plan,after_sha256='0'*64).encode())
    assert main(args)==2
    assert 'digest mismatch' in capsys.readouterr().err
