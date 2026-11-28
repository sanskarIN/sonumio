"""Atomic MIDI cue CLI with SHA-checked plan and privacy-safe inspection."""
import hashlib
import json
import os
from pathlib import Path
import pytest
from sonumio.midi_workstation.midi_cues_cli import main
from sonumio.midi_workstation.midi_cues import CueEdit,CueEditPlan,encode_cue_plan
from sonumio.midi_workstation.midi_event_patch import event_sha
from sonumio.midi_workstation.smf import encode_smf,read_smf
from test_workstation_midi_cues import session,cue_at


def prepare(tmp_path):
    source=tmp_path/'session.mid';target=tmp_path/'with-markers.mid'
    source.write_bytes(encode_smf(session().midi))
    return source,target


def plan(tmp_path,source,*,action='insert',expected_output_sha256=None):
    s=read_smf(source)
    if action=='insert':
        edit=CueEdit('insert',0,1,tick=240,kind='marker',label='Solo')
    elif action=='replace':
        idx,old=cue_at(s,'Intro')
        edit=CueEdit('replace',0,idx,tick=0,kind='marker',label='Opening',
                     expected_event_sha256=event_sha(old))
    elif action=='remove':
        idx,old=cue_at(s,'Chorus')
        edit=CueEdit('remove',0,idx,expected_event_sha256=event_sha(old))
    p=CueEditPlan(s.sha256,(edit,),expected_output_sha256)
    output=tmp_path/'edit.json';output.write_bytes(encode_cue_plan(p))
    return output


def test_inspect_redacts_private_labels(tmp_path,capsys):
    source,out=prepare(tmp_path)
    assert main(['inspect',str(source)])==0
    text=capsys.readouterr().out
    assert 'Chorus' not in text
    assert json.loads(text)['cue_count']==3


def test_explicit_label_disclosure(tmp_path,capsys):
    source,out=prepare(tmp_path)
    assert main(['inspect',str(source),'--include-labels'])==0
    text=capsys.readouterr().out
    assert 'Chorus' in text


def test_paginated_inspection(tmp_path,capsys):
    source,out=prepare(tmp_path)
    assert main(['inspect',str(source),'--first','1','--limit','1'])==0
    data=json.loads(capsys.readouterr().out)
    assert len(data['rows'])==1
    assert data['next']==2


def test_sections_report_source_only(tmp_path,capsys):
    source,out=prepare(tmp_path)
    assert main(['sections',str(source)])==0
    data=json.loads(capsys.readouterr().out)
    assert len(data['segments'])==2
    assert data['segments'][0]['label'] is None
    assert not out.exists()


def test_plan_does_not_write_to_disk(tmp_path,capsys):
    source,target=prepare(tmp_path);p=plan(tmp_path,source)
    assert main(['plan',str(source),'--cue-plan',str(p)])==0
    receipt=json.loads(capsys.readouterr().out)
    assert receipt['output_published'] is False
    assert receipt['receipt']['inserted']==1
    assert not target.exists()


@pytest.mark.parametrize('operation',['insert','replace','remove'])
def test_apply_cue_plan_atomic_and_complete(tmp_path,capsys,operation):
    source,target=prepare(tmp_path);before=source.read_bytes()
    p=plan(tmp_path,source,action=operation)
    assert main(['apply',str(source),'--cue-plan',str(p),'--output',str(target)])==0
    receipt=json.loads(capsys.readouterr().out)
    assert receipt['publication']['output_sha256']==hashlib.sha256(target.read_bytes()).hexdigest()
    assert source.read_bytes()==before


def test_wrong_source_digest_rejected(tmp_path,capsys):
    source,target=prepare(tmp_path);p=plan(tmp_path,source)
    assert main(['apply',str(source),'--source-sha256','0'*64,
                 '--cue-plan',str(p),'--output',str(target)])==2
    assert not target.exists()


def test_wrong_plan_digest_rejected(tmp_path,capsys):
    source,target=prepare(tmp_path);p=plan(tmp_path,source)
    assert main(['apply',str(source),'--cue-plan',str(p),
                 '--cue-plan-sha256','0'*64,'--output',str(target)])==2
    assert not target.exists()


def test_wrong_output_digest_rejected(tmp_path,capsys):
    source,target=prepare(tmp_path);p=plan(tmp_path,source)
    assert main(['apply',str(source),'--cue-plan',str(p),
                 '--output',str(target),'--output-sha256','0'*64])==2
    assert not target.exists()


def test_wrong_expected_result_digest_in_plan_rejected(tmp_path,capsys):
    source,target=prepare(tmp_path);p=plan(tmp_path,source,expected_output_sha256='0'*64)
    assert main(['apply',str(source),'--cue-plan',str(p),'--output',str(target)])==2
    assert not target.exists()


def test_plan_output_cannot_alias_source(tmp_path,capsys):
    source,target=prepare(tmp_path);p=plan(tmp_path,source)
    original=source.read_bytes()
    assert main(['apply',str(source),'--cue-plan',str(p),
                 '--output',str(source),'--overwrite'])==2
    assert source.read_bytes()==original


def test_plan_output_cannot_alias_plan_file(tmp_path,capsys):
    source,target=prepare(tmp_path);p=plan(tmp_path,source)
    original=p.read_bytes()
    assert main(['apply',str(source),'--cue-plan',str(p),
                 '--output',str(p),'--overwrite'])==2
    assert p.read_bytes()==original


def test_existing_target_requires_overwrite(tmp_path,capsys):
    source,target=prepare(tmp_path);p=plan(tmp_path,source)
    target.write_bytes(b'existing')
    assert main(['apply',str(source),'--cue-plan',str(p),'--output',str(target)])==2
    assert target.read_bytes()==b'existing'
    assert main(['apply',str(source),'--cue-plan',str(p),
                 '--output',str(target),'--overwrite'])==0


def test_uncreated_parent_requires_optin(tmp_path,capsys):
    source,target=prepare(tmp_path);p=plan(tmp_path,source)
    child=tmp_path/'sub'/'new.mid'
    assert main(['apply',str(source),'--cue-plan',str(p),'--output',str(child)])==2
    assert not child.parent.exists()
    assert main(['apply',str(source),'--cue-plan',str(p),'--output',str(child),
                 '--create-parent'])==0


def test_hardlink_to_source_rejected(tmp_path,capsys):
    source,target=prepare(tmp_path);p=plan(tmp_path,source)
    try:os.link(source,target)
    except OSError:pytest.skip('Hardlinks unavailable')
    assert main(['apply',str(source),'--cue-plan',str(p),
                 '--output',str(target),'--overwrite'])==2


def test_symlink_to_source_rejected(tmp_path,capsys):
    source,target=prepare(tmp_path);p=plan(tmp_path,source)
    try:target.symlink_to(source)
    except OSError:pytest.skip('Symlinks unavailable')
    assert main(['apply',str(source),'--cue-plan',str(p),
                 '--output',str(target),'--overwrite'])==2


def test_noncanonical_plan_is_rejected(tmp_path,capsys):
    source,target=prepare(tmp_path);p=plan(tmp_path,source)
    p.write_bytes(p.read_bytes()+b'\n')
    assert main(['apply',str(source),'--cue-plan',str(p),'--output',str(target)])==2
    assert not target.exists()


def test_missing_source_is_failure_without_success_receipt(tmp_path,capsys):
    source,target=prepare(tmp_path);p=plan(tmp_path,source)
    source.unlink()
    assert main(['apply',str(source),'--cue-plan',str(p),'--output',str(target)])==2
    assert capsys.readouterr().out==''


def test_repeated_pinned_revision_is_deterministic(tmp_path,capsys):
    source,target=prepare(tmp_path);p=plan(tmp_path,source)
    assert main(['apply',str(source),'--cue-plan',str(p),'--output',str(target)])==0
    raw=target.read_bytes();capsys.readouterr()
    assert main(['apply',str(source),'--cue-plan',str(p),
                 '--output',str(target),'--overwrite'])==0
    assert target.read_bytes()==raw
