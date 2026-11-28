"""Atomic transaction CLI source and destination integrity checks."""
import json
from hashlib import sha256
import pytest
from sonumio.midi_workstation.midi_transaction_cli import main
from sonumio.midi_workstation.midi_transaction import (
    MidiTransactionPlan, TransactionStep, encode_transaction_plan,
)
from sonumio.midi_workstation.midi_conductor import (
    ConductorEditPlan,ConductorOperation,encode_conductor_plan,
)
from sonumio.midi_workstation.model import MidiEvent,MidiFile,MidiTrack,TimeDivision
from sonumio.midi_workstation.smf import encode_smf


def fixtures(tmp_path):
    src=tmp_path/'old.mid'
    src.write_bytes(encode_smf(MidiFile(0,TimeDivision(480),(
       MidiTrack.from_events((
         MidiEvent.meta(0,0x51,(500000).to_bytes(3,'big')),
         MidiEvent.channel(120,0x9,0,60,100),
         MidiEvent.channel(240,0x8,0,60,0),
       ),end=960),))))
    digest=sha256(src.read_bytes()).hexdigest()
    step=TransactionStep('tempo','conductor',digest,
        encode_conductor_plan(ConductorEditPlan(digest,0,(
           ConductorOperation(0,'tempo','set',tempo_us_per_quarter=300000),))))
    transaction=tmp_path/'transaction.json'
    transaction.write_bytes(encode_transaction_plan(MidiTransactionPlan(digest,(step,))))
    return src,transaction


def test_preflight_dry_run_reports_final_hash(tmp_path,capsys):
    src,plan=fixtures(tmp_path)
    assert main(['plan',str(src),'--transaction',str(plan)])==0
    value=json.loads(capsys.readouterr().out)
    assert value['file_published'] is False
    assert value['receipt']['stages'][0]['kind']=='conductor'
    assert not (tmp_path/'result.mid').exists()


def test_apply_produces_one_verified_midi(tmp_path,capsys):
    src,plan=fixtures(tmp_path)
    orig=src.read_bytes()
    target=tmp_path/'result.mid'
    args=['apply',str(src),'--transaction',str(plan),'--output',str(target)]
    assert main(args)==0
    obj=json.loads(capsys.readouterr().out)
    assert target.exists()
    assert obj['publication']['output_sha256']==sha256(target.read_bytes()).hexdigest()
    assert src.read_bytes()==orig
    assert main(args)==2


def test_wrong_input_pin_refuses_publication(tmp_path,capsys):
    src,plan=fixtures(tmp_path)
    target=tmp_path/'result.mid'
    assert main(['apply',str(src),'--transaction',str(plan),
                 '--source-sha256','f'*64,'--output',str(target)])==2
    assert not target.exists()


def test_wrong_transaction_pin_refuses_publication(tmp_path,capsys):
    src,plan=fixtures(tmp_path)
    target=tmp_path/'result.mid'
    assert main(['apply',str(src),'--transaction',str(plan),
                 '--transaction-sha256','a'*64,'--output',str(target)])==2
    assert not target.exists()


def test_wrong_output_sha_refuses_publication(tmp_path,capsys):
    src,plan=fixtures(tmp_path)
    target=tmp_path/'result.mid'
    assert main(['apply',str(src),'--transaction',str(plan),
                 '--output-sha256','0'*64,'--output',str(target)])==2
    assert not target.exists()


def test_result_does_not_alias_transaction_recipe(tmp_path,capsys):
    src,plan=fixtures(tmp_path)
    old=plan.read_bytes()
    assert main(['apply',str(src),'--transaction',str(plan),
                 '--overwrite','--output',str(plan)])==2
    assert plan.read_bytes()==old


def test_result_does_not_alias_original_source(tmp_path,capsys):
    src,plan=fixtures(tmp_path)
    old=src.read_bytes()
    assert main(['apply',str(src),'--transaction',str(plan),
                 '--overwrite','--output',str(src)])==2
    assert src.read_bytes()==old


def test_reject_missing_parent_then_create_when_allowed(tmp_path,capsys):
    src,plan=fixtures(tmp_path)
    result=tmp_path/'revisions'/'result.mid'
    args=['apply',str(src),'--transaction',str(plan),'--output',str(result)]
    assert main(args)==2
    assert main(args+['--create-parent'])==0
    assert result.exists()


def test_guard_existing_file_digest_on_overwrite(tmp_path,capsys):
    src,plan=fixtures(tmp_path)
    result=tmp_path/'result.mid'
    args=['apply',str(src),'--transaction',str(plan),'--output',str(result)]
    assert main(args)==0
    previous=result.read_bytes()
    assert main(args+['--overwrite','--previous-sha256','f'*64])==2
    assert result.read_bytes()==previous
    assert main(args+['--overwrite',
                     '--previous-sha256',sha256(previous).hexdigest()])==0


def test_renamed_invalid_plan_fails_before_write(tmp_path,capsys):
    src,plan=fixtures(tmp_path)
    plan.write_bytes(b'{"protocol":"malicious"}')
    dest=tmp_path/'r.mid'
    assert main(['apply',str(src),'--transaction',str(plan),'--output',str(dest)])==2
    assert not dest.exists()


def test_symlink_output_rejected(tmp_path,capsys):
    src,plan=fixtures(tmp_path)
    target=tmp_path/'out.mid'
    try:target.symlink_to(src)
    except (OSError,NotImplementedError):pytest.skip('Symlink unsupported')
    assert main(['apply',str(src),'--transaction',str(plan),
                 '--output',str(target),'--overwrite'])==2
    assert src.read_bytes()


def test_output_extension_must_be_mid(tmp_path,capsys):
    src,plan=fixtures(tmp_path)
    dest=tmp_path/'result.pdf'
    assert main(['apply',str(src),'--transaction',str(plan),'--output',str(dest)])==2
    assert not dest.exists()
