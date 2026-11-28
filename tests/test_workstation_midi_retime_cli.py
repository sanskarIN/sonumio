"""File-level exact retime identity, stale pins, and publishing safeguards."""
import json
from hashlib import sha256
from pathlib import Path
import pytest

from sonumio.midi_workstation.midi_retime_cli import main
from sonumio.midi_workstation.midi_retime import RetimePlan,encode_retime_plan
from sonumio.midi_workstation.model import MidiFile,MidiEvent,MidiTrack,TimeDivision
from sonumio.midi_workstation.smf import encode_smf,parse_smf


def original(tmp_path):
    data=encode_smf(MidiFile(0,TimeDivision(480),(
        MidiTrack.from_events((
            MidiEvent.meta(0,0x51,(500000).to_bytes(3,'big')),
            MidiEvent.channel(30,0x9,0,64,110),
            MidiEvent.channel(180,0x8,0,64,0)),end=960),)))
    src=tmp_path/'source.mid';src.write_bytes(data)
    p=RetimePlan(sha256(data).hexdigest(),960)
    f=tmp_path/'retime.json';f.write_bytes(encode_retime_plan(p))
    return src,f,p


def run(args,capsys):
    status=main([str(v) for v in args]);streams=capsys.readouterr()
    return status,json.loads(streams.out) if streams.out else None,streams.err


def test_plan_is_readonly(tmp_path,capsys):
    src,plan,p=original(tmp_path);before=src.read_bytes();existing=set(tmp_path.iterdir())
    rc,report,err=run(['plan',src,'--plan',plan],capsys)
    assert rc==0 and not err
    assert report['receipt']['output_note_count']==1
    assert not report['file_published']
    assert src.read_bytes()==before and existing==set(tmp_path.iterdir())


def test_apply_encodes_new_midi_with_expected_clock(tmp_path,capsys):
    src,plan,p=original(tmp_path);dest=tmp_path/'out.mid'
    rc,report,err=run(['apply',src,'--plan',plan,'--output',dest],capsys)
    assert rc==0 and not err
    assert parse_smf(dest.read_bytes()).midi.division.ppqn==960
    assert report['publication']['output_sha256']==sha256(dest.read_bytes()).hexdigest()
    assert report['receipt']['source_modified'] is False


def test_plan_digest_guard(tmp_path,capsys):
    src,plan,p=original(tmp_path)
    rc,rep,err=run(['plan',src,'--plan',plan,'--plan-sha256','f'*64],capsys)
    assert rc==2 and rep is None and err


def test_source_digest_guard(tmp_path,capsys):
    src,plan,p=original(tmp_path)
    rc,rep,err=run(['plan',src,'--plan',plan,'--source-sha256','f'*64],capsys)
    assert rc==2 and rep is None and err


def test_stale_plan_fails_without_publication(tmp_path,capsys):
    src,plan,p=original(tmp_path)
    bad=RetimePlan('f'*64,960);plan.write_bytes(encode_retime_plan(bad))
    out=tmp_path/'out.mid'
    rc,rep,err=run(['apply',src,'--plan',plan,'--output',out],capsys)
    assert rc==2 and rep is None and not out.exists()


def test_wrong_output_pin_fails_closed(tmp_path,capsys):
    src,plan,p=original(tmp_path);output=tmp_path/'out.mid'
    rc,rep,err=run(['apply',src,'--plan',plan,'--output',output,
                     '--output-sha256','f'*64],capsys)
    assert rc==2 and rep is None and not output.exists()


def test_existing_output_is_not_replaced_by_default(tmp_path,capsys):
    src,plan,p=original(tmp_path);out=tmp_path/'out.mid';out.write_bytes(b'previous')
    rc,rep,err=run(['apply',src,'--plan',plan,'--output',out],capsys)
    assert rc==2 and rep is None and out.read_bytes()==b'previous'


def test_explicit_overwrite_requires_previous_digest(tmp_path,capsys):
    src,plan,p=original(tmp_path);out=tmp_path/'out.mid';out.write_bytes(b'previous')
    rc,_,_=run(['apply',src,'--plan',plan,'--output',out,'--overwrite',
                '--previous-sha256','f'*64],capsys)
    assert rc==2 and out.read_bytes()==b'previous'
    rc,res,_=run(['apply',src,'--plan',plan,'--output',out,'--overwrite',
                 '--previous-sha256',sha256(b'previous').hexdigest()],capsys)
    assert rc==0 and res and out.read_bytes()!=b'previous'


def test_output_path_cannot_be_original_midi(tmp_path,capsys):
    src,plan,p=original(tmp_path);before=src.read_bytes()
    rc,rep,err=run(['apply',src,'--plan',plan,'--output',src,'--overwrite'],capsys)
    assert rc==2 and rep is None and src.read_bytes()==before


def test_output_path_cannot_be_plan(tmp_path,capsys):
    src,plan,p=original(tmp_path);before=plan.read_bytes()
    rc,rep,err=run(['apply',src,'--plan',plan,'--output',plan,'--overwrite'],capsys)
    assert rc==2 and rep is None and plan.read_bytes()==before


def test_source_symlink_is_rejected(tmp_path,capsys):
    src,plan,p=original(tmp_path);link=tmp_path/'alias.mid';link.symlink_to(src)
    assert run(['plan',link,'--plan',plan],capsys)[0]==2


def test_output_symlink_is_rejected(tmp_path,capsys):
    src,plan,p=original(tmp_path);keep=tmp_path/'keep';keep.write_bytes(b'untouched')
    link=tmp_path/'out.mid';link.symlink_to(keep)
    assert run(['apply',src,'--plan',plan,'--output',link,'--overwrite'],capsys)[0]==2
    assert keep.read_bytes()==b'untouched'


def test_existing_target_hardlink_to_source_is_rejected(tmp_path,capsys):
    src,plan,p=original(tmp_path);out=tmp_path/'other.mid';out.hardlink_to(src)
    assert run(['apply',src,'--plan',plan,'--output',out,'--overwrite'],capsys)[0]==2
    assert out.read_bytes()==src.read_bytes()


def test_repeatable_output_across_independent_files(tmp_path,capsys):
    src,plan,p=original(tmp_path);a=tmp_path/'a.mid';b=tmp_path/'b.mid'
    for output in (a,b):
        assert run(['apply',src,'--plan',plan,'--output',output],capsys)[0]==0
    assert a.read_bytes()==b.read_bytes()


def test_parent_must_exist_without_permission(tmp_path,capsys):
    src,plan,p=original(tmp_path);out=tmp_path/'new'/'out.mid'
    assert run(['apply',src,'--plan',plan,'--output',out],capsys)[0]==2
    assert not out.parent.exists()
    assert run(['apply',src,'--plan',plan,'--output',out,'--create-parent'],capsys)[0]==0


def test_bad_plan_format_returns_error_without_writing(tmp_path,capsys):
    src,plan,p=original(tmp_path);plan.write_bytes(b'{"format":"unsafe"}')
    out=tmp_path/'out.mid'
    assert run(['apply',src,'--plan',plan,'--output',out],capsys)[0]==2
    assert not out.exists()
