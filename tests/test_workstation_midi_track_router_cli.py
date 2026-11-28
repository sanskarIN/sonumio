"""End-to-end MIDI format router publication and source-preservation tests."""
from hashlib import sha256
import json
from pathlib import Path
import pytest
from sonumio.midi_workstation.midi_track_router_cli import main
from sonumio.midi_workstation.midi_track_router import TrackRoutePlan,encode_track_route_plan
from sonumio.midi_workstation.model import MidiFile,MidiTrack,MidiEvent,TimeDivision
from sonumio.midi_workstation.smf import encode_smf,parse_smf


def material(tmp_path):
    source=tmp_path/'source.mid'
    tracks=(MidiTrack.from_events((MidiEvent.meta(0,0x58,b'\x04\x02\x18\x08'),
       MidiEvent.channel(100,0x9,0,60,100),MidiEvent.channel(200,0x8,0,60,0),
       MidiEvent.channel(300,0x9,2,67,100),MidiEvent.channel(500,0x8,2,67,0)),end=960),)
    raw=encode_smf(MidiFile(0,TimeDivision(480),tracks))
    source.write_bytes(raw)
    plan=tmp_path/'plan.json'
    plan.write_bytes(encode_track_route_plan(TrackRoutePlan(sha256(raw).hexdigest(),
                                          'split_format0')))
    return source,plan


def run(args,capsys):
    code=main([str(x) for x in args]);data=capsys.readouterr()
    return code,json.loads(data.out) if data.out else None,data.err


def test_plan_does_not_publish_or_modify_source(tmp_path,capsys):
    src,plan=material(tmp_path);before={f:f.read_bytes() for f in (src,plan)}
    code,report,error=run(['plan',src,'--route-plan',plan],capsys)
    assert code==0 and not error
    assert report['receipt']['resulting_tracks']==3
    assert report['file_published'] is False
    assert before=={f:f.read_bytes() for f in (src,plan)}


def test_apply_outputs_verified_format_one(tmp_path,capsys):
    src,plan=material(tmp_path);out=tmp_path/'result.mid'
    code,report,error=run(['apply',src,'--route-plan',plan,'--output',out],capsys)
    assert code==0 and not error
    assert parse_smf(out.read_bytes()).midi.format==1
    assert report['publication']['output_sha256']==sha256(out.read_bytes()).hexdigest()
    assert not report['receipt']['sysex_executed']


def test_repeatable_two_independent_outputs(tmp_path,capsys):
    src,plan=material(tmp_path)
    a=tmp_path/'a.mid';b=tmp_path/'b.mid'
    for out in (a,b):
        assert run(['apply',src,'--route-plan',plan,'--output',out],capsys)[0]==0
    assert a.read_bytes()==b.read_bytes()


def test_source_digest_guard(tmp_path,capsys):
    src,plan=material(tmp_path)
    assert run(['plan',src,'--route-plan',plan,'--source-sha256','f'*64],capsys)[0]==2


def test_plan_digest_guard(tmp_path,capsys):
    src,plan=material(tmp_path)
    assert run(['plan',src,'--route-plan',plan,'--plan-sha256','f'*64],capsys)[0]==2


def test_stale_plan_rejected_without_file(tmp_path,capsys):
    src,plan=material(tmp_path)
    plan.write_bytes(encode_track_route_plan(TrackRoutePlan('f'*64,'split_format0')))
    out=tmp_path/'out.mid'
    assert run(['apply',src,'--route-plan',plan,'--output',out],capsys)[0]==2
    assert not out.exists()


def test_wrong_generated_digest_prevents_writes(tmp_path,capsys):
    src,plan=material(tmp_path);out=tmp_path/'out.mid'
    assert run(['apply',src,'--route-plan',plan,'--output',out,
                '--output-sha256','f'*64],capsys)[0]==2
    assert not out.exists()


def test_existing_output_not_overwritten_by_default(tmp_path,capsys):
    src,plan=material(tmp_path);out=tmp_path/'out.mid';out.write_bytes(b'keep')
    assert run(['apply',src,'--route-plan',plan,'--output',out],capsys)[0]==2
    assert out.read_bytes()==b'keep'


def test_explicit_overwrite_with_previous_digest(tmp_path,capsys):
    src,plan=material(tmp_path);out=tmp_path/'out.mid';out.write_bytes(b'keep')
    assert run(['apply',src,'--route-plan',plan,'--output',out,'--overwrite',
                '--previous-sha256','f'*64],capsys)[0]==2
    assert out.read_bytes()==b'keep'
    assert run(['apply',src,'--route-plan',plan,'--output',out,'--overwrite',
                '--previous-sha256',sha256(b'keep').hexdigest()],capsys)[0]==0


def test_source_output_alias_rejected(tmp_path,capsys):
    src,plan=material(tmp_path);before=src.read_bytes()
    assert run(['apply',src,'--route-plan',plan,'--output',src,'--overwrite'],capsys)[0]==2
    assert src.read_bytes()==before


def test_plan_output_alias_rejected(tmp_path,capsys):
    src,plan=material(tmp_path);before=plan.read_bytes()
    assert run(['apply',src,'--route-plan',plan,'--output',plan,'--overwrite'],capsys)[0]==2
    assert plan.read_bytes()==before


def test_output_symlink_rejected(tmp_path,capsys):
    src,plan=material(tmp_path);keep=tmp_path/'keep';keep.write_bytes(b'keep')
    out=tmp_path/'out.mid';out.symlink_to(keep)
    assert run(['apply',src,'--route-plan',plan,'--output',out,'--overwrite'],capsys)[0]==2
    assert keep.read_bytes()==b'keep'


def test_output_hardlink_alias_rejected(tmp_path,capsys):
    src,plan=material(tmp_path);out=tmp_path/'other.mid';out.hardlink_to(src)
    assert run(['apply',src,'--route-plan',plan,'--output',out,'--overwrite'],capsys)[0]==2
    assert out.read_bytes()==src.read_bytes()


def test_source_symlink_rejected(tmp_path,capsys):
    src,plan=material(tmp_path);alias=tmp_path/'link.mid';alias.symlink_to(src)
    assert run(['plan',alias,'--route-plan',plan],capsys)[0]==2


def test_bad_format_plan_rejected(tmp_path,capsys):
    src,plan=material(tmp_path);plan.write_bytes(b'{"remote":"plugins"}')
    assert run(['plan',src,'--route-plan',plan],capsys)[0]==2
