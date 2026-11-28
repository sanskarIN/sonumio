"""Filesystem, digest and CLI tests of automatic semantic patch generation."""
import hashlib
import json
from pathlib import Path
import os
import pytest
from sonumio.midi_workstation.midi_semantic_diff_cli import main
from sonumio.midi_workstation.model import MidiEvent,MidiFile,MidiTrack,TimeDivision
from sonumio.midi_workstation.smf import encode_smf


def example(velocity=100, pitch=60, *, program=0):
    return encode_smf(MidiFile(0,TimeDivision(480),(
        MidiTrack.from_events((
            MidiEvent.channel(0,0xc,0,program),
            MidiEvent.channel(60,0x9,0,pitch,velocity),
            MidiEvent.channel(180,0x8,0,pitch,0),
        ),end=480),)))


def inputs(tmp_path,*,v=83):
    a=tmp_path/'old.mid';b=tmp_path/'new.mid'
    a.write_bytes(example());b.write_bytes(example(v))
    return a,b


def call(tmp_path,capsys,options=None,*,v=83):
    a,b=inputs(tmp_path,v=v);out=tmp_path/'patch.json'
    args=[str(a),str(b)]
    assert main(['inspect',*args])==0
    report=json.loads(capsys.readouterr().out)
    assert report['file_published'] is False
    assert not out.exists()
    args=['create',*args,'--output',str(out),*(options or [])]
    return a,b,out,args,report


def test_create_then_verify(tmp_path,capsys):
    a,b,out,args,_=call(tmp_path,capsys)
    assert main(args)==0
    result=json.loads(capsys.readouterr().out)
    assert result['publication']['output_sha256']==hashlib.sha256(out.read_bytes()).hexdigest()
    assert main(['verify',str(a),str(b),'--patch',str(out)])==0
    assert json.loads(capsys.readouterr().out)['byte_identical_target'] is True
    assert a.read_bytes()==example()


def test_repeat_output_is_deterministic(tmp_path,capsys):
    a,b,out,args,_=call(tmp_path,capsys)
    assert main(args)==0;capsys.readouterr()
    first=out.read_bytes()
    assert main(args)==2;capsys.readouterr()
    assert out.read_bytes()==first
    assert main(args+['--overwrite'])==0;capsys.readouterr()
    assert out.read_bytes()==first


def test_source_digest_guard(tmp_path,capsys):
    a,b,out,args,_=call(tmp_path,capsys)
    assert main(args+['--source-sha256','0'*64])==2
    assert not out.exists()


def test_target_digest_guard(tmp_path,capsys):
    a,b,out,args,_=call(tmp_path,capsys)
    assert main(args+['--target-sha256','0'*64])==2
    assert not out.exists()


def test_output_digest_guard(tmp_path,capsys):
    a,b,out,args,_=call(tmp_path,capsys)
    assert main(args+['--output-sha256','0'*64])==2
    assert not out.exists()


def test_verify_patch_digest_guard(tmp_path,capsys):
    a,b,out,args,_=call(tmp_path,capsys)
    assert main(args)==0;capsys.readouterr()
    assert main(['verify',str(a),str(b),'--patch',str(out),'--patch-sha256','0'*64])==2


def test_stale_target_fails_verification(tmp_path,capsys):
    a,b,out,args,_=call(tmp_path,capsys)
    assert main(args)==0;capsys.readouterr()
    b.write_bytes(example(88))
    assert main(['verify',str(a),str(b),'--patch',str(out)])==2


def test_unexpected_source_change_fails_verification(tmp_path,capsys):
    a,b,out,args,_=call(tmp_path,capsys)
    assert main(args)==0;capsys.readouterr()
    a.write_bytes(example(75))
    assert main(['verify',str(a),str(b),'--patch',str(out)])==2


def test_source_destination_alias_rejected(tmp_path,capsys):
    a,b,out,args,_=call(tmp_path,capsys)
    assert main(args[:-1]+[str(a)])==2
    assert a.read_bytes()==example()


def test_target_destination_alias_rejected(tmp_path,capsys):
    a,b,out,args,_=call(tmp_path,capsys)
    assert main(args[:-1]+[str(b)])==2
    assert b.read_bytes()==example(83)


def test_noncanonical_patch_rejected(tmp_path,capsys):
    a,b,out,args,_=call(tmp_path,capsys)
    assert main(args)==0;capsys.readouterr()
    out.write_bytes(out.read_bytes()+b'\n')
    assert main(['verify',str(a),str(b),'--patch',str(out)])==2


def test_program_change_needs_explicit_policy(tmp_path,capsys):
    a,b,out,args,_=call(tmp_path,capsys)
    b.write_bytes(example(program=40))
    assert main(args)==2;capsys.readouterr()
    assert main(args+['--allow-stateful-controller-edits'])==0


def test_unsupported_ppqn_rejected(tmp_path,capsys):
    a,b,out,args,_=call(tmp_path,capsys)
    different=MidiFile(0,TimeDivision(960),(
        MidiTrack.from_events((MidiEvent.channel(100,0x9,0,60,90),
                               MidiEvent.channel(200,0x8,0,60,0)),end=960),))
    b.write_bytes(encode_smf(different))
    assert main(args)==2
    assert not out.exists()


def test_no_parent_creation_by_default(tmp_path,capsys):
    a,b,out,args,_=call(tmp_path,capsys)
    destination=tmp_path/'not-created'/'patch.json'
    assert main(args[:-1]+[str(destination)])==2
    assert not destination.parent.exists()
    assert main(args[:-1]+[str(destination),'--create-parent'])==0
    assert destination.exists()


def test_outputs_are_json_receipts(tmp_path,capsys):
    a,b,out,args,report=call(tmp_path,capsys)
    assert report['report']['changed_tracks']==[0]
    assert main(args)==0
    receipt=json.loads(capsys.readouterr().out)
    assert receipt['report']['added_events']==0
    assert receipt['report']['removed_events']==0
    assert receipt['report']['replaced_events']==1


def test_output_extension_rejected(tmp_path,capsys):
    a,b,out,args,_=call(tmp_path,capsys)
    assert main(args[:-1]+[str(tmp_path/'bad.mid')])==2


def test_invalid_maximum_operations_fails_before_publication(tmp_path,capsys):
    a,b,out,args,_=call(tmp_path,capsys)
    assert main(args+['--maximum-operations','0'])==2
    assert not out.exists()


def test_symlink_destination_rejected(tmp_path,capsys):
    a,b,out,args,_=call(tmp_path,capsys)
    original=tmp_path/'sentinel';original.write_bytes(b'safe')
    try:out.symlink_to(original)
    except OSError:pytest.skip('symlinks unavailable')
    assert main(args+['--overwrite'])==2
    assert original.read_bytes()==b'safe'


def test_hardlink_to_source_rejected(tmp_path,capsys):
    a,b,out,args,_=call(tmp_path,capsys)
    try:os.link(a,out)
    except OSError:pytest.skip('hardlinks unavailable')
    assert main(args+['--overwrite'])==2
    assert a.read_bytes()==example()


def test_file_inputs_immutable_on_errors(tmp_path,capsys):
    a,b,out,args,_=call(tmp_path,capsys)
    before_a=a.read_bytes();before_b=b.read_bytes()
    assert main(args+['--target-sha256','0'*64])==2
    assert before_a==a.read_bytes() and before_b==b.read_bytes()
    assert not out.exists()
