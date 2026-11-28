"""Threeway revision CLI needs exact source content and atomic publication."""
import hashlib
import json
import os
import pytest
from sonumio.midi_workstation.midi_threeway_cli import main
from sonumio.midi_workstation.smf import encode_smf,parse_smf
from test_workstation_midi_threeway import midi


def inputs(tmp_path,*,left=70,right=80):
    b=tmp_path/'base.mid';l=tmp_path/'left.mid';r=tmp_path/'right.mid'
    out=tmp_path/'merged.mid'
    b.write_bytes(encode_smf(midi().midi))
    l.write_bytes(encode_smf(midi(first=left).midi))
    r.write_bytes(encode_smf(midi(second=right).midi))
    return b,l,r,out


def args(b,l,r):return [str(b),str(l),str(r)]


def test_inspect_does_not_publish_any_files(tmp_path,capsys):
    b,l,r,out=inputs(tmp_path)
    before=(b.read_bytes(),l.read_bytes(),r.read_bytes())
    assert main(['inspect',*args(b,l,r)])==0
    result=json.loads(capsys.readouterr().out)
    assert result['receipt']['applied_total_operations']==2
    assert result['file_published'] is False
    assert not out.exists()
    assert (b.read_bytes(),l.read_bytes(),r.read_bytes())==before


def test_output_contains_both_independent_changes(tmp_path,capsys):
    b,l,r,out=inputs(tmp_path)
    assert main(['merge',*args(b,l,r),'--output',str(out)])==0
    receipt=json.loads(capsys.readouterr().out)
    assert receipt['receipt']['output_sha256']==hashlib.sha256(out.read_bytes()).hexdigest()
    result=parse_smf(out.read_bytes())
    ons=[x for x in result.midi.events if x.is_note_on]
    assert [x.data[1] for x in ons]==[70,80]


def test_base_sha_guard(tmp_path,capsys):
    b,l,r,out=inputs(tmp_path)
    assert main(['merge',*args(b,l,r),'--base-sha256','0'*64,
       '--output',str(out)])==2
    assert not out.exists()


def test_left_sha_guard(tmp_path,capsys):
    b,l,r,out=inputs(tmp_path)
    assert main(['merge',*args(b,l,r),'--left-sha256','0'*64,
       '--output',str(out)])==2
    assert not out.exists()


def test_right_sha_guard(tmp_path,capsys):
    b,l,r,out=inputs(tmp_path)
    assert main(['merge',*args(b,l,r),'--right-sha256','0'*64,
       '--output',str(out)])==2
    assert not out.exists()


def test_output_sha_guard(tmp_path,capsys):
    b,l,r,out=inputs(tmp_path)
    assert main(['merge',*args(b,l,r),'--output',str(out),
       '--output-sha256','0'*64])==2
    assert not out.exists()


def test_conflicted_files_fail_without_publishing(tmp_path,capsys):
    b,l,r,out=inputs(tmp_path)
    r.write_bytes(encode_smf(midi(first=90).midi))
    assert main(['merge',*args(b,l,r),'--output',str(out)])==2
    assert not out.exists()
    assert capsys.readouterr().out==''


def test_existing_file_is_not_overwritten_by_default(tmp_path,capsys):
    b,l,r,out=inputs(tmp_path);out.write_bytes(b'sentinel')
    assert main(['merge',*args(b,l,r),'--output',str(out)])==2
    assert out.read_bytes()==b'sentinel'


def test_explicit_overwrite_reproduces_identical_bytes(tmp_path,capsys):
    b,l,r,out=inputs(tmp_path)
    assert main(['merge',*args(b,l,r),'--output',str(out)])==0
    first=out.read_bytes();capsys.readouterr()
    assert main(['merge',*args(b,l,r),'--output',str(out),'--overwrite'])==0
    assert out.read_bytes()==first


def test_no_parent_creation_without_optin(tmp_path,capsys):
    b,l,r,out=inputs(tmp_path)
    target=tmp_path/'new'/'merged.mid'
    assert main(['merge',*args(b,l,r),'--output',str(target)])==2
    assert not target.parent.exists()
    assert main(['merge',*args(b,l,r),'--output',str(target),'--create-parent'])==0


def test_source_alias_is_rejected(tmp_path,capsys):
    b,l,r,out=inputs(tmp_path);prior=b.read_bytes()
    assert main(['merge',*args(b,l,r),'--output',str(b),'--overwrite'])==2
    assert b.read_bytes()==prior


def test_left_alias_rejected(tmp_path,capsys):
    b,l,r,out=inputs(tmp_path);prior=l.read_bytes()
    assert main(['merge',*args(b,l,r),'--output',str(l),'--overwrite'])==2
    assert l.read_bytes()==prior


def test_right_alias_rejected(tmp_path,capsys):
    b,l,r,out=inputs(tmp_path);prior=r.read_bytes()
    assert main(['merge',*args(b,l,r),'--output',str(r),'--overwrite'])==2
    assert r.read_bytes()==prior


def test_same_original_source_paths_rejected(tmp_path,capsys):
    b,l,r,out=inputs(tmp_path)
    assert main(['merge',str(b),str(b),str(r),'--output',str(out)])==2
    assert not out.exists()


def test_input_symlink_rejected(tmp_path,capsys):
    b,l,r,out=inputs(tmp_path)
    fake=tmp_path/'link.mid'
    try:fake.symlink_to(l)
    except OSError:pytest.skip('Symlink unavailable')
    assert main(['merge',str(b),str(fake),str(r),'--output',str(out)])==2
    assert not out.exists()


def test_output_symlink_rejected(tmp_path,capsys):
    b,l,r,out=inputs(tmp_path)
    sentinel=tmp_path/'sentinel';sentinel.write_bytes(b'protected')
    try:out.symlink_to(sentinel)
    except OSError:pytest.skip('Symlink unavailable')
    assert main(['merge',*args(b,l,r),'--output',str(out),'--overwrite'])==2
    assert sentinel.read_bytes()==b'protected'


def test_hardlink_output_to_source_rejected(tmp_path,capsys):
    b,l,r,out=inputs(tmp_path)
    try:os.link(b,out)
    except OSError:pytest.skip('Hardlinks unavailable')
    assert main(['merge',*args(b,l,r),'--output',str(out),'--overwrite'])==2


def test_maximum_operation_limit_rejected(tmp_path,capsys):
    b,l,r,out=inputs(tmp_path)
    assert main(['merge',*args(b,l,r),'--output',str(out),
      '--maximum-operations','1'])==2
    assert not out.exists()


def test_mismatched_output_extension_rejected(tmp_path,capsys):
    b,l,r,out=inputs(tmp_path)
    assert main(['merge',*args(b,l,r),'--output',str(tmp_path/'bad.json')])==2


def test_compact_json_receipt_never_embeds_midi_contents(tmp_path,capsys):
    b,l,r,out=inputs(tmp_path)
    assert main(['inspect',*args(b,l,r)])==0
    body=capsys.readouterr().out
    assert 'MTrk' not in body
    assert 'MThd' not in body
