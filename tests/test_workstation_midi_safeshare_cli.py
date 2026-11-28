"""Public-safe MIDI export CLI respects source digest and atomic publication."""
import hashlib
import json
from pathlib import Path
import os
import pytest
from sonumio.midi_workstation.midi_safeshare_cli import main
from test_workstation_midi_safeshare import original
from sonumio.midi_workstation.smf import encode_smf


def prepare(tmp_path):
    source=tmp_path/'private.mid';out=tmp_path/'public.mid'
    source.write_bytes(encode_smf(original().midi))
    return source,out


def test_readonly_inspection(tmp_path,capsys):
    source,out=prepare(tmp_path)
    assert main(['inspect',str(source)])==0
    receipt=json.loads(capsys.readouterr().out)
    assert receipt['output_published'] is False
    assert receipt['receipt']['removed_lyrics']==1
    assert not out.exists()


def test_output_is_canonical_and_original_is_unmodified(tmp_path,capsys):
    source,out=prepare(tmp_path);before=source.read_bytes()
    assert main(['export',str(source),'--output',str(out)])==0
    result=json.loads(capsys.readouterr().out)
    assert result['receipt']['output_sha256']==hashlib.sha256(out.read_bytes()).hexdigest()
    assert source.read_bytes()==before
    assert b'private lyrics' not in out.read_bytes()


def test_stale_source_pin(tmp_path,capsys):
    source,out=prepare(tmp_path)
    assert main(['export',str(source),'--source-sha256','0'*64,'--output',str(out)])==2
    assert not out.exists()


def test_output_digest_pin(tmp_path,capsys):
    source,out=prepare(tmp_path)
    assert main(['export',str(source),'--output',str(out),'--output-sha256','0'*64])==2
    assert not out.exists()


def test_existing_file_never_clobbered_by_default(tmp_path,capsys):
    source,out=prepare(tmp_path);out.write_bytes(b'existing')
    assert main(['export',str(source),'--output',str(out)])==2
    assert out.read_bytes()==b'existing'


def test_explicit_overwrite(tmp_path,capsys):
    source,out=prepare(tmp_path);out.write_bytes(b'existing')
    assert main(['export',str(source),'--output',str(out),'--overwrite'])==0
    assert out.read_bytes()!=b'existing'


def test_source_output_alias(tmp_path,capsys):
    source,out=prepare(tmp_path);before=source.read_bytes()
    assert main(['export',str(source),'--output',str(source),'--overwrite'])==2
    assert source.read_bytes()==before


def test_hardlink_alias(tmp_path,capsys):
    source,out=prepare(tmp_path)
    try:os.link(source,out)
    except OSError:pytest.skip('Hardlinks unavailable')
    assert main(['export',str(source),'--output',str(out),'--overwrite'])==2


def test_symlink_alias(tmp_path,capsys):
    source,out=prepare(tmp_path);sentinel=tmp_path/'sentinel'
    sentinel.write_bytes(b'safe')
    try:out.symlink_to(sentinel)
    except OSError:pytest.skip('Symlink unavailable')
    assert main(['export',str(source),'--output',str(out),'--overwrite'])==2
    assert sentinel.read_bytes()==b'safe'


def test_no_parent_creation_without_flag(tmp_path,capsys):
    source,out=prepare(tmp_path);target=tmp_path/'child'/'safe.mid'
    assert main(['export',str(source),'--output',str(target)])==2
    assert not target.parent.exists()
    assert main(['export',str(source),'--output',str(target),'--create-parent'])==0


def test_invalid_suffix(tmp_path,capsys):
    source,out=prepare(tmp_path)
    assert main(['export',str(source),'--output',str(tmp_path/'public.json')])==2


def test_default_does_not_print_original_private_lyrics(tmp_path,capsys):
    source,out=prepare(tmp_path)
    assert main(['inspect',str(source)])==0
    body=capsys.readouterr().out
    assert 'private lyrics' not in body
    assert 'private copyright' not in body


def test_no_source_mutation_on_denial(tmp_path,capsys):
    source,out=prepare(tmp_path);before=source.read_bytes()
    assert main(['export',str(source),'--output',str(out),'--maximum-removed-events','1'])==2
    assert source.read_bytes()==before
    assert not out.exists()


def test_output_is_replay_deterministic(tmp_path,capsys):
    source,out=prepare(tmp_path)
    assert main(['export',str(source),'--output',str(out)])==0
    first=out.read_bytes();capsys.readouterr()
    assert main(['export',str(source),'--output',str(out),'--overwrite'])==0
    assert out.read_bytes()==first
