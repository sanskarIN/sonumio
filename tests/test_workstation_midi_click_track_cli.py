"""CLI publication regression tests for original symbolic rehearsal clicks."""
import hashlib
import json
import os
import pytest
from sonumio.midi_workstation.midi_click_track_cli import main
from sonumio.midi_workstation.smf import encode_smf
from test_workstation_midi_click_track import source


def fixture(tmp_path):
    src=tmp_path/'session.mid';out=tmp_path/'with_click.mid'
    src.write_bytes(encode_smf(source().midi))
    return src,out


def test_inspect_does_not_create_output(tmp_path,capsys):
    src,out=fixture(tmp_path)
    assert main(['inspect',str(src)])==0
    report=json.loads(capsys.readouterr().out)
    assert report['receipt']['created_clicks']==8
    assert report['file_published'] is False
    assert not out.exists()


def test_export_and_verify_digest(tmp_path,capsys):
    src,out=fixture(tmp_path)
    old=src.read_bytes()
    assert main(['export',str(src),'--output',str(out)])==0
    report=json.loads(capsys.readouterr().out)
    assert report['receipt']['output_sha256']==hashlib.sha256(out.read_bytes()).hexdigest()
    assert src.read_bytes()==old


def test_input_sha_pin_is_enforced(tmp_path,capsys):
    src,out=fixture(tmp_path)
    assert main(['export',str(src),'--source-sha256','0'*64,'--output',str(out)])==2
    assert not out.exists()


def test_output_sha_pin_is_enforced(tmp_path,capsys):
    src,out=fixture(tmp_path)
    assert main(['export',str(src),'--output',str(out),'--output-sha256','0'*64])==2
    assert not out.exists()


def test_repeated_export_requires_optin(tmp_path,capsys):
    src,out=fixture(tmp_path)
    assert main(['export',str(src),'--output',str(out)])==0
    first=out.read_bytes();capsys.readouterr()
    assert main(['export',str(src),'--output',str(out)])==2
    assert out.read_bytes()==first
    assert main(['export',str(src),'--output',str(out),'--overwrite'])==0
    assert out.read_bytes()==first


def test_source_alias_rejected(tmp_path,capsys):
    src,out=fixture(tmp_path);before=src.read_bytes()
    assert main(['export',str(src),'--output',str(src),'--overwrite'])==2
    assert before==src.read_bytes()


def test_no_parent_creation_without_optin(tmp_path,capsys):
    src,out=fixture(tmp_path)
    child=tmp_path/'a'/'b.mid'
    assert main(['export',str(src),'--output',str(child)])==2
    assert not child.parent.exists()
    assert main(['export',str(src),'--output',str(child),'--create-parent'])==0


def test_symlink_destination_rejected(tmp_path,capsys):
    src,out=fixture(tmp_path)
    original=tmp_path/'original';original.write_bytes(b'data')
    try:out.symlink_to(original)
    except OSError:pytest.skip('Symlink unavailable')
    assert main(['export',str(src),'--output',str(out),'--overwrite'])==2
    assert original.read_bytes()==b'data'


def test_hardlink_destination_rejected(tmp_path,capsys):
    src,out=fixture(tmp_path)
    try:os.link(src,out)
    except OSError:pytest.skip('Hardlink unavailable')
    assert main(['export',str(src),'--output',str(out),'--overwrite'])==2


def test_cli_format0_needs_explicit_promotion(tmp_path,capsys):
    src,out=fixture(tmp_path)
    src.write_bytes(encode_smf(source(fmt=0).midi))
    assert main(['export',str(src),'--output',str(out)])==2
    assert not out.exists()
    assert main(['export',str(src),'--output',str(out),'--promote-format0'])==0


def test_invalid_gate_rejected(tmp_path,capsys):
    src,out=fixture(tmp_path)
    assert main(['export',str(src),'--output',str(out),'--gate-ticks','0'])==2
    assert not out.exists()


def test_no_implicit_existing_percussion_sharing(tmp_path,capsys):
    src,out=fixture(tmp_path)
    src.write_bytes(encode_smf(source(with_drum=True).midi))
    assert main(['export',str(src),'--output',str(out)])==2
    assert main(['export',str(src),'--output',str(out),'--allow-existing-percussion'])==0


def test_json_output_contains_no_midi_payload(tmp_path,capsys):
    src,out=fixture(tmp_path)
    assert main(['inspect',str(src)])==0
    text=capsys.readouterr().out
    assert 'source_sha256' in text
    assert 'MTrk' not in text
