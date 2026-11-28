"""SHA-pinned source-to-original-arpeggio MIDI binary CLI verification."""
import hashlib
import json
import os
from pathlib import Path
import pytest
from sonumio.midi_workstation.midi_arpeggio_cli import main
from sonumio.midi_workstation.smf import encode_smf,parse_smf
from test_workstation_midi_arpeggio import chords


def fixture(tmp_path,*,fmt=1):
    source=tmp_path/'chords.mid';output=tmp_path/'arpeggiated.mid'
    source.write_bytes(encode_smf(chords(fmt=fmt).midi))
    return source,output


def flags(src):
    return [str(src),'--track','1','--channel','0']


def test_inspect_without_side_effects(tmp_path,capsys):
    src,out=fixture(tmp_path);before=src.read_bytes()
    assert main(['inspect',*flags(src)])==0
    result=json.loads(capsys.readouterr().out)
    assert result['receipt']['written_notes']==5
    assert result['output_published'] is False
    assert not out.exists()
    assert src.read_bytes()==before


def test_export_creates_canonical_midi_with_verified_digest(tmp_path,capsys):
    src,out=fixture(tmp_path)
    assert main(['export',*flags(src),'--output',str(out)])==0
    report=json.loads(capsys.readouterr().out)
    assert report['receipt']['output_sha256']==hashlib.sha256(out.read_bytes()).hexdigest()
    assert parse_smf(out.read_bytes()).midi.tracks[-1].name=='Sonumio original arpeggio'


def test_source_sha_guard(tmp_path,capsys):
    src,out=fixture(tmp_path)
    assert main(['export',*flags(src),'--source-sha256','0'*64,
                 '--output',str(out)])==2
    assert not out.exists()


def test_output_sha_guard(tmp_path,capsys):
    src,out=fixture(tmp_path)
    assert main(['export',*flags(src),'--output',str(out),
                 '--output-sha256','0'*64])==2
    assert not out.exists()


def test_source_cannot_alias_output_even_with_overwrite(tmp_path,capsys):
    src,out=fixture(tmp_path);before=src.read_bytes()
    assert main(['export',*flags(src),'--output',str(src),'--overwrite'])==2
    assert src.read_bytes()==before


def test_source_hardlink_does_not_get_replaced(tmp_path,capsys):
    src,out=fixture(tmp_path)
    try:os.link(src,out)
    except OSError:pytest.skip('Hardlinks unavailable')
    assert main(['export',*flags(src),'--output',str(out),'--overwrite'])==2


def test_destination_symlink_is_rejected(tmp_path,capsys):
    src,out=fixture(tmp_path)
    sentinel=tmp_path/'untouched';sentinel.write_bytes(b'untouched')
    try:out.symlink_to(sentinel)
    except OSError:pytest.skip('Symlinks unavailable')
    assert main(['export',*flags(src),'--output',str(out),'--overwrite'])==2
    assert sentinel.read_bytes()==b'untouched'


def test_existing_destination_preserved(tmp_path,capsys):
    src,out=fixture(tmp_path);out.write_bytes(b'keep')
    assert main(['export',*flags(src),'--output',str(out)])==2
    assert out.read_bytes()==b'keep'


def test_explicit_overwrite_repeatable(tmp_path,capsys):
    src,out=fixture(tmp_path)
    assert main(['export',*flags(src),'--output',str(out)])==0
    content=out.read_bytes();capsys.readouterr()
    assert main(['export',*flags(src),'--output',str(out),'--overwrite'])==0
    assert out.read_bytes()==content


def test_parent_creation_requires_optin(tmp_path,capsys):
    src,out=fixture(tmp_path)
    child=tmp_path/'subdir'/'generated.mid'
    assert main(['export',*flags(src),'--output',str(child)])==2
    assert not child.parent.exists()
    assert main(['export',*flags(src),'--output',str(child),'--create-parent'])==0


def test_invalid_pattern_rejected_at_cli_boundary(tmp_path):
    src,out=fixture(tmp_path)
    with pytest.raises(SystemExit):
        main(['export',*flags(src),'--output',str(out),'--pattern','unclear'])
    assert not out.exists()


def test_arpeggiator_respects_original_format0_promotion(tmp_path,capsys):
    src,out=fixture(tmp_path,fmt=0)
    args=[str(src),'--track','0','--channel','0','--output',str(out)]
    assert main(['export',*args])==2
    assert not out.exists()
    assert main(['export',*args,'--promote-format0'])==0
    assert parse_smf(out.read_bytes()).midi.format==1


def test_random_source_does_not_escape_audited_output(tmp_path,capsys):
    src,out=fixture(tmp_path)
    assert main(['export',*flags(src),'--output',str(out),
      '--pattern','seeded-random','--seed','789','--octaves','2'])==0
    report=json.loads(capsys.readouterr().out)
    assert report['receipt']['written_notes']==5
    assert report['receipt']['note_order']=='seeded-random'
    assert 'device_output' not in report


def test_max_output_note_budget(tmp_path,capsys):
    src,out=fixture(tmp_path)
    assert main(['export',*flags(src),'--output',str(out),
                 '--maximum-output-notes','1'])==2
    assert not out.exists()


def test_source_notes_unmodified_after_malformed_output_request(tmp_path,capsys):
    src,out=fixture(tmp_path);raw=src.read_bytes()
    assert main(['export',*flags(src),'--output',str(tmp_path/'invalid.json')])==2
    assert raw==src.read_bytes()


def test_output_free_channel_selection(tmp_path,capsys):
    src,out=fixture(tmp_path)
    assert main(['inspect',*flags(src),'--output-channel','5'])==0
    assert json.loads(capsys.readouterr().out)['receipt']['output_channel']==5


def test_protected_source_channel_can_never_be_destination(tmp_path,capsys):
    src,out=fixture(tmp_path)
    assert main(['export',*flags(src),'--output',str(out),'--output-channel','0'])==2
    assert not out.exists()


def test_name_and_private_sys_exclusion_of_cli_receipt(tmp_path,capsys):
    src,out=fixture(tmp_path)
    assert main(['inspect',*flags(src)])==0
    text=capsys.readouterr().out
    assert 'MTrk' not in text
    assert 'program' not in text
