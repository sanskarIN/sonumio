"""Offline performance comparison CLI security and deterministic export."""
import json
from hashlib import sha256
import pytest
from sonumio.midi_workstation.midi_compare_cli import main
from sonumio.midi_workstation.model import MidiEvent,MidiTrack,MidiFile,TimeDivision
from sonumio.midi_workstation.smf import encode_smf


def midi(path,*,offset=0,velocity=90):
    m=MidiFile(0,TimeDivision(480),(
        MidiTrack.from_events((
          MidiEvent.channel(offset+10,0x9,0,60,velocity),
          MidiEvent.channel(offset+110,0x8,0,60,0),
        ),end=1000),))
    path.write_bytes(encode_smf(m))
    return path


def test_read_only_cli_comparison(tmp_path,capsys):
    a=midi(tmp_path/'a.mid')
    b=midi(tmp_path/'b.mid',offset=2,velocity=100)
    first=a.read_bytes()
    assert main([str(a),str(b)])==0
    obj=json.loads(capsys.readouterr().out)
    assert obj['report']['matched_notes']==1
    assert obj['report']['reported_pairs'][0]['velocity_error']==10
    assert obj['file_published'] is False
    assert a.read_bytes()==first


def test_exact_timing_fraction_in_json(tmp_path,capsys):
    a=midi(tmp_path/'a.mid')
    b=midi(tmp_path/'b.mid',offset=1)
    assert main([str(a),str(b)])==0
    data=json.loads(capsys.readouterr().out)
    error=data['report']['reported_pairs'][0]['onset_error_us']
    assert error=={'numerator':3125,'denominator':3}


def test_publish_canonical_json_and_deterministic_sha(tmp_path,capsys):
    a=midi(tmp_path/'a.mid')
    b=midi(tmp_path/'b.mid')
    dest=tmp_path/'report.json'
    args=[str(a),str(b),'--output',str(dest)]
    assert main(args)==0
    report=json.loads(capsys.readouterr().out)
    original=dest.read_bytes()
    assert report['publication']['output_sha256']==sha256(original).hexdigest()
    assert main(args)==2
    assert dest.read_bytes()==original
    capsys.readouterr()
    assert main(args+['--overwrite'])==0
    assert dest.read_bytes()==original


def test_wrong_reference_digest_fails_closed(tmp_path,capsys):
    a=midi(tmp_path/'a.mid')
    b=midi(tmp_path/'b.mid')
    dest=tmp_path/'result.json'
    assert main([str(a),str(b),'--output',str(dest),'--reference-sha256','f'*64])==2
    assert not dest.exists() and not capsys.readouterr().out


def test_wrong_output_digest_fails_without_publishing(tmp_path,capsys):
    a=midi(tmp_path/'a.mid')
    b=midi(tmp_path/'b.mid')
    dest=tmp_path/'result.json'
    assert main([str(a),str(b),'--output',str(dest),'--output-sha256','f'*64])==2
    assert not dest.exists()


def test_reject_output_aliases(tmp_path,capsys):
    a=midi(tmp_path/'a.mid')
    b=midi(tmp_path/'b.mid')
    original=a.read_bytes()
    assert main([str(a),str(b),'--output',str(a),'--overwrite'])==2
    assert a.read_bytes()==original
    assert main([str(a),str(b),'--output',str(b),'--overwrite'])==2


def test_reject_input_same_file(tmp_path,capsys):
    a=midi(tmp_path/'a.mid')
    assert main([str(a),str(a)])==2
    assert not capsys.readouterr().out


def test_reject_optional_write_flags_without_output(tmp_path,capsys):
    a=midi(tmp_path/'a.mid')
    b=midi(tmp_path/'b.mid')
    assert main([str(a),str(b),'--overwrite'])==2


def test_reject_unknown_match_mode_at_parser(tmp_path):
    a=midi(tmp_path/'a.mid')
    b=midi(tmp_path/'b.mid')
    with pytest.raises(SystemExit):
        main([str(a),str(b),'--match-mode','guess'])


def test_reject_bad_track_without_artifact(tmp_path,capsys):
    a=midi(tmp_path/'a.mid')
    b=midi(tmp_path/'b.mid')
    dest=tmp_path/'report.json'
    assert main([str(a),str(b),'--reference-track','4','--output',str(dest)])==2
    assert not dest.exists()


def test_output_requires_json_extension(tmp_path,capsys):
    a=midi(tmp_path/'a.mid')
    b=midi(tmp_path/'b.mid')
    assert main([str(a),str(b),'--output',str(tmp_path/'x.txt')])==2


def test_export_flags_and_exact_sha_pins(tmp_path,capsys):
    a=midi(tmp_path/'a.mid')
    b=midi(tmp_path/'b.mid')
    dest=tmp_path/'p.json'
    assert main([str(a),str(b),'--output',str(dest),'--recorded-sha256',sha256(b.read_bytes()).hexdigest()])==0
    original=dest.read_bytes()
    assert main([str(a),str(b),'--output',str(dest),'--overwrite',
                 '--previous-sha256','0'*64])==2
    assert dest.read_bytes()==original


def test_symlink_output_rejected(tmp_path,capsys):
    a=midi(tmp_path/'a.mid')
    b=midi(tmp_path/'b.mid')
    dest=tmp_path/'alias.json'
    try:
        dest.symlink_to(a)
    except (OSError,NotImplementedError):
        pytest.skip('Unsupported symlinks')
    assert main([str(a),str(b),'--output',str(dest),'--overwrite'])==2
    assert not capsys.readouterr().out
