"""Conductor CLI end-to-end preflight and no-clobber regression tests."""
from hashlib import sha256
import json
import pytest
from sonumio.midi_workstation.midi_conductor_cli import main
from sonumio.midi_workstation.midi_conductor import (
    ConductorOperation,ConductorEditPlan,encode_conductor_plan,
)
from sonumio.midi_workstation.model import MidiEvent,MidiFile,MidiTrack,TimeDivision
from sonumio.midi_workstation.smf import encode_smf,parse_smf


def files(tmp_path):
    src=tmp_path/'old.mid'
    midi=MidiFile(0,TimeDivision(480),(
       MidiTrack.from_events((
          MidiEvent.meta(0,0x51,(500000).to_bytes(3,'big')),
          MidiEvent.channel(120,0x9,0,60,100),
          MidiEvent.channel(240,0x8,0,60,0),
       ),end=960),))
    src.write_bytes(encode_smf(midi))
    pin=sha256(src.read_bytes()).hexdigest()
    plan=tmp_path/'plan.json'
    op=ConductorOperation(0,'tempo','set',tempo_us_per_quarter=250000)
    plan.write_bytes(encode_conductor_plan(ConductorEditPlan(pin,0,(op,))))
    return src,plan


def test_preflight_does_not_publish(tmp_path,capsys):
    src,plan=files(tmp_path)
    args=['plan',str(src),'--plan',str(plan)]
    assert main(args)==0
    obj=json.loads(capsys.readouterr().out)
    assert obj['file_published'] is False
    assert obj['receipt']['tempo_clock_changed'] is True
    assert obj['receipt']['new_end_microseconds_numerator']==500000
    assert not (tmp_path/'out.mid').exists()


def test_apply_changes_only_conductor_metadata(tmp_path,capsys):
    src,plan=files(tmp_path)
    orig=src.read_bytes()
    output=tmp_path/'out.mid'
    assert main(['apply',str(src),'--plan',str(plan),'--output',str(output)])==0
    receipt=json.loads(capsys.readouterr().out)
    assert output.exists()
    assert receipt['receipt']['output_sha256']==sha256(output.read_bytes()).hexdigest()
    assert src.read_bytes()==orig
    mid=parse_smf(output.read_bytes()).midi
    assert [e.tick for e in mid.events if e.is_note_on]==[120]
    assert next(e for e in mid.events if e.is_tempo).data==(250000).to_bytes(3,'big')


def test_plan_source_digest_mismatch_is_error(tmp_path,capsys):
    src,plan=files(tmp_path)
    changed=plan.read_bytes().replace(b'250000',b'350000')
    plan.write_bytes(changed)
    assert main(['plan',str(src),'--plan',str(plan),'--plan-sha256','f'*64])==2
    assert not capsys.readouterr().out


def test_stale_source_binding_rejected(tmp_path,capsys):
    src,plan=files(tmp_path)
    # Another valid MIDI source has a different semantic note event digest.
    midi=parse_smf(src.read_bytes()).midi
    changed=MidiFile(midi.format,midi.division,(
        MidiTrack.from_events((MidiEvent.channel(0,0x9,0,62,100),
                               MidiEvent.channel(120,0x8,0,62,0)),end=960),))
    src.write_bytes(encode_smf(changed))
    assert main(['plan',str(src),'--plan',str(plan)])==2
    assert not capsys.readouterr().out


def test_apply_rejects_missing_parent_unless_explicit(tmp_path,capsys):
    src,plan=files(tmp_path)
    output=tmp_path/'missing'/'out.mid'
    args=['apply',str(src),'--plan',str(plan),'--output',str(output)]
    assert main(args)==2
    assert not output.exists()
    assert main(args+['--create-parent'])==0
    assert output.exists()


def test_apply_no_clobber_by_default(tmp_path,capsys):
    src,plan=files(tmp_path)
    output=tmp_path/'out.mid'
    args=['apply',str(src),'--plan',str(plan),'--output',str(output)]
    assert main(args)==0
    before=output.read_bytes()
    assert main(args)==2
    assert before==output.read_bytes()
    assert main(args+['--overwrite','--previous-sha256',sha256(before).hexdigest()])==0


def test_apply_reject_wrong_generated_output_pin(tmp_path,capsys):
    src,plan=files(tmp_path)
    output=tmp_path/'out.mid'
    assert main(['apply',str(src),'--plan',str(plan),'--output',str(output),
                 '--output-sha256','f'*64])==2
    assert not output.exists()


def test_apply_reject_alias_to_input(tmp_path,capsys):
    src,plan=files(tmp_path)
    before=src.read_bytes()
    assert main(['apply',str(src),'--plan',str(plan),'--output',str(src),
                 '--overwrite'])==2
    assert src.read_bytes()==before


def test_apply_reject_alias_to_plan(tmp_path,capsys):
    src,plan=files(tmp_path)
    before=plan.read_bytes()
    assert main(['apply',str(src),'--plan',str(plan),'--output',str(plan),
                 '--overwrite'])==2
    assert plan.read_bytes()==before


def test_inspect_tempo_and_key(tmp_path,capsys):
    src,plan=files(tmp_path)
    assert main(['inspect',str(src)])==0
    report=json.loads(capsys.readouterr().out)
    assert report['report']['events'][0]['microseconds_per_quarter']==500000
    assert report['file_published'] is False


def test_readonly_inspect_rejects_bad_sha_pin(tmp_path,capsys):
    src,plan=files(tmp_path)
    assert main(['inspect',str(src),'--source-sha256','0'*64])==2
    assert not capsys.readouterr().out


def test_output_symlink_fails_closed(tmp_path,capsys):
    src,plan=files(tmp_path)
    link=tmp_path/'linked.mid'
    try:link.symlink_to(src)
    except (OSError,NotImplementedError):pytest.skip('Symlinks not supported')
    assert main(['apply',str(src),'--plan',str(plan),'--output',str(link),
                 '--overwrite'])==2
    assert not capsys.readouterr().out


def test_apply_wrong_extension_refused(tmp_path,capsys):
    src,plan=files(tmp_path)
    output=tmp_path/'out.json'
    assert main(['apply',str(src),'--plan',str(plan),'--output',str(output)])==2
    assert not output.exists()
