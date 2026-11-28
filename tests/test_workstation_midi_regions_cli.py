"""Atomic offline clip CLI with digest guards, aliases and complete replay."""
import json
from hashlib import sha256
from pathlib import Path

import pytest
from sonumio.midi_workstation.midi_regions_cli import main
from sonumio.midi_workstation.model import MidiFile, MidiEvent, MidiTrack, TimeDivision
from sonumio.midi_workstation.smf import encode_smf, parse_smf


def src(tmp_path):
    source=tmp_path/'original.mid'
    midi=MidiFile(0,TimeDivision(480),(MidiTrack.from_events((
        MidiEvent.channel(100,0x9,0,64,100),MidiEvent.channel(200,0x8,0,64,42),
        MidiEvent.channel(150,0xB,0,7,80),
    ),end=960),))
    source.write_bytes(encode_smf(midi))
    return source


def cli_extract(source,clip,**kw):
    args=['extract',str(source),'--track','0','--channel','0','--start','0',
          '--stop','360','--output',str(clip)]
    return main(args+kw.get('extra',[]))


def cli_paste(source,clip,target,**kw):
    args=['paste',str(source),'--clip',str(clip),'--track','0','--channel','0',
          '--tick','400','--policy','overdub','--output',str(target)]
    return main(args+kw.get('extra',[]))


def test_complete_clip_cli_roundtrip(tmp_path,capsys):
    original=src(tmp_path)
    before=original.read_bytes()
    clip=tmp_path/'clip.json'
    assert cli_extract(original,clip)==0
    report=json.loads(capsys.readouterr().out)
    assert report['notes']==1
    assert report['controllers']==1
    assert report['clip_sha256']==sha256(clip.read_bytes()).hexdigest()
    assert main(['inspect',str(clip)])==0
    report=json.loads(capsys.readouterr().out)
    assert report['duration']==360 and report['notes']==1
    target=tmp_path/'pasted.mid'
    assert cli_paste(original,clip,target)==0
    report=json.loads(capsys.readouterr().out)
    assert report['receipt']['placed_notes']==1
    assert report['publication']['output_sha256']==sha256(target.read_bytes()).hexdigest()
    assert original.read_bytes()==before
    notes=[e for e in parse_smf(target.read_bytes()).midi.events if e.is_note_on]
    assert [(n.tick,n.data[0]) for n in notes]==[(100,64),(500,64)]


def test_clip_cannot_overwrite_original_source(tmp_path,capsys):
    original=src(tmp_path)
    before=original.read_bytes()
    assert cli_extract(original,original,extra=['--overwrite'])==2
    assert original.read_bytes()==before
    assert not capsys.readouterr().out


def test_paste_cannot_overwrite_input_clip(tmp_path,capsys):
    original=src(tmp_path)
    clip=tmp_path/'clip.json'
    assert cli_extract(original,clip)==0
    capsys.readouterr()
    before=clip.read_bytes()
    assert cli_paste(original,clip,clip,extra=['--overwrite'])==2
    assert clip.read_bytes()==before


def test_fail_on_wrong_source_digest_no_clobber(tmp_path,capsys):
    original=src(tmp_path)
    clip=tmp_path/'clip.json'
    assert cli_extract(original,clip,extra=['--source-sha256','e'*64])==2
    assert not clip.exists()
    assert not capsys.readouterr().out


def test_fail_on_wrong_output_digest_without_publication(tmp_path,capsys):
    original=src(tmp_path)
    clip=tmp_path/'clip.json'
    assert cli_extract(original,clip,extra=['--output-sha256','a'*64])==2
    assert not clip.exists()
    assert not capsys.readouterr().out


def test_fail_to_overwrite_without_permission(tmp_path,capsys):
    original=src(tmp_path)
    clip=tmp_path/'clip.json'
    assert cli_extract(original,clip)==0
    before=clip.read_bytes()
    assert cli_extract(original,clip)==2
    assert clip.read_bytes()==before


def test_reject_stale_output_on_overwrite(tmp_path,capsys):
    original=src(tmp_path)
    clip=tmp_path/'clip.json'
    assert cli_extract(original,clip)==0
    before=clip.read_bytes()
    assert cli_extract(original,clip,extra=['--overwrite','--previous-sha256','0'*64])==2
    assert clip.read_bytes()==before
    assert cli_extract(original,clip,extra=['--overwrite','--previous-sha256',sha256(before).hexdigest()])==0


def test_read_clip_wrong_digest_fails(tmp_path,capsys):
    original=src(tmp_path)
    clip=tmp_path/'clip.json'
    assert cli_extract(original,clip)==0
    capsys.readouterr()
    assert main(['inspect',str(clip),'--clip-sha256','f'*64])==2
    assert not capsys.readouterr().out


def test_extract_controller_only_rejected_clip_trim_in_explicit_mode(tmp_path,capsys):
    original=src(tmp_path)
    clip=tmp_path/'clip.json'
    assert main(['extract',str(original),'--track','0','--channel','0',
                 '--start','140','--stop','160','--boundary','reject',
                 '--output',str(clip)])==2
    assert not clip.exists()
    assert main(['extract',str(original),'--track','0','--channel','0',
                 '--start','140','--stop','160','--boundary','trim',
                 '--output',str(clip)])==0


def test_reject_symlinked_destination(tmp_path,capsys):
    original=src(tmp_path)
    clip=tmp_path/'clip.json'
    destination=tmp_path/'linked.json'
    try:
        destination.symlink_to(original)
    except (OSError,NotImplementedError):
        pytest.skip('Symlinks unsupported')
    assert cli_extract(original,destination,extra=['--overwrite'])==2
    assert not capsys.readouterr().out


def test_empty_destination_parent_rejected_by_default(tmp_path,capsys):
    original=src(tmp_path)
    clip=tmp_path/'missing'/'clip.json'
    assert cli_extract(original,clip)==2
    assert not clip.exists()
    assert cli_extract(original,clip,extra=['--create-parent'])==0
    assert clip.exists()


def test_paste_rejects_bad_channel_and_does_not_publish(tmp_path,capsys):
    original=src(tmp_path)
    clip=tmp_path/'clip.json'
    assert cli_extract(original,clip)==0
    destination=tmp_path/'out.mid'
    assert cli_paste(original,clip,destination,extra=['--channel','16'])==2
    assert not destination.exists()


def test_paste_repeated_note_collision_rejected(tmp_path,capsys):
    original=src(tmp_path)
    clip=tmp_path/'clip.json'
    assert cli_extract(original,clip)==0
    destination=tmp_path/'out.mid'
    assert cli_paste(original,clip,destination,extra=['--tick','0'])==2
    assert not destination.exists()
