"""MIDI timeline CLI: reproducible paging, SHA pins and safe publication."""
import json
from hashlib import sha256
from pathlib import Path
import pytest
from sonumio.midi_workstation.midi_timeline_cli import main
from sonumio.midi_workstation.model import MidiFile,MidiEvent,MidiTrack,TimeDivision
from sonumio.midi_workstation.smf import encode_smf


def midi(tmp_path,*,notes=3):
    path=tmp_path/'source.mid'
    events=[]
    for i in range(notes):
        events.append(MidiEvent.channel(i*120,0x9,0,60+i,100))
        events.append(MidiEvent.channel(i*120+90,0x8,0,60+i,0))
    events.append(MidiEvent.meta(20,0x1,b'not a command'))
    path.write_bytes(encode_smf(MidiFile(0,TimeDivision(480),(
        MidiTrack.from_events(tuple(events),end=480),))))
    return path


def test_summary_read_only(tmp_path,capsys):
    source=midi(tmp_path)
    before=source.read_bytes()
    assert main(['summary',str(source)])==0
    data=json.loads(capsys.readouterr().out)
    assert data['result']['counts']['note_on']==3
    assert data['result']['counts']['meta']==2
    assert data['file_published'] is False
    assert source.read_bytes()==before


def test_event_pages_loop_without_duplicate(tmp_path,capsys):
    source=midi(tmp_path)
    args=['events',str(source),'--page-size','2']
    pages=[]
    cursor=None
    for _ in range(10):
        current=args+(['--cursor',cursor] if cursor else [])
        assert main(current)==0
        data=json.loads(capsys.readouterr().out)['result']
        pages+=data['entries']
        cursor=data['next_cursor']
        if cursor is None:break
    assert len(pages)==7
    assert [(p['tick'],p['ordinal']) for p in pages]==sorted(
        (p['tick'],p['ordinal']) for p in pages)


def test_opaque_meta_hidden_by_default(tmp_path,capsys):
    source=midi(tmp_path)
    assert main(['events',str(source),'--kind','meta'])==0
    p=json.loads(capsys.readouterr().out)['result']['entries']
    assert p[0]['payload_hex'] is None
    assert p[0]['payload_sha256']
    assert main(['events',str(source),'--kind','meta','--reveal-opaque-payload'])==0
    rows=json.loads(capsys.readouterr().out)['result']['entries']
    assert any(row['payload_hex']==b'not a command'.hex() for row in rows)


def test_note_filter_by_pitch(tmp_path,capsys):
    source=midi(tmp_path)
    assert main(['notes',str(source),'--minimum-pitch','61','--maximum-pitch','62'])==0
    p=json.loads(capsys.readouterr().out)['result']
    assert p['total']==2 and [x['pitch'] for x in p['entries']]==[61,62]


def test_timeline_publication_canonical_and_no_clobber(tmp_path,capsys):
    src=midi(tmp_path)
    target=tmp_path/'report.json'
    args=['events',str(src),'--output',str(target)]
    assert main(args)==0
    first=json.loads(capsys.readouterr().out)
    assert first['publication']['output_sha256']==sha256(target.read_bytes()).hexdigest()
    saved=target.read_bytes()
    assert main(args)==2
    assert target.read_bytes()==saved
    capsys.readouterr()
    assert main(args+['--overwrite','--previous-sha256',sha256(saved).hexdigest()])==0
    assert target.read_bytes()==saved


def test_bad_pin_fails_without_output(tmp_path,capsys):
    src=midi(tmp_path)
    target=tmp_path/'report.json'
    assert main(['events',str(src),'--source-sha256','f'*64,'--output',str(target)])==2
    assert not target.exists() and not capsys.readouterr().out


def test_bad_output_pin_fails_without_publication(tmp_path,capsys):
    src=midi(tmp_path)
    target=tmp_path/'report.json'
    assert main(['summary',str(src),'--output',str(target),'--output-sha256','f'*64])==2
    assert not target.exists()


def test_alias_to_source_cannot_overwrite(tmp_path,capsys):
    src=midi(tmp_path)
    previous=src.read_bytes()
    assert main(['summary',str(src),'--output',str(src),'--overwrite'])==2
    assert src.read_bytes()==previous


def test_cursor_reuse_with_different_filter_rejected(tmp_path,capsys):
    src=midi(tmp_path)
    assert main(['events',str(src),'--page-size','1'])==0
    cursor=json.loads(capsys.readouterr().out)['result']['next_cursor']
    assert main(['events',str(src),'--page-size','2','--cursor',cursor])==2
    assert not capsys.readouterr().out


def test_missing_parent_rejected_unless_explicit(tmp_path,capsys):
    src=midi(tmp_path)
    target=tmp_path/'reports'/'report.json'
    args=['summary',str(src),'--output',str(target)]
    assert main(args)==2
    assert main(args+['--create-parent'])==0
    assert target.exists()


def test_output_flags_without_destination_rejected(tmp_path,capsys):
    src=midi(tmp_path)
    assert main(['summary',str(src),'--overwrite'])==2
    assert not capsys.readouterr().out


def test_invalid_filter_is_parser_error(tmp_path):
    src=midi(tmp_path)
    with pytest.raises(SystemExit):
        main(['events',str(src),'--kind','unknown'])


def test_oversize_page_rejected_without_artifact(tmp_path,capsys):
    src=midi(tmp_path)
    dst=tmp_path/'report.json'
    assert main(['events',str(src),'--page-size','1000','--output',str(dst)])==2
    assert not dst.exists()


def test_symlink_destination_rejected(tmp_path,capsys):
    src=midi(tmp_path)
    dst=tmp_path/'linked.json'
    try:dst.symlink_to(src)
    except (OSError,NotImplementedError):pytest.skip('Symlinks unsupported')
    assert main(['summary',str(src),'--output',str(dst),'--overwrite'])==2
    assert not capsys.readouterr().out
