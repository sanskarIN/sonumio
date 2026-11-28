"""Safe pack/inspect/select publication and canonical archive determinism."""
from hashlib import sha256
import json
import pytest
from sonumio.midi_workstation.midi_library_cli import main
from sonumio.midi_workstation.model import MidiEvent,MidiFile,MidiTrack,TimeDivision
from sonumio.midi_workstation.smf import encode_smf


def source(tmp_path,name='note',pitch=60):
    path=tmp_path/(name+'.mid')
    midi=MidiFile(0,TimeDivision(480),(
        MidiTrack.from_events((MidiEvent.channel(0,0x9,0,pitch,90),
                               MidiEvent.channel(240,0x8,0,pitch,0)),end=480),))
    path.write_bytes(encode_smf(midi))
    return path


def test_complete_library_cli_pack_inspect_select(tmp_path,capsys):
    a=source(tmp_path,'first')
    b=source(tmp_path,'second',72)
    orig_a=a.read_bytes()
    out=tmp_path/'library.zip'
    args=['pack','--item',f'midi:second:{b}',
          '--item',f'midi:first:{a}','--output',str(out)]
    assert main(args)==0
    packing=json.loads(capsys.readouterr().out)
    assert packing['library']['member_count']==2
    assert packing['library']['members'][0]['member']=='midi/first.mid'
    assert main(['inspect',str(out)])==0
    report=json.loads(capsys.readouterr().out)
    assert report['library']['library_sha256']==packing['library']['library_sha256']
    extracted=tmp_path/'retrieved.mid'
    assert main(['select',str(out),'--kind','midi','--id','first',
                 '--output',str(extracted)])==0
    selected=json.loads(capsys.readouterr().out)
    assert extracted.read_bytes()==orig_a
    assert selected['publication']['output_sha256']==sha256(orig_a).hexdigest()
    assert a.read_bytes()==orig_a


def test_member_order_does_not_affect_hash(tmp_path,capsys):
    a=source(tmp_path,'a');b=source(tmp_path,'b')
    first=tmp_path/'x.zip';second=tmp_path/'y.zip'
    assert main(['pack','--item',f'midi:a:{a}','--item',f'midi:b:{b}',
                 '--output',str(first)])==0
    assert main(['pack','--item',f'midi:b:{b}','--item',f'midi:a:{a}',
                 '--output',str(second)])==0
    assert first.read_bytes()==second.read_bytes()


def test_pack_no_clobber_without_overwrite(tmp_path,capsys):
    a=source(tmp_path)
    out=tmp_path/'pack.zip'
    args=['pack','--item',f'midi:note:{a}','--output',str(out)]
    assert main(args)==0
    previous=out.read_bytes()
    assert main(args)==2
    assert out.read_bytes()==previous
    assert main(args+['--overwrite','--previous-sha256',sha256(previous).hexdigest()])==0


def test_bad_source_digest_prevents_extraction(tmp_path,capsys):
    a=source(tmp_path)
    out=tmp_path/'pack.zip'
    assert main(['pack','--item',f'midi:note:{a}','--output',str(out)])==0
    destination=tmp_path/'out.mid'
    assert main(['select',str(out),'--kind','midi','--id','note',
                 '--source-sha256','f'*64,'--output',str(destination)])==2
    assert not destination.exists()


def test_bad_output_digest_prevents_pack_creation(tmp_path,capsys):
    a=source(tmp_path)
    out=tmp_path/'pack.zip'
    assert main(['pack','--item',f'midi:note:{a}',
                 '--output-sha256','e'*64,'--output',str(out)])==2
    assert not out.exists()


def test_pack_never_overwrites_source_asset(tmp_path,capsys):
    a=source(tmp_path)
    original=a.read_bytes()
    assert main(['pack','--item',f'midi:note:{a}',
                 '--output',str(a),'--overwrite'])==2
    assert a.read_bytes()==original


def test_select_cannot_overwrite_source_archive(tmp_path,capsys):
    a=source(tmp_path)
    out=tmp_path/'pack.zip'
    assert main(['pack','--item',f'midi:note:{a}','--output',str(out)])==0
    before=out.read_bytes()
    assert main(['select',str(out),'--kind','midi','--id','note',
                 '--output',str(out),'--overwrite'])==2
    assert out.read_bytes()==before


def test_select_rejects_unknown_member(tmp_path,capsys):
    a=source(tmp_path)
    out=tmp_path/'pack.zip'
    assert main(['pack','--item',f'midi:note:{a}','--output',str(out)])==0
    dest=tmp_path/'unknown.mid'
    assert main(['select',str(out),'--kind','midi','--id','missing',
                 '--output',str(dest)])==2
    assert not dest.exists()


def test_pack_rejects_wrong_kind_extension(tmp_path,capsys):
    a=source(tmp_path)
    dest=tmp_path/'pack.zip'
    assert main(['pack','--item',f'clip:x:{a}','--output',str(dest)])==2
    assert not dest.exists()


def test_pack_rejects_directory_traversal_identifier(tmp_path,capsys):
    a=source(tmp_path)
    dest=tmp_path/'pack.zip'
    assert main(['pack','--item',f'midi:../escape:{a}','--output',str(dest)])==2
    assert not dest.exists()


def test_pack_rejects_symlink_source(tmp_path,capsys):
    a=source(tmp_path)
    alias=tmp_path/'alias.mid'
    try:alias.symlink_to(a)
    except (OSError,NotImplementedError):pytest.skip('Symlinks unsupported')
    dest=tmp_path/'pack.zip'
    assert main(['pack','--item',f'midi:note:{alias}','--output',str(dest)])==2
    assert not dest.exists()


def test_select_rejects_symlink_destination(tmp_path,capsys):
    a=source(tmp_path)
    out=tmp_path/'pack.zip'
    assert main(['pack','--item',f'midi:note:{a}','--output',str(out)])==0
    link=tmp_path/'linked.mid'
    try:link.symlink_to(a)
    except (OSError,NotImplementedError):pytest.skip('Symlinks unsupported')
    assert main(['select',str(out),'--kind','midi','--id','note',
                 '--output',str(link),'--overwrite'])==2


def test_pack_fails_on_missing_parent(tmp_path,capsys):
    a=source(tmp_path)
    dest=tmp_path/'new'/'pack.zip'
    args=['pack','--item',f'midi:note:{a}','--output',str(dest)]
    assert main(args)==2
    assert main(args+['--create-parent'])==0
    assert dest.exists()


def test_pack_rejects_unspecified_asset_source(tmp_path,capsys):
    out=tmp_path/'pack.zip'
    for spec in ('midi:missing','midi:x:','fake:id:/tmp/x.mid'):
        assert main(['pack','--item',spec,'--output',str(out)])==2
    assert not out.exists()
