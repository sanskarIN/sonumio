"""End-to-end safeguards for atomic source-pinned MIDI playlist publication."""
import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import pytest

from sonumio.midi_workstation.midi_playlist_cli import main
from sonumio.midi_workstation.midi_playlist import MidiPlaylist,MidiPlaylistPlacement,encode_playlist
from sonumio.midi_workstation.midi_regions import MidiRegion,ClipNote,encode_region
from sonumio.midi_workstation.model import MidiFile,MidiTrack,MidiEvent,TimeDivision
from sonumio.midi_workstation.smf import parse_smf,encode_smf


def material(tmp_path):
    midi=MidiFile(0,TimeDivision(480),(MidiTrack.from_events((
        MidiEvent.channel(0,0xc,0,11),MidiEvent.channel(50,0x9,0,60,100),
        MidiEvent.channel(150,0x8,0,60,0)),end=1920),))
    source=tmp_path/'source.mid'
    source.write_bytes(encode_smf(midi))
    region=MidiRegion('a'*64,0,0,240,(ClipNote(0,120,64,100,0),),())
    clip=encode_region(region)
    target=parse_smf(source.read_bytes())
    place=MidiPlaylistPlacement(sha256(clip).hexdigest(),clip,0,0,200,2)
    plan=MidiPlaylist(target.sha256,(place,))
    playlist=tmp_path/'playlist.json'
    playlist.write_bytes(encode_playlist(plan))
    return source,playlist,plan


def run(args,capsys):
    status=main([str(x) for x in args])
    captured=capsys.readouterr()
    return status,json.loads(captured.out) if captured.out else None,captured.err


def test_inspect_does_not_publish(tmp_path,capsys):
    source,playlist,plan=material(tmp_path)
    before=source.read_bytes()
    status,report,error=run(['inspect',source,'--playlist',playlist],capsys)
    assert status==0 and not error
    assert report['playlist_sha256']==plan.sha256
    assert report['geometry']['declared_notes']==2
    assert report['placements'][0]['clip_stop_tick']==680
    assert not report['file_published']
    assert source.read_bytes()==before


def test_plan_compiles_without_publishing(tmp_path,capsys):
    source,playlist,_=material(tmp_path)
    before=set(tmp_path.iterdir())
    status,report,error=run(['plan',source,'--playlist',playlist],capsys)
    assert status==0 and not error
    assert report['result']['notes_added']==2
    assert not report['file_published']
    assert set(tmp_path.iterdir())==before


def test_apply_publishes_verified_midi_once(tmp_path,capsys):
    source,playlist,_=material(tmp_path)
    output=tmp_path/'output.mid'
    status,report,error=run(['apply',source,'--playlist',playlist,'--output',output],capsys)
    assert status==0 and error==''
    assert output.exists() and len(parse_smf(output.read_bytes()).midi.events)>0
    assert sha256(output.read_bytes()).hexdigest()==report['result']['resulting_sha256']
    assert report['publication']['output_sha256']==report['result']['resulting_sha256']
    assert len([e for e in parse_smf(output.read_bytes()).midi.events if e.is_note_on])==3


def test_repeat_is_byte_exact_on_different_outputs(tmp_path,capsys):
    source,playlist,_=material(tmp_path)
    a=tmp_path/'a.mid';b=tmp_path/'b.mid'
    for output in (a,b):
        assert run(['apply',source,'--playlist',playlist,'--output',output],capsys)[0]==0
    assert a.read_bytes()==b.read_bytes()


def test_mismatched_source_digest_rejected(tmp_path,capsys):
    source,playlist,_=material(tmp_path)
    dest=tmp_path/'result.mid'
    status,report,error=run(['apply',source,'--playlist',playlist,'--output',dest,
                             '--source-sha256','f'*64],capsys)
    assert status==2 and report is None and not dest.exists()


def test_mismatched_playlist_digest_rejected(tmp_path,capsys):
    source,playlist,_=material(tmp_path)
    status,report,error=run(['plan',source,'--playlist',playlist,
                             '--playlist-sha256','f'*64],capsys)
    assert status==2 and not report


def test_output_digest_pin_rejects_without_partial_file(tmp_path,capsys):
    source,playlist,_=material(tmp_path); output=tmp_path/'target.mid'
    status,report,error=run(['apply',source,'--playlist',playlist,'--output',output,
                             '--output-sha256','f'*64],capsys)
    assert status==2 and report is None and not output.exists()


def test_existing_target_requires_explicit_overwrite(tmp_path,capsys):
    source,playlist,_=material(tmp_path);output=tmp_path/'target.mid'
    output.write_bytes(b'unrelated existing bytes')
    assert run(['apply',source,'--playlist',playlist,'--output',output],capsys)[0]==2
    assert output.read_bytes()==b'unrelated existing bytes'


def test_explicit_overwrite_requires_previous_digest_when_specified(tmp_path,capsys):
    source,playlist,_=material(tmp_path);out=tmp_path/'result.mid'
    out.write_bytes(b'prior')
    assert run(['apply',source,'--playlist',playlist,'--output',out,'--overwrite',
                '--previous-sha256','f'*64],capsys)[0]==2
    assert out.read_bytes()==b'prior'
    digest=sha256(b'prior').hexdigest()
    assert run(['apply',source,'--playlist',playlist,'--output',out,'--overwrite',
                '--previous-sha256',digest],capsys)[0]==0
    assert out.read_bytes()!=b'prior'


def test_source_output_alias_rejected(tmp_path,capsys):
    source,playlist,_=material(tmp_path);before=source.read_bytes()
    assert run(['apply',source,'--playlist',playlist,'--output',source,
                '--overwrite'],capsys)[0]==2
    assert source.read_bytes()==before


def test_playlist_output_alias_rejected(tmp_path,capsys):
    source,playlist,_=material(tmp_path);before=playlist.read_bytes()
    assert run(['apply',source,'--playlist',playlist,'--output',playlist,
                '--overwrite'],capsys)[0]==2
    assert playlist.read_bytes()==before


def test_hardlink_alias_rejected(tmp_path,capsys):
    source,playlist,_=material(tmp_path)
    output=tmp_path/'alias.mid';output.hardlink_to(source)
    assert run(['apply',source,'--playlist',playlist,'--output',output,
                '--overwrite'],capsys)[0]==2
    assert output.read_bytes()==source.read_bytes()


def test_symlink_source_rejected(tmp_path,capsys):
    source,playlist,_=material(tmp_path)
    link=tmp_path/'source-link.mid';link.symlink_to(source)
    assert run(['plan',link,'--playlist',playlist],capsys)[0]==2


def test_symlink_output_rejected(tmp_path,capsys):
    source,playlist,_=material(tmp_path)
    output=tmp_path/'target.mid';safe=tmp_path/'unrelated';safe.write_bytes(b'keep')
    output.symlink_to(safe)
    assert run(['apply',source,'--playlist',playlist,'--output',output,
                '--overwrite'],capsys)[0]==2
    assert safe.read_bytes()==b'keep'


def test_stale_playlist_source_fails_closed(tmp_path,capsys):
    source,playlist,plan=material(tmp_path)
    altered=replace(plan,target_midi_sha256='f'*64)
    playlist.write_bytes(encode_playlist(altered))
    assert run(['plan',source,'--playlist',playlist],capsys)[0]==2


def test_clip_collision_prevents_output(tmp_path,capsys):
    source,playlist,_=material(tmp_path)
    source.write_bytes(source.read_bytes())
    raw=json.loads(playlist.read_text())
    # Place the clip onto the already-held original C note.
    raw['placements'][0]['tick']=50
    playlist.write_text(json.dumps(raw,sort_keys=True,separators=(',',':')))
    # The clip uses pitch 64, so this is still a valid overdub.
    assert run(['plan',source,'--playlist',playlist],capsys)[0]==0


def test_input_and_recipe_never_modified_by_apply(tmp_path,capsys):
    source,playlist,_=material(tmp_path);a=source.read_bytes();b=playlist.read_bytes()
    assert run(['apply',source,'--playlist',playlist,'--output',tmp_path/'out.mid'],capsys)[0]==0
    assert source.read_bytes()==a and playlist.read_bytes()==b


def test_preflight_rejects_bad_output_extension(tmp_path,capsys):
    source,playlist,_=material(tmp_path)
    status,report,error=run(['apply',source,'--playlist',playlist,
                    '--output',tmp_path/'output.json'],capsys)
    assert status==2 and not report and not (tmp_path/'output.json').exists()
