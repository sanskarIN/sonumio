"""Atomic MIDI rehearsal publication with late-stage rollback of destinations."""
import hashlib
import json
from pathlib import Path
import os
import pytest
from sonumio.midi_workstation.midi_rehearsal_recipe_cli import main
from sonumio.midi_workstation.midi_rehearsal_recipe import (
    RehearsalRecipe,encode_rehearsal_recipe,
)
from sonumio.midi_workstation.midi_click_track import ClickTrackOptions
from sonumio.midi_workstation.midi_arpeggio import ArpeggioOptions
from sonumio.midi_workstation.midi_cues import CueEdit,CueEditPlan
from sonumio.midi_workstation.smf import encode_smf,parse_smf
from test_workstation_midi_arpeggio import chords


def prepare(tmp_path,*,late_error=False):
    midi=chords();source=tmp_path/'source.mid';target=tmp_path/'rehearsal.mid'
    source.write_bytes(encode_smf(midi.midi))
    cues=CueEditPlan(midi.sha256,(
        CueEdit('insert',0,1,tick=240,kind='marker',label='Section A'),))
    settings=RehearsalRecipe(midi.sha256,cues,
       ArpeggioOptions(track=1,channel=0),
       ClickTrackOptions(maximum_notes=1 if late_error else 8192))
    recipe=tmp_path/'recipe.json';recipe.write_bytes(encode_rehearsal_recipe(settings))
    return source,recipe,target


def args(src,recipe):
    return [str(src),'--recipe',str(recipe)]


def test_inspect_replays_all_stages_without_publishing(tmp_path,capsys):
    source,recipe,dst=prepare(tmp_path)
    assert main(['inspect',*args(source,recipe)])==0
    data=json.loads(capsys.readouterr().out)
    assert data['output_published'] is False
    assert [s['stage'] for s in data['receipt']['stages']]==[
        'cues','arpeggio','click']
    assert not dst.exists()


def test_publish_exact_source_verified_output(tmp_path,capsys):
    source,recipe,dst=prepare(tmp_path)
    before=source.read_bytes()
    assert main(['render',*args(source,recipe),'--output',str(dst)])==0
    data=json.loads(capsys.readouterr().out)
    assert data['receipt']['output_sha256']==hashlib.sha256(dst.read_bytes()).hexdigest()
    assert data['publication']['output_sha256']==data['receipt']['output_sha256']
    assert source.read_bytes()==before
    assert len(parse_smf(dst.read_bytes()).midi.tracks)==4


def test_late_click_failure_prevents_partial_published_midi(tmp_path,capsys):
    source,recipe,dst=prepare(tmp_path,late_error=True)
    before=source.read_bytes()
    assert main(['render',*args(source,recipe),'--output',str(dst)])==2
    assert dst.exists() is False
    assert source.read_bytes()==before
    assert capsys.readouterr().out==''


def test_repeated_render_bit_identical_with_explicit_overwrite(tmp_path,capsys):
    source,recipe,dst=prepare(tmp_path)
    assert main(['render',*args(source,recipe),'--output',str(dst)])==0
    raw=dst.read_bytes();capsys.readouterr()
    assert main(['render',*args(source,recipe),'--output',str(dst)])==2
    assert dst.read_bytes()==raw
    assert main(['render',*args(source,recipe),'--output',str(dst),'--overwrite'])==0
    assert dst.read_bytes()==raw


def test_stale_source_sha_guard(tmp_path,capsys):
    source,recipe,dst=prepare(tmp_path)
    assert main(['render',*args(source,recipe),'--output',str(dst),
       '--source-sha256','0'*64])==2
    assert not dst.exists()


def test_stale_recipe_sha_guard(tmp_path,capsys):
    source,recipe,dst=prepare(tmp_path)
    assert main(['render',*args(source,recipe),'--output',str(dst),
       '--recipe-sha256','0'*64])==2
    assert not dst.exists()


def test_stale_output_sha_guard(tmp_path,capsys):
    source,recipe,dst=prepare(tmp_path)
    assert main(['render',*args(source,recipe),'--output',str(dst),
       '--output-sha256','0'*64])==2
    assert not dst.exists()


def test_recipe_cannot_alias_source(tmp_path,capsys):
    source,recipe,dst=prepare(tmp_path)
    assert main(['render',*args(source,source),'--output',str(dst)])==2
    assert not dst.exists()


def test_output_cannot_alias_source(tmp_path,capsys):
    source,recipe,dst=prepare(tmp_path);before=source.read_bytes()
    assert main(['render',*args(source,recipe),'--output',str(source),'--overwrite'])==2
    assert source.read_bytes()==before


def test_output_cannot_alias_recipe(tmp_path,capsys):
    source,recipe,dst=prepare(tmp_path);before=recipe.read_bytes()
    assert main(['render',*args(source,recipe),'--output',str(recipe),'--overwrite'])==2
    assert recipe.read_bytes()==before


def test_parent_is_not_created_without_permission(tmp_path,capsys):
    source,recipe,dst=prepare(tmp_path)
    target=tmp_path/'a'/'rehearsal.mid'
    assert main(['render',*args(source,recipe),'--output',str(target)])==2
    assert not target.parent.exists()
    assert main(['render',*args(source,recipe),'--output',str(target),'--create-parent'])==0
    assert target.exists()


def test_existing_file_is_not_clobbered_by_default(tmp_path,capsys):
    source,recipe,dst=prepare(tmp_path);dst.write_bytes(b'preserved')
    assert main(['render',*args(source,recipe),'--output',str(dst)])==2
    assert dst.read_bytes()==b'preserved'


def test_symlinked_output_is_not_followed(tmp_path,capsys):
    source,recipe,dst=prepare(tmp_path);sentinel=tmp_path/'sentinel'
    sentinel.write_bytes(b'intact')
    try:dst.symlink_to(sentinel)
    except OSError:pytest.skip('Symlink unavailable')
    assert main(['render',*args(source,recipe),'--output',str(dst),'--overwrite'])==2
    assert sentinel.read_bytes()==b'intact'


def test_source_hardlink_cannot_be_overwritten(tmp_path,capsys):
    source,recipe,dst=prepare(tmp_path)
    try:os.link(source,dst)
    except OSError:pytest.skip('Hardlinks unavailable')
    assert main(['render',*args(source,recipe),'--output',str(dst),'--overwrite'])==2


def test_noncanonical_recipe_rejected(tmp_path,capsys):
    source,recipe,dst=prepare(tmp_path)
    recipe.write_bytes(recipe.read_bytes()+b'\n')
    assert main(['render',*args(source,recipe),'--output',str(dst)])==2
    assert not dst.exists()


def test_invalid_output_extension_rejected(tmp_path,capsys):
    source,recipe,dst=prepare(tmp_path)
    assert main(['render',*args(source,recipe),
       '--output',str(tmp_path/'bad.json')])==2


def test_inspection_output_does_not_expose_event_payloads(tmp_path,capsys):
    source,recipe,dst=prepare(tmp_path)
    assert main(['inspect',*args(source,recipe)])==0
    body=capsys.readouterr().out
    assert 'MTrk' not in body
    assert 'MThd' not in body


def test_different_source_revision_invalidates_recipe(tmp_path,capsys):
    source,recipe,dst=prepare(tmp_path)
    raw=source.read_bytes()
    source.write_bytes(raw+b'JUNK')
    assert main(['render',*args(source,recipe),'--output',str(dst)])==2
    assert not dst.exists()
