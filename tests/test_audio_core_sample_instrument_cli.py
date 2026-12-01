"""Local instrument CLI workflows using real portable archives and WAV assets."""
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from sonumio.audio_core.sample_instrument_authoring import MultisamplePlan, SampleCapture
from sonumio.audio_core.sample_instrument_authoring_io import InstrumentAuthoringPlan, parse_instrument_authoring
from sonumio.audio_core.sample_instrument_bundle import read_instrument_bundle
from sonumio.audio_core.sample_instrument_cli import main
from sonumio.audio_core.sample_instrument_edit import FORMAT
from sonumio.audio_core.sample_instrument_io import InstrumentProject, encode_score
from sonumio.audio_core.sample_instrument_model import InstrumentPart
from sonumio.audio_core.sample_sequence_bundle import read_bundle
from sonumio.audio_core.sample_sequence_project import SourceIdentity, _json
from sonumio.audio_core.waveio import encode_wav_bytes, decode_wav_bytes
from test_audio_core_sample_instrument_bundle import project_fixture
from test_audio_core_sample_instrument_generate import plan
from dataclasses import replace


def invoke(capsys, *args):
    rc = main([str(arg) for arg in args])
    output = capsys.readouterr()
    assert rc == 0, output.err
    assert not output.err
    return json.loads(output.out)


def fail(capsys, *args):
    assert main([str(arg) for arg in args]) == 2
    output = capsys.readouterr()
    assert not output.out
    assert output.err.startswith('sample instrument failed:')
    return output.err


@pytest.fixture
def files(tmp_path):
    project, sources = project_fixture()
    wav = tmp_path/'source.wav'; wav.write_bytes(encode_wav_bytes(sources['src']))
    decoded = decode_wav_bytes(wav.read_bytes())
    assert SourceIdentity.from_audio('src', decoded)==project.bank.assets[0]
    manifest=tmp_path/'project.json';manifest.write_bytes(project.encode())
    score=tmp_path/'score.json';score.write_bytes(encode_score(project.score))
    return project, wav, manifest, score, tmp_path/'project.zip'


def test_module_entrypoint_is_executable():
    result=subprocess.run([sys.executable,'-m','sonumio.audio_core.sample_instrument_cli','--help'],
        capture_output=True,text=True,check=True,env={**os.environ,'PYTHONPATH':str(Path(__file__).parents[1]/'src')})
    assert 'inspect-generation' in result.stdout and 'flatten' in result.stdout


def test_complete_pack_render_replay_and_flatten(tmp_path,files,capsys):
    project,wav,manifest,_,bundle=files
    inspected=invoke(capsys,'inspect-source',wav,'--name','src')
    assert inspected['source']==asdict(project.bank.assets[0])
    packed=invoke(capsys,'pack',manifest,'--source',f'src={wav}','--output',bundle)
    verified=invoke(capsys,'verify',bundle,'--expected-sha256',packed['archive_sha256'],'--render','--voices')
    assert verified['render']['master']['peak']>0
    assert verified['timeline']['voice_count']==1
    out=tmp_path/'out.wav'
    streamed=invoke(capsys,'render',bundle,'--output',out,'--bits',16,'--start',1,'--stop',9,'--block-frames',3)
    assert streamed['wav_sha256']==sha256(out.read_bytes()).hexdigest()
    assert streamed['frames']==8
    archive=tmp_path/'render.zip'
    created=invoke(capsys,'archive',bundle,'--part','main','--encoding','float32','--output',archive)
    assert created['manifest']['options']['parts']==['main']
    checked=invoke(capsys,'verify-archive',archive,'--bundle',bundle)
    assert checked['render_replay_verified']
    selected=tmp_path/'part.f32le'
    picked=invoke(capsys,'select',archive,'--part','main','--output',selected)
    assert picked['record']['sha256']==sha256(selected.read_bytes()).hexdigest()
    original=read_instrument_bundle(bundle).prepare().render(retain_parts=('main',))
    np.testing.assert_array_equal(np.frombuffer(selected.read_bytes(),dtype='<f4'),original.parts['main'].samples[0])
    flat=tmp_path/'flat.zip'
    invoke(capsys,'flatten',bundle,'--track','master=','--output',flat)
    np.testing.assert_array_equal(read_bundle(flat).render().audio.samples,original.audio.samples)


def test_authoring_plan_and_wav_capture_cli(tmp_path,files,capsys):
    _,wav,_,score,bundle=files
    plan=InstrumentAuthoringPlan((MultisamplePlan('patch',(SampleCapture('zone','src',60,100,0,16),),key_low=48,key_high=72),))
    raw=plan.encode();assert parse_instrument_authoring(raw)==plan
    path=tmp_path/'author.json';path.write_bytes(raw)
    invoke(capsys,'author',path,score,'--source',f'src={wav}','--sample-rate',8000,'--channels',1,'--output',bundle)
    coverage=invoke(capsys,'coverage',bundle,'--program','patch','--key-low',48,'--key-high',72,'--spans')
    assert coverage['programs'][0]['gap_cells']==0
    assert coverage['programs'][0]['covered_cells']==25*127
    assert coverage['programs'][0]['spans'] == []


def test_original_generation_cli(tmp_path,files,capsys):
    project,_,_,score,bundle=files
    score.write_bytes(encode_score(replace(project.score,parts=(InstrumentPart('main','generated'),))))
    p=tmp_path/'gen.json';p.write_bytes(plan().encode())
    preflight=invoke(capsys,'inspect-generation',p)
    assert not preflight['pcm_generated'] and len(preflight['captures'])==2
    result=invoke(capsys,'generate',p,score,'--output',bundle,'--channels',1)
    assert result['generation']['original_procedural_pcm']
    assert result['assets']==2
    assert read_instrument_bundle(bundle).prepare().render().audio.frames==24


def test_edit_and_lossless_source_rename_cli(tmp_path,files,capsys):
    project,wav,manifest,_,bundle=files
    invoke(capsys,'pack',manifest,'--source',f'src={wav}','--output',bundle)
    edits=tmp_path/'edits.json';edits.write_bytes(_json({'format':FORMAT,'expected_sha256':project.sha256,
        'operations':[{'op':'update-note','name':'note','changes':{'velocity':80}}]}))
    updated=tmp_path/'updated.zip'
    invoke(capsys,'edit',bundle,edits,'--output',updated)
    assert read_instrument_bundle(updated).project.score.notes[0].velocity==80
    renamed=tmp_path/'renamed.zip'
    invoke(capsys,'asset-edit',updated,'rename','--source-name','src','--destination-name','renamed',
        '--expected-asset-sha256',project.bank.assets[0].sha256,'--output',renamed)
    b=read_instrument_bundle(renamed)
    assert set(b.sources)=={'renamed'}
    np.testing.assert_array_equal(b.prepare().render().audio.samples,read_instrument_bundle(updated).prepare().render().audio.samples)


def test_invalid_input_never_publishes_or_overwrites(tmp_path,files,capsys):
    project,wav,manifest,_,bundle=files
    fail(capsys,'pack',manifest,'--output',bundle)
    fail(capsys,'pack',manifest,'--source',f'src={wav}','--output',bundle,'--expected-output-sha256','0'*64)
    assert not bundle.exists()
    invoke(capsys,'pack',manifest,'--source',f'src={wav}','--output',bundle)
    old=bundle.read_bytes()
    fail(capsys,'pack',manifest,'--source',f'src={wav}','--output',bundle)
    assert bundle.read_bytes()==old
    fail(capsys,'render',bundle,'--output',bundle,'--overwrite')
    assert bundle.read_bytes()==old
    out=tmp_path/'out.wav'
    fail(capsys,'render',bundle,'--start',2,'--output',out)
    fail(capsys,'render',bundle,'--part','bad','--output',out)
    assert not out.exists()
    fail(capsys,'verify-archive',bundle,'--expected-source-sha256','0'*64)
    fail(capsys,'asset-edit',bundle,'deduplicate','--source-name','src','--output',tmp_path/'other.zip')


def test_midi_cli_roundtrip_and_checksum_guards(tmp_path,files,capsys):
    from sonumio.audio_core.sample_instrument_midi import MidiPartBinding,InstrumentMidiOptions
    from sonumio.audio_core.sample_instrument_midi_import import MidiImportBinding,MidiImportOptions
    from sonumio.audio_core.sample_instrument_midi_io import encode_midi_options,parse_midi_export_options,parse_midi_import_options
    project,wav,manifest,_,bundle=files
    invoke(capsys,'pack',manifest,'--source',f'src={wav}','--output',bundle)
    export=InstrumentMidiOptions((MidiPartBinding('main',3,7),))
    mapping=tmp_path/'export.json';mapping.write_bytes(encode_midi_options(export))
    assert parse_midi_export_options(mapping.read_bytes())==export
    midi=tmp_path/'score.mid'
    fail(capsys,'midi-export',bundle,mapping,'--output',midi,'--expected-output-sha256','0'*64)
    assert not midi.exists()
    result=invoke(capsys,'midi-export',bundle,mapping,'--output',midi)
    assert result['wire_verified'] and result['midi_sha256']==sha256(midi.read_bytes()).hexdigest()
    options=MidiImportOptions((MidiImportBinding(1,3,'main','patch',7),),render=project.options)
    import_map=tmp_path/'import.json';import_map.write_bytes(encode_midi_options(options))
    assert parse_midi_import_options(import_map.read_bytes())==options
    imported=tmp_path/'imported.zip'
    result=invoke(capsys,'midi-import',bundle,midi,import_map,'--output',imported,'--expected-midi-sha256',result['midi_sha256'])
    assert result['midi']['max_timing_drift_us']==0
    np.testing.assert_array_equal(read_instrument_bundle(imported).prepare().render().audio.samples,
                                  read_instrument_bundle(bundle).prepare().render().audio.samples)


def test_pattern_compile_cli_creates_portable_score(tmp_path,capsys):
    from sonumio.audio_core.sample_instrument_pattern_io import encode_instrument_patterns
    from sonumio.audio_core.sample_instrument_io import parse_score
    from test_audio_core_sample_instrument_pattern import arrangement
    plan=arrangement();path=tmp_path/'pattern.json';path.write_bytes(encode_instrument_patterns(plan))
    output=tmp_path/'score.json'
    result=invoke(capsys,'compile-patterns',path,'--output',output,'--origins')
    assert result['expanded_note_count']==len(result['note_origins'])==6
    assert len(parse_score(output.read_bytes()).notes)==6
    assert result['score_sha256']==sha256(output.read_bytes()).hexdigest()
