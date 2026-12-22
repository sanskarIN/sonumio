"""Runs the production rendering pipeline through an actual subprocess and reads WAV."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import wave

import pytest

from sonumio.audio_core.polyphonic_synthesis_io import FORMAT


def launch(plan, out, *more):
    env=dict(os.environ)
    env['PYTHONPATH']=str(Path(__file__).resolve().parents[1]/'src')
    return subprocess.run([sys.executable,'-m','sonumio.audio_core.polyphonic_cli',str(plan),
                           '--output',str(out),*more],env=env,capture_output=True,text=True,timeout=30)


def score():
    return {'format':FORMAT,'settings':{'sample_rate':24000,'polyphony':2,'channels':2,
        'gain_mode':'score','bandlimit_mode':'adaptive'},'notes':[
        {'identity':'a','start':0,'stop':1200,'key':72,'instrument':'pluck','pan':-.4,
         'expression_curve':[{'frame':0,'level':.2},{'frame':300,'level':1.}]},
        {'identity':'b','start':300,'stop':1600,'key':67,'instrument':'pad',
         'pitch_curve':[{'frame':0,'cents':-70},{'frame':240,'cents':250}]}]}


def test_subprocess_end_to_end_wav_and_hash(tmp_path):
    plan=tmp_path/'score.json'; out=tmp_path/'poly.wav'
    plan.write_text(json.dumps(score()),encoding='utf8')
    first=launch(plan,out,'--block-frames','127')
    assert first.returncode==0,first.stderr
    report=json.loads(first.stdout)
    assert report['model_inference'] is False and report['frames']>=1600
    import hashlib
    assert report['sha256']==hashlib.sha256(out.read_bytes()).hexdigest()
    with wave.open(str(out),'rb') as audio:
        assert (audio.getframerate(),audio.getnchannels(),audio.getsampwidth())==(24000,2,3)
        assert audio.getnframes()==report['frames']
        assert len(audio.readframes(audio.getnframes()))==report['frames']*6
    old=out.read_bytes()
    second=launch(plan,out,'--block-frames','1')
    assert second.returncode==2 and not second.stdout and out.read_bytes()==old
    third=launch(plan,out,'--overwrite','--block-frames','1','--expected-output-sha256',report['sha256'])
    assert third.returncode==0,third.stderr
    assert out.read_bytes()==old


@pytest.mark.parametrize('case', ['not-found','malformed','checksum','wrong-hash','invalid-block','missing-parent','source=dest'])
def test_failure_atomic_does_not_replace_output(tmp_path,case):
    plan=tmp_path/'score.json';out=tmp_path/'out.wav';out.write_bytes(b'ORIGINAL DATA')
    plan.write_text(json.dumps(score()),encoding='utf8')
    args=()
    if case=='not-found': plan=tmp_path/'no-score.json'
    if case=='malformed': plan.write_text('not-json')
    if case=='checksum': args=('--expected-output-sha256','zzzz')
    if case=='wrong-hash': args=('--expected-output-sha256','f'*64)
    if case=='invalid-block': args=('--block-frames','999999999')
    if case=='missing-parent': out=tmp_path/'missing'/'out.wav'
    if case=='source=dest': out=plan
    p=launch(plan,out,'--overwrite',*args)
    assert p.returncode==2 and p.stderr and not p.stdout
    assert (tmp_path/'out.wav').read_bytes()==b'ORIGINAL DATA'


def test_standalone_help(tmp_path):
    p=subprocess.run([sys.executable,'-m','sonumio.audio_core.polyphonic_cli','--help'],
                      env={**os.environ,'PYTHONPATH':str(Path(__file__).resolve().parents[1]/'src')},
                      capture_output=True,text=True,timeout=10)
    assert p.returncode==0 and '--block-frames' in p.stdout and 'polyphonic DSP' in p.stdout


def test_cli_rejects_symlink_source_and_destination(tmp_path):
    plan=tmp_path/'actual.json';out=tmp_path/'out.wav'
    plan.write_text(json.dumps(score()),encoding='utf8')
    link=tmp_path/'linked.json'
    try:
        link.symlink_to(plan)
    except (OSError,NotImplementedError):
        pytest.skip('symlinks unsupported by test environment')
    denied=launch(link,out)
    assert denied.returncode==2 and 'non-symlink' in denied.stderr and not out.exists()
    target=tmp_path/'outside-sentinel.wav';target.write_bytes(b'KEEP')
    out.symlink_to(target)
    denied=launch(plan,out,'--overwrite')
    assert denied.returncode==2 and target.read_bytes()==b'KEEP'
    assert out.is_symlink()
