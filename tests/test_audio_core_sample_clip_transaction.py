from dataclasses import replace, asdict
from hashlib import sha256
import json

import numpy as np
import pytest

from sonumio.audio_core.errors import AudioIntegrityError
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_clip_model import AudioClip
from sonumio.audio_core.sample_clip_io import create_clip_bundle, verify_clip_bundle, session_sha256, encode_session
from sonumio.audio_core.sample_clip_transaction import apply_clip_edits, encode_edit_plan, publish_clip_edits
from sonumio.audio_core.sample_clip_cli import main
from test_audio_core_sample_clip import setup, render


def plan(s,*ops): return encode_edit_plan(session_sha256(s),list(ops))


def test_multi_edit_transaction_ledger():
    s,src=setup();digest=session_sha256(s)
    result=apply_clip_edits(s,plan(s,{'op':'split-clip','name':'first','frame':8,'right_name':'tail'},
        {'op':'rename-track','name':'a','destination':'lead'},
        {'op':'move-clip','name':'tail','start':10},
        {'op':'master-gain','gain':.4}))
    assert result.initial_sha256==digest
    assert result.operations[0].before==digest
    assert result.final_sha256==session_sha256(result.session)
    for a,b in zip(result.operations,result.operations[1:]):assert a.after==b.before
    assert next(c for c in result.session.clips if c.name=='tail').track=='lead'
    assert s.clips[0].name=='first' and session_sha256(s)==digest
    assert result.session.assets==s.assets


@pytest.mark.parametrize('op',[
    {'op':'unknown'}, {'op':'delete-clip','name':'missing'}, {'op':'remove-track','name':'a'},
    {'op':'rename-track','name':'a','destination':'b'}, {'op':'master-gain','gain':100},
    {'op':'delete-clip','name':'first','ignored':True}, {'op':'split-clip','name':'first','frame':2,'right_name':'x'},
    {'op':'remove-track','name':'a','remove_clips':1},
])
def test_failed_transaction_has_no_mutation(op):
    s,src=setup();digest=session_sha256(s)
    with pytest.raises(SequenceError):apply_clip_edits(s,plan(s,{'op':'master-gain','gain':.2},op))
    assert session_sha256(s)==digest


def test_track_removal_explicit_and_asset_preservation():
    s,_=setup();out=apply_clip_edits(s,plan(s,{'op':'remove-track','name':'a','remove_clips':True})).session
    assert [t.name for t in out.tracks]==['b'] and all(c.track=='b' for c in out.clips)
    assert out.assets==s.assets


def test_add_and_replace_clip_and_track():
    s,_=setup();c=AudioClip('new','third','source',0,0,4)
    out=apply_clip_edits(s,plan(s,{'op':'add-track','track':{'name':'third'}}, {'op':'add-clip','clip':asdict(c)},
        {'op':'replace-track','track':{'name':'third','gain':.1}}, {'op':'replace-clip','clip':asdict(replace(c,gain=.5))})).session
    assert out.tracks[-1].gain==.1 and out.clips[-1].gain==.5


def test_stale_revision_and_publication_failure(tmp_path):
    s,src=setup();bundle=verify_clip_bundle(create_clip_bundle(s,src));p=tmp_path/'out.zip'
    edits=plan(s,{'op':'master-gain','gain':.2})
    with pytest.raises(AudioIntegrityError):apply_clip_edits(replace(s,master_gain=.1),edits)
    with pytest.raises(AudioIntegrityError):publish_clip_edits(p,bundle,edits,expected_archive_sha256='0'*64)
    with pytest.raises(AudioIntegrityError):publish_clip_edits(p,bundle,edits,expected_archive_sha256=bundle.archive_sha256,expected_output_sha256='0'*64)
    assert not p.exists()
    result,verified=publish_clip_edits(p,bundle,edits,expected_archive_sha256=bundle.archive_sha256)
    assert verified.session==result.session and p.exists()


def invoke(capsys,*args,code=0):
    assert main([str(a) for a in args])==code
    captured=capsys.readouterr()
    if code: assert captured.err and not captured.out;return captured.err
    assert not captured.err
    return json.loads(captured.out)


def test_cli_pack_verify_render_edit(tmp_path,capsys):
    s,src=setup();manifest=tmp_path/'manifest.json';manifest.write_bytes(encode_session(s))
    pcm=tmp_path/'source.f32le';pcm.write_bytes(src['source'].samples.astype('<f4').tobytes())
    bundle=tmp_path/'session.zip';summary=invoke(capsys,'pack',manifest,'--source',f'source={pcm}','--output',bundle)
    checked=invoke(capsys,'verify',bundle,'--expected-sha256',summary['archive_sha256']);assert checked=={k:v for k,v in summary.items() if k!='output'}
    estimate=invoke(capsys,'estimate',bundle,'--track','a','--start',3,'--stop',8);assert estimate['budget']['frames']==5
    output=tmp_path/'render.f32le';receipt=invoke(capsys,'render',bundle,'--start',3,'--stop',8,'--output',output)
    assert receipt['output_sha256']==sha256(output.read_bytes()).hexdigest()
    np.testing.assert_array_equal(np.frombuffer(output.read_bytes(),dtype='<f4'),render(s,src).audio.samples[0,3:8])
    extracted=tmp_path/'extracted.json';invoke(capsys,'manifest',bundle,'--output',extracted);assert extracted.read_bytes()==manifest.read_bytes()
    edits=tmp_path/'edit.json';edits.write_bytes(plan(s,{'op':'master-gain','gain':.2}));edited=tmp_path/'edited.zip'
    result=invoke(capsys,'edit',bundle,edits,'--expected-sha256',summary['archive_sha256'],'--output',edited)
    assert result['edit']['final_sha256']!=summary['session_sha256']


def test_cli_refuses_alias_and_bad_digest(tmp_path,capsys):
    s,src=setup();bundle=tmp_path/'source.zip';bundle.write_bytes(create_clip_bundle(s,src))
    old=bundle.read_bytes();invoke(capsys,'manifest',bundle,'--output',bundle,'--overwrite',code=2);assert bundle.read_bytes()==old
    out=tmp_path/'audio.f32le';invoke(capsys,'render',bundle,'--output',out,'--expected-output-sha256','0'*64,code=2);assert not out.exists()
