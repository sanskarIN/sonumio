"""Cross-module regression tests for the local sequencer production workflow."""
from hashlib import sha256
import json
import zipfile

import numpy as np
import pytest

from sonumio.audio_core.contracts import make_buffer
from sonumio.audio_core.dither import QuantizationSettings
from sonumio.audio_core.sample_musical_grid import encode_grid_score
from sonumio.audio_core.sample_preview_batch import BatchPlan, PreviewJob, encode_batch_plan, select_batch_job
from sonumio.audio_core.sample_preview_export import ExportSettings, verify_preview_archive
from sonumio.audio_core.sample_preview_io import encode_preview_options
from sonumio.audio_core.sample_project_cli import main
from sonumio.audio_core.sample_project_edit import project_digest
from sonumio.audio_core.sample_sequence_bundle import read_bundle
from sonumio.audio_core.sample_sequence_preview import FrameRegion, PreviewOptions, prepare_project_preview
from sonumio.audio_core.sample_transport_script import TransportOperation, TransportScript, encode_transport_script
from sonumio.audio_core.waveio import encode_wav_bytes, decode_wav_bytes
from test_audio_core_sample_musical_grid import score_fixture
from test_audio_core_sample_project_edit import transaction


def invoke(capsys, *args):
    assert main([str(arg) for arg in args]) == 0
    out = capsys.readouterr()
    assert not out.err
    return json.loads(out.out)


def reject(capsys, *args):
    assert main([str(arg) for arg in args]) == 2
    out = capsys.readouterr()
    assert not out.out
    assert 'sample project failed:' in out.err


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def author_grid(tmp_path, capsys):
    score = score_fixture()
    score_path = tmp_path / 'score.json'
    score_path.write_bytes(encode_grid_score(score))
    source_path = tmp_path / 'kit.wav'
    source = make_buffer(np.array([.25,-.25,.5,-.5,.75,-.75],dtype=np.float32),8000)
    source_path.write_bytes(encode_wav_bytes(source))
    draft = {'format':'sonumio-sample-project-draft-v1', 'score':json.loads(score_path.read_bytes()),
             'sources':[{'name':'kit'}], 'tracks':[{'name':'drums','source':'kit','recipe':{'mode':'equal','count':3}}],
             'routes':[{'placement':'main','track':'drums'},{'placement':'finish','track':'drums'}], 'channels':1}
    draft_path = tmp_path/'draft.json'
    draft_path.write_text(json.dumps(draft))
    project_path = tmp_path/'original.zip'
    report = invoke(capsys,'author',draft_path,'--source',f'kit={source_path}','--output',project_path)
    assert report['archive_sha256']==digest(project_path)
    assert report['frames']==64000 and report['events']==12
    bundle=read_bundle(project_path,expected_sha256=digest(project_path))
    np.testing.assert_array_equal(bundle.sources['kit'].samples,source.samples)
    source_path.unlink()
    return score_path,project_path,bundle


def test_grid_to_edit_history_batch_preview_and_transport(tmp_path,capsys):
    score,original,bundle=author_grid(tmp_path,capsys)
    original_sha=digest(original)
    original_render=bundle.render().audio.samples
    verified=invoke(capsys,'verify',original,'--expected-sha256',original_sha,'--compile','--timeline','--render')
    assert verified['source_pcm_verified'] and verified['compiled']['events']==12
    root=tmp_path/'history-root.zip'
    initial=invoke(capsys,'history-init',original,'--output',root,'--note','Initial score')
    edit=tmp_path/'edit.json'
    edit.write_bytes(transaction(bundle.project,{'op':'track-gain','track':'drums','gain':.5}))
    edited_path=tmp_path/'edited.zip'
    invoke(capsys,'edit',original,edit,'--output',edited_path,'--expected-sha256',original_sha)
    edited=read_bundle(edited_path)
    np.testing.assert_array_equal(edited.render().audio.samples,original_render*.5)
    assert digest(original)==original_sha
    comparison=invoke(capsys,'compare',original,edited_path,'--region','0','64000')
    assert comparison['pcm_compared'] and comparison['pcm']['differing_frames']>0
    assert comparison['pcm']['full_output_compared']
    assert comparison['pcm']['before_pcm_sha256']!=comparison['pcm']['after_pcm_sha256']
    history=tmp_path/'history-next.zip'
    report=invoke(capsys,'history-commit',root,edited_path,'--output',history,'--expected-head',initial['head'])
    assert report['head']!=initial['head']
    exported=tmp_path/'revision.zip'
    invoke(capsys,'history-export',history,'--output',exported)
    assert exported.read_bytes()==edited_path.read_bytes()
    prior=tmp_path/'history-undo.zip'
    invoke(capsys,'history-switch',history,'--undo','--output',prior)
    restored=tmp_path/'restored.zip'
    invoke(capsys,'history-export',prior,'--output',restored)
    assert restored.read_bytes()==original.read_bytes()
    options=PreviewOptions(FrameRegion(0,10000),retain_stems=True)
    opts=tmp_path/'preview.json';opts.write_bytes(encode_preview_options(options))
    archive=tmp_path/'preview.zip'
    invoke(capsys,'preview',exported,opts,'--output',archive,'--bits','24')
    checked=verify_preview_archive(archive.read_bytes(),replay_bundle=edited)
    assert checked.replay_verified
    assert len(checked.manifest.records)==2
    plan=BatchPlan(edited.archive_sha256,project_digest(edited.project),(
        PreviewJob('opening',options,ExportSettings(bits=24)),
        PreviewJob('ending',PreviewOptions(FrameRegion(32000,40000)),ExportSettings(bits=16))))
    plan_path=tmp_path/'batch.json';plan_path.write_bytes(encode_batch_plan(plan))
    batch=tmp_path/'batch.zip'
    invoke(capsys,'batch-preview',exported,plan_path,'--output',batch)
    assert select_batch_job(batch.read_bytes(),'opening')==archive.read_bytes()
    verified=invoke(capsys,'verify-batch',batch,'--project',exported)
    assert verified['all_wav_checksums_verified']
    audition=tmp_path/'audition.json'
    ops=(TransportOperation('play'),TransportOperation('pull',frames=10000))
    audition.write_bytes(encode_transport_script(TransportScript(edited.archive_sha256,ops)))
    audio=tmp_path/'audition.wav'
    invoke(capsys,'transport',exported,opts,audition,'--output',audio,'--bits','24')
    with zipfile.ZipFile(archive) as z:
        assert z.read('master.wav')==audio.read_bytes()
    meter=invoke(capsys,'waveform',exported,opts,'--bins','12','--summary-only')
    assert meter['master']['region']=={'start':0,'stop':10000}
    click=tmp_path/'click.wav'
    invoke(capsys,'metronome',score,'--sample-rate','8000','--region','0','10000','--output',click)
    assert decode_wav_bytes(click.read_bytes()).frames==10000
    assert digest(original)==original_sha
    assert not list(tmp_path.glob('.sonumio-project-*'))


def test_stale_transactions_and_replay_never_publish(tmp_path,capsys):
    _,original,bundle=author_grid(tmp_path,capsys)
    first=tmp_path/'first.json'
    first.write_bytes(transaction(bundle.project,{'op':'master-gain','gain':.25}))
    edited_path=tmp_path/'edited.zip'
    invoke(capsys,'edit',original,first,'--output',edited_path)
    dest=tmp_path/'refused.zip'
    reject(capsys,'edit',edited_path,first,'--output',dest)
    assert not dest.exists()
    opts=tmp_path/'preview.json';opts.write_bytes(encode_preview_options(PreviewOptions(FrameRegion(0,4000))))
    archive=tmp_path/'preview.zip'
    invoke(capsys,'preview',original,opts,'--output',archive)
    original_archive=archive.read_bytes()
    reject(capsys,'verify-preview',archive,'--project',edited_path)
    assert archive.read_bytes()==original_archive
    script=tmp_path/'script.json'
    script.write_bytes(encode_transport_script(TransportScript(bundle.archive_sha256,
        (TransportOperation('play'),TransportOperation('pull',frames=4000)))))
    audio=tmp_path/'refused.wav'
    reject(capsys,'transport',edited_path,opts,script,'--output',audio)
    assert not audio.exists()
    root=tmp_path/'root.zip'
    invoke(capsys,'history-init',original,'--output',root)
    reject(capsys,'history-commit',root,edited_path,'--expected-head','0'*64,'--output',dest)
    assert not dest.exists()
    assert not list(tmp_path.glob('.sonumio-project-*'))


@pytest.mark.parametrize('bits',[8,16,24,32])
def test_transport_and_preview_agree_with_independent_pcm_encoding(tmp_path,capsys,bits):
    _,original,bundle=author_grid(tmp_path,capsys)
    options=PreviewOptions(FrameRegion(3990,4050))
    opts=tmp_path/'options.json';opts.write_bytes(encode_preview_options(options))
    script=tmp_path/'script.json'
    ops=(TransportOperation('play'),TransportOperation('pull',frames=17),TransportOperation('pull',frames=43))
    script.write_bytes(encode_transport_script(TransportScript(bundle.archive_sha256,ops)))
    audition=tmp_path/'audition.wav'
    invoke(capsys,'transport',original,opts,script,'--bits',bits,'--output',audition)
    expected=prepare_project_preview(bundle.project,bundle.sources,options).render().audio
    assert audition.read_bytes()==encode_wav_bytes(expected,settings=QuantizationSettings(bits=bits))
    preview=tmp_path/'preview.zip'
    invoke(capsys,'preview',original,opts,'--bits',bits,'--output',preview)
    with zipfile.ZipFile(preview) as z:
        assert z.read('master.wav')==audition.read_bytes()
