from dataclasses import replace
import json

import numpy as np
import pytest

from sonumio.audio_core.errors import AudioIntegrityError, AudioLimitError
from sonumio.audio_core.sample_mix_render import PreparedMix
from sonumio.audio_core.sample_mix_transport import (
    AuditionLimits, MixAuditionScript, MixTransport, parse_mix_audition, run_mix_audition,
)
from sonumio.audio_core.sample_project_cli import main
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_bundle import create_bundle
from sonumio.audio_core.sample_sequence_preview import FrameRegion
from sonumio.audio_core.sample_transport_script import TransportOperation as Op
from sonumio.audio_core.waveio import decode_wav_bytes
from test_audio_core_sample_mix_archive import fixture


def prepare(block=5, region=FrameRegion(0, 13)):
    bundle, recipe = fixture()
    recipe = replace(recipe, options=replace(recipe.options, block_frames=block, region=region))
    return bundle, recipe, PreparedMix(bundle.project, bundle.sources, recipe.graph, recipe.options)


@pytest.mark.parametrize('cache',[0,24,1024])
@pytest.mark.parametrize('block',[1,5,9])
def test_seek_loop_exact_causal_samples(cache,block):
    _, _, mix=prepare(block,FrameRegion(2,13))
    whole=mix.render()
    transport=MixTransport(mix,AuditionLimits(cache_bytes=cache,cache_blocks=2))
    transport.play()
    first=transport.pull(4)
    np.testing.assert_array_equal(first.audio.samples,whole.audio.samples[:,:4])
    transport.set_loop(FrameRegion(4,7),reposition=True)
    transport.seek(5)
    packet=transport.pull(11)
    indices=np.array([5,6,4,5,6,4,5,6,4,5,6])-2
    np.testing.assert_array_equal(packet.audio.samples,whole.audio.samples[:,indices])
    for stem,(name,audio) in zip(packet.stems,whole.nodes):
        assert stem.name==name
        np.testing.assert_array_equal(stem.audio.samples,audio.samples[:,indices])
    assert transport.snapshot.cursor==4
    assert transport.snapshot.loop_wraps==4
    assert transport.cache_report.cached_bytes<=cache
    assert transport.cache_report.cached_blocks<=2


def test_cache_repeated_seek_and_clear():
    _,_,mix=prepare()
    t=MixTransport(mix)
    t.play()
    first=t.pull(5)
    initial=t.cache_report
    assert initial.processed_frames==5
    t.seek(0)
    np.testing.assert_array_equal(t.pull(5).audio.samples,first.audio.samples)
    assert t.cache_report.hits==1
    assert t.cache_report.work_units==initial.work_units
    snapshot=t.snapshot
    t.clear_cache()
    assert t.snapshot==snapshot
    assert t.cache_report.cached_bytes==0
    t.seek(0)
    np.testing.assert_array_equal(t.pull(5).audio.samples,first.audio.samples)
    assert t.cache_report.processed_frames==10


def test_prefix_work_charged_before_first_yield():
    _,_,mix=prepare(region=FrameRegion(8,13))
    t=MixTransport(mix)
    t.play()
    assert t.pull(1).audio.frames==1
    assert t.cache_report.processed_frames==10


def test_budget_failure_preserves_cursor():
    _,_,mix=prepare()
    per_frame=mix.budget.work_units//mix.budget.processing_frames+2
    t=MixTransport(mix,AuditionLimits(pull_work=per_frame*5,session_work=per_frame*10))
    t.play()
    before=t.snapshot
    with pytest.raises(AudioLimitError,match='replay work'):
        t.pull(9)
    assert t.snapshot==before
    assert t.cache_report.processed_frames==5
    assert t.pull(9).audio.frames==9
    before=t.snapshot
    with pytest.raises(AudioLimitError):
        t.pull(4)
    assert t.snapshot==before


def test_uncached_backward_seek_replays_prefix():
    _,_,mix=prepare()
    t=MixTransport(mix,AuditionLimits(cache_bytes=0))
    t.play()
    t.seek(11)
    last=t.pull(2)
    assert t.cache_report.processed_frames==13
    assert t.pull(1) is None
    t.seek(11)
    t.play()
    np.testing.assert_array_equal(t.pull(2).audio.samples,last.audio.samples)
    assert t.cache_report.restarts==1
    assert t.cache_report.processed_frames==26


@pytest.mark.parametrize('limits',[{'cache_bytes':-1},{'cache_blocks':0},{'pull_work':0},{'session_work':1},{'cache_bytes':True}])
def test_limits_reject_bad_values(limits):
    with pytest.raises(SequenceError):
        AuditionLimits(**limits)


def script_fixture():
    b,r,m=prepare()
    script=MixAuditionScript(b.archive_sha256,r.sha256,(Op('play'),Op('pull',frames=4),
        Op('pause'),Op('pull',frames=2),Op('seek',frame=1),Op('loop',region=FrameRegion(1,4)),
        Op('play'),Op('pull',frames=6),Op('clear-loop'),Op('stop')))
    return b,r,m,script


def test_script_roundtrip_receipts_and_pcm():
    b,r,m,s=script_fixture()
    assert parse_mix_audition(s.encode())==s
    result=run_mix_audition(b,r,s)
    expected=m.render()
    indices=[0,1,2,3,1,2,3,1,2,3]
    np.testing.assert_array_equal(result.audio.samples,expected.audio.samples[:,indices])
    for stem,(_,audio) in zip(result.stems,expected.nodes):
        np.testing.assert_array_equal(stem.audio.samples,audio.samples[:,indices])
    assert result.final_state.state=='paused'
    assert result.final_state.cursor==0
    assert result.final_state.emitted_frames==10
    assert result.receipts[3].packet is None
    assert not result.as_dict()['hardware_playback']
    assert result.as_dict()==run_mix_audition(b,r,s).as_dict()


@pytest.mark.parametrize('key',['bundle_sha256','recipe_sha256'])
def test_script_identity(key):
    b,r,_,s=script_fixture()
    with pytest.raises(AudioIntegrityError):
        run_mix_audition(b,r,replace(s,**{key:'0'*64}))


def test_no_pcm_if_paused():
    b,r,_,s=script_fixture()
    result=run_mix_audition(b,r,replace(s,operations=(Op('pull',frames=3),)))
    assert result.audio is None and result.stems==()
    assert result.as_dict()['master'] is None


def test_script_reports_failed_operation_index():
    b,r,_,s=script_fixture()
    with pytest.raises(SequenceError,match='operation 1'):
        run_mix_audition(b,r,replace(s,operations=(Op('play'),Op('seek',frame=100))))


def test_cli_audition(tmp_path,capsys):
    b,r,_,s=script_fixture()
    source=tmp_path/'source.zip';source.write_bytes(create_bundle(b.project,b.sources))
    recipe=tmp_path/'recipe.json';recipe.write_bytes(r.encode())
    script=tmp_path/'script.json';script.write_bytes(s.encode())
    output=tmp_path/'audition.wav'
    assert main(['mix-audition',str(source),str(recipe),str(script),'--output',str(output),'--node','a'])==0
    report=json.loads(capsys.readouterr().out)
    assert report['wav']['node']=='a'
    assert decode_wav_bytes(output.read_bytes()).frames==10
