from dataclasses import replace
import json

import numpy as np
import pytest

from sonumio.audio_core.contracts import AudioLayout, make_buffer
from sonumio.audio_core.errors import AudioContractError, AudioLimitError
from sonumio.audio_core.sample_preview_io import encode_preview_options
from sonumio.audio_core.sample_preview_waveform import WaveformAccumulator, WaveformPlan, inspect_project_waveforms, inspect_waveform
from sonumio.audio_core.sample_project_cli import main
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_bundle import create_bundle, verify_bundle
from sonumio.audio_core.sample_sequence_preview import FrameRegion, GainCurve, GainPoint, PreviewOptions, TrackControl, prepare_project_preview
from test_audio_core_sample_sequence_project import project_fixture


def test_exact_bin_geometry_and_sample_statistics():
    values = np.array([-.5, 1., -1.5, 0., .25, -.25, 1., -1., .5, .5], dtype=np.float32)
    audio = make_buffer(values, 8000)
    report = inspect_waveform(audio, 3, start_frame=100)
    assert [(b.start_frame,b.stop_frame) for b in report.bins] == [(100,103),(103,106),(106,110)]
    assert report.bins[0].channels[0].peak_frame == 102
    assert report.bins[0].channels[0].overrange_samples == 1
    assert report.bins[0].channels[0].rail_samples == 1
    assert report.channels[0].sign_changes == 6
    assert report.channels[0].rail_samples == 3
    assert report.channels[0].minimum == -1.5 and report.channels[0].maximum == 1.
    assert report.channels[0].dc_mean == pytest.approx(values.astype(np.float64).mean())
    assert report.channels[0].rms == pytest.approx(np.sqrt(np.mean(values.astype(np.float64)**2)))
    assert report.bins[0].stereo is None
    assert not report.as_dict()["true_peak_measured"]
    assert "bins" not in report.as_dict(include_bins=False)


@pytest.mark.parametrize("mode,expected", [("same", 1.), ("opposite", -1.), ("constant", None)])
def test_stereo_correlation_and_mid_side(mode, expected):
    a = np.array([-.25,.5,-.5,.25], dtype=np.float32)
    b = a if mode == "same" else -a if mode == "opposite" else np.ones_like(a)
    audio = make_buffer(np.stack((a,b)),8000)
    stereo = inspect_waveform(audio,1).bins[0].stereo
    if expected is None:
        assert stereo.correlation is None
    else:
        assert stereo.correlation == pytest.approx(expected)
    assert stereo.mid_rms == pytest.approx(np.sqrt(np.mean(((a+b)/2)**2)))
    assert stereo.side_rms == pytest.approx(np.sqrt(np.mean(((a-b)/2)**2)))
    assert stereo.difference_rms == pytest.approx(np.sqrt(np.mean((a-b)**2)))


@pytest.mark.parametrize("bins", [1, 3, 17, 200])
@pytest.mark.parametrize("block", [1, 17, 4095, 4096, 4097, 10000])
def test_partition_invariance_across_analysis_packets(bins,block):
    rng = np.random.default_rng(6)
    values = rng.uniform(-2.,2.,(2,8201)).astype(np.float32)
    audio = make_buffer(values,8000)
    expected = inspect_waveform(audio,bins,start_frame=101)
    meter = WaveformAccumulator(8000,2,WaveformPlan(FrameRegion(101,101+audio.frames),bins))
    for i in range(0,audio.frames,block):
        meter.push(101+i,make_buffer(values[:,i:i+block],8000))
    actual = meter.finish()
    assert actual == expected
    assert meter.finish() is actual


def test_stream_validates_geometry_and_contiguity_before_mutation():
    meter = WaveformAccumulator(8000,1,WaveformPlan(FrameRegion(10,14),2))
    audio = make_buffer(np.ones(2,dtype=np.float32),8000)
    with pytest.raises(AudioContractError,match="incomplete"):
        meter.finish()
    with pytest.raises(AudioContractError,match="contiguous"):
        meter.push(11,audio)
    with pytest.raises(AudioContractError,match="geometry"):
        meter.push(10,make_buffer(audio.samples,16000))
    with pytest.raises(AudioContractError,match="geometry"):
        meter.push(10,make_buffer(np.ones((2,2),dtype=np.float32),8000))
    with pytest.raises(AudioContractError,match="exceeds"):
        meter.push(10,make_buffer(np.ones(5,dtype=np.float32),8000))
    assert meter.position == 10
    meter.push(10,audio)
    meter.push(12,audio)
    assert meter.finish().channels[0].peak_frame == 10
    with pytest.raises(AudioContractError,match="complete"):
        meter.push(14,audio)


def test_prepared_project_blocks_match_full_preview_and_compile_once(monkeypatch):
    project,sources=project_fixture()
    options=PreviewOptions(FrameRegion(0,8000),(TrackControl("first",gain=.8,curve=GainCurve((GainPoint(0,0),GainPoint(2,1)))),),retain_stems=True)
    from sonumio.audio_core import sample_sequence_preview as module
    original=module._preflight
    calls=[]
    def wrapped(*args):
        calls.append(1)
        return original(*args)
    monkeypatch.setattr(module,"_preflight",wrapped)
    prepared=prepare_project_preview(project,sources,options)
    full=prepared.render()
    blocks=list(prepared.blocks(997))
    assert len(calls)==1
    np.testing.assert_array_equal(np.concatenate([b.audio.samples for b in blocks],axis=1),full.audio.samples)
    for i in range(len(full.stems)):
        np.testing.assert_array_equal(np.concatenate([b.stems[i].audio.samples for b in blocks],axis=1),full.stems[i].audio.samples)
    assert prepared.track_names==("first","second")
    with pytest.raises(SequenceError,match="outside"):
        prepared.render(FrameRegion(7999,8001))
    with pytest.raises(SequenceError):
        list(prepared.blocks(0))


def test_project_waveforms_partition_and_stems():
    project,sources=project_fixture()
    bundle=verify_bundle(create_bundle(project,sources))
    options=PreviewOptions(FrameRegion(0,8000),retain_stems=True)
    a=inspect_project_waveforms(bundle,options,32,block_frames=127)
    b=inspect_project_waveforms(bundle,options,32,block_frames=4096)
    assert a==b
    assert a.master==inspect_waveform(bundle.render().audio,32)
    assert [name for name,_ in a.stems]==["first","second"]
    assert a.stems[0][1].channels[0].peak_frame==2
    assert a.stems[1][1].channels[0].peak_frame==4000
    assert a.as_dict()["stem_stage"]=="post-track/pre-master"


def test_waveform_limits(monkeypatch):
    project,sources=project_fixture()
    bundle=verify_bundle(create_bundle(project,sources))
    with pytest.raises(SequenceError):
        WaveformPlan(FrameRegion(0,2),3)
    with pytest.raises(SequenceError):
        WaveformPlan(FrameRegion(0,2),True)
    from sonumio.audio_core import sample_preview_waveform as module
    monkeypatch.setattr(module,"MAX_TOTAL_BIN_CHANNELS",3)
    with pytest.raises(AudioLimitError,match="bin-channel"):
        inspect_project_waveforms(bundle,PreviewOptions(FrameRegion(0,10),retain_stems=True),2)


def test_cli_waveform(tmp_path,capsys):
    project,sources=project_fixture()
    bundle=tmp_path/"project.zip"
    bundle.write_bytes(create_bundle(project,sources))
    options=tmp_path/"options.json"
    options.write_bytes(encode_preview_options(PreviewOptions(FrameRegion(0,10),retain_stems=True)))
    assert main(["waveform",str(bundle),str(options),"--bins","2","--block-frames","3"])==0
    data=json.loads(capsys.readouterr().out)
    assert len(data["master"]["bins"])==2
    assert len(data["stems"])==2
    assert main(["waveform",str(bundle),str(options),"--bins","2","--summary-only"])==0
    assert "bins" not in json.loads(capsys.readouterr().out)["master"]
