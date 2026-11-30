from dataclasses import replace
from hashlib import sha256
import json

import numpy as np
import pytest

from sonumio.audio_core.dither import QuantizationSettings
from sonumio.audio_core.errors import AudioContractError, AudioIntegrityError, AudioLimitError
from sonumio.audio_core.sample_mix_effects import GainInsert
from sonumio.audio_core.sample_mix_render import render_mix
from sonumio.audio_core.sample_mix_stream import stream_mix_wav, inspect_mix_waveforms
from sonumio.audio_core.sample_preview_export import ExportSettings
from sonumio.audio_core.sample_preview_waveform import inspect_waveform
from sonumio.audio_core.sample_project_cli import main
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_bundle import create_bundle
from sonumio.audio_core.sample_sequence_preview import FrameRegion
from sonumio.audio_core.waveio import encode_wav_bytes, decode_wav_bytes
from test_audio_core_sample_mix_archive import fixture


@pytest.mark.parametrize('bits',[8,16,24,32])
@pytest.mark.parametrize('node',[None,'a','b'])
def test_stream_undithered_matches_one_shot(tmp_path,bits,node):
    bundle,recipe=fixture()
    recipe=replace(recipe,options=replace(recipe.options,region=FrameRegion(2,13)))
    result=render_mix(bundle.project,bundle.sources,recipe.graph,recipe.options)
    source=result.audio if node is None else dict(result.nodes)[node]
    path=tmp_path/'out.wav'
    streamed=stream_mix_wav(path,bundle,recipe,ExportSettings(bits=bits,headroom_db=-3),node=node)
    expected=encode_wav_bytes(source,settings=QuantizationSettings(bits=bits,headroom_db=-3))
    assert path.read_bytes()==expected
    assert streamed.wav.wav_sha256==sha256(expected).hexdigest()
    assert streamed.wav.frames==11
    assert streamed.meter==inspect_waveform(source,1,start_frame=2)
    assert streamed.as_dict()['dither_protocol'] is None


@pytest.mark.parametrize('bits',[8,16,24,32])
@pytest.mark.parametrize('seed',[0,23981])
def test_dither_independent_of_render_block_size(tmp_path,bits,seed):
    bundle,recipe=fixture()
    options=replace(recipe.options,region=FrameRegion(2,31),block_frames=4)
    recipe=replace(recipe,options=options)
    alt=replace(recipe,options=replace(options,block_frames=13))
    settings=ExportSettings(bits=bits,dither_seed=seed)
    one=stream_mix_wav(tmp_path/'one.wav',bundle,recipe,settings,node='a')
    two=stream_mix_wav(tmp_path/'two.wav',bundle,alt,settings,node='a',expected_sha256=one.wav.wav_sha256)
    assert one.wav.wav_sha256==two.wav.wav_sha256
    assert one.meter==two.meter
    assert one.block_count!=two.block_count
    assert one.as_dict()['dither_protocol']=='pcg64-frame-major-interleaved-pairs-v1'
    assert (tmp_path/'one.wav').read_bytes()==(tmp_path/'two.wav').read_bytes()


def test_stream_does_not_materialize_full_mix(tmp_path,monkeypatch):
    import sonumio.audio_core.sample_mix_render as module
    bundle,recipe=fixture()
    monkeypatch.setattr(module,'MAX_MIX_OUTPUT_BYTES',1)
    with pytest.raises(AudioLimitError):
        render_mix(bundle.project,bundle.sources,recipe.graph,recipe.options)
    assert stream_mix_wav(tmp_path/'out.wav',bundle,recipe).wav.frames==recipe.options.region.frames


def test_stream_cleanup_guards_and_clipping(tmp_path):
    bundle,recipe=fixture()
    output=tmp_path/'out.wav'
    loud=replace(recipe,graph=replace(recipe.graph,nodes=(replace(recipe.graph.nodes[0],inserts=(GainInsert(4),)),*recipe.graph.nodes[1:])))
    with pytest.raises(AudioContractError,match='normalized'):
        stream_mix_wav(output,bundle,loud,node='a')
    assert not output.exists() and not list(tmp_path.iterdir())
    with pytest.raises(AudioIntegrityError):
        stream_mix_wav(output,bundle,recipe,expected_sha256='0'*64)
    assert not list(tmp_path.iterdir())
    with pytest.raises(SequenceError):
        stream_mix_wav(output,bundle,recipe,node='missing')
    with pytest.raises(AudioIntegrityError):
        stream_mix_wav(output,bundle,replace(recipe,bundle_sha256='0'*64))
    result=stream_mix_wav(output,bundle,loud,ExportSettings(allow_clipping=True),node='a')
    assert result.effective_peak>1 and result.effective_overrange_samples>0
    previous=output.read_bytes()
    with pytest.raises(AudioContractError):
        stream_mix_wav(output,bundle,recipe)
    with pytest.raises(AudioIntegrityError):
        stream_mix_wav(output,bundle,recipe,expected_sha256='0'*64,overwrite=True)
    assert output.read_bytes()==previous
    assert list(tmp_path.iterdir())==[output]
    assert stream_mix_wav(output,bundle,loud,ExportSettings(headroom_db=-12),node='a',overwrite=True).effective_overrange_samples==0


def test_stream_waveform_matches_render_and_is_partition_invariant():
    bundle,recipe=fixture()
    recipe=replace(recipe,options=replace(recipe.options,region=FrameRegion(2,23)))
    mixed=render_mix(bundle.project,bundle.sources,recipe.graph,recipe.options)
    observed=inspect_mix_waveforms(bundle,recipe,7)
    assert observed.master==inspect_waveform(mixed.audio,7,start_frame=2)
    assert observed.nodes==tuple((name,inspect_waveform(audio,7,start_frame=2)) for name,audio in mixed.nodes)
    alt=replace(recipe,options=replace(recipe.options,block_frames=19))
    second=inspect_mix_waveforms(bundle,alt,7)
    assert second.master==observed.master and second.nodes==observed.nodes
    assert 'bins' not in observed.as_dict(include_bins=False)['master']


def test_waveform_limits(monkeypatch):
    import sonumio.audio_core.sample_mix_stream as module
    bundle,recipe=fixture()
    with pytest.raises(SequenceError):
        inspect_mix_waveforms(bundle,recipe,14)
    monkeypatch.setattr(module,'MAX_TOTAL_BIN_CHANNELS',2)
    with pytest.raises(AudioLimitError):
        inspect_mix_waveforms(bundle,recipe,1)


def test_cli_stream_and_waveforms(tmp_path,capsys):
    bundle,recipe=fixture()
    source=tmp_path/'source.zip'; source.write_bytes(create_bundle(bundle.project,bundle.sources))
    plan=tmp_path/'recipe.json'; plan.write_bytes(recipe.encode())
    out=tmp_path/'out.wav'
    assert main(['mix-waveforms',str(source),str(plan),'--bins','3','--summary-only'])==0
    result=json.loads(capsys.readouterr().out)
    assert result['master']['bin_count']==3 and 'bins' not in result['master']
    assert main(['mix-stream',str(source),str(plan),'--output',str(out),'--node','a','--bits','16','--dither-seed','4'])==0
    result=json.loads(capsys.readouterr().out)
    assert result['wav_sha256']==sha256(out.read_bytes()).hexdigest()
    assert decode_wav_bytes(out.read_bytes()).frames==13
    assert main(['mix-stream',str(source),str(plan),'--output',str(source),'--overwrite'])==2
