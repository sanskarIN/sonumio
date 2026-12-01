from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
import zipfile

import numpy as np
import pytest

from sonumio.audio_core.errors import AudioContractError, AudioFormatError, AudioIntegrityError, AudioLimitError
from sonumio.audio_core.sample_mix_archive import (
    create_mix_archive, preflight_mix_archive, publish_mix_archive, read_mix_archive, select_mix_wav, verify_mix_archive,
)
from sonumio.audio_core.sample_mix_effects import DelayInsert, GainInsert
from sonumio.audio_core.sample_mix_graph import MixGraph, MixNode, MixEdge
from sonumio.audio_core.sample_mix_io import MixRecipe, parse_recipe
from sonumio.audio_core.sample_mix_render import MixRenderOptions
from sonumio.audio_core.sample_preview_export import ExportSettings
from sonumio.audio_core.sample_project_cli import main
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_bundle import _member, create_bundle, verify_bundle
from sonumio.audio_core.sample_sequence_preview import FrameRegion
from sonumio.audio_core.waveio import decode_wav_bytes
from test_audio_core_sample_sequence_project import project_fixture
from test_audio_core_sample_preview_export import rewrite


def fixture():
    project, sources = project_fixture()
    bundle = verify_bundle(create_bundle(project, sources))
    graph = MixGraph((MixNode('a','first',(DelayInsert(3,.5,.25,.3),)), MixNode('b','second'), MixNode('m',gain=.5)),
                     (MixEdge('a','m'), MixEdge('b','m')), 'm')
    recipe = MixRecipe(bundle.archive_sha256, graph, MixRenderOptions(FrameRegion(0,13),5,('b','a')))
    return bundle, recipe


def edit_manifest(data, update):
    def edit(members):
        for path, payload in members:
            if path == 'mix.json':
                manifest = json.loads(payload)
                update(manifest)
                payload = json.dumps(manifest,sort_keys=True,separators=(',',':')).encode('ascii')
            yield path,payload
    return rewrite(data,edit)


@pytest.mark.parametrize('bits',[8,16,24,32])
@pytest.mark.parametrize('seed',[None,42])
def test_archive_roundtrip_and_replay(bits,seed):
    bundle,recipe = fixture()
    settings = ExportSettings(bits=bits,dither_seed=seed)
    data = create_mix_archive(bundle,recipe,settings)
    assert create_mix_archive(bundle,recipe,settings)==data
    checked=verify_mix_archive(data,expected_sha256=sha256(data).hexdigest())
    assert not checked.replay_verified
    assert not checked.summary()['pre_encoding_measurements_verified']
    assert verify_mix_archive(data,replay_bundle=bundle).replay_verified
    assert checked.manifest.recipe==recipe
    assert checked.manifest.settings==settings
    assert [r.track for r in checked.manifest.records]==[None,'b','a']
    with zipfile.ZipFile(BytesIO(data)) as z:
        assert set(z.namelist())=={'mix.json','master.wav','nodes/001.wav','nodes/002.wav'}
        for record in checked.manifest.records:
            audio=decode_wav_bytes(z.read(record.path))
            assert (audio.frames,audio.channels,audio.sample_rate)==(13,1,8000)
    record, encoded = select_mix_wav(data,node='a')
    assert sha256(encoded).hexdigest()==record.sha256
    assert record.track=='a'
    assert select_mix_wav(data)[0].track is None
    with pytest.raises(SequenceError):
        select_mix_wav(data,node='missing')


@pytest.mark.parametrize('change',[
    lambda m: m.update(format='unknown'),
    lambda m: m.update(recipe_sha256='0'*64),
    lambda m: m.update(extra=True),
    lambda m: m['records'][0].update(bytes_written=44),
    lambda m: m['records'][0].update(overrange_samples=100),
    lambda m: m['records'][1].update(track='unknown'),
    lambda m: m['records'][1].update(path='../escape.wav'),
    lambda m: m['records'][0].update(sha256='0'*64),
    lambda m: m['records'][0].update(peak=2),
    lambda m: m.update(sample_rate=16000),
    lambda m: m.update(channels=2),
])
def test_manifest_tamper_rejected(change):
    bundle,recipe=fixture()
    with pytest.raises((SequenceError,AudioContractError)):
        verify_mix_archive(edit_manifest(create_mix_archive(bundle,recipe),change))


def test_measurements_only_verified_on_replay():
    bundle,recipe=fixture()
    data=create_mix_archive(bundle,recipe)
    altered=edit_manifest(data,lambda m:m['records'][0].update(peak=0.))
    assert not verify_mix_archive(altered).replay_verified
    with pytest.raises(AudioIntegrityError,match='exact replay'):
        verify_mix_archive(altered,replay_bundle=bundle)


def test_archive_and_payload_tamper():
    bundle,recipe=fixture()
    data=create_mix_archive(bundle,recipe)
    with pytest.raises(AudioIntegrityError):
        verify_mix_archive(data,expected_sha256='0'*64)
    with pytest.raises(AudioIntegrityError):
        verify_mix_archive(rewrite(data,lambda rows:[(n,p[:-1]+bytes([p[-1]^1]) if n=='master.wav' else p) for n,p in rows]))
    with pytest.raises(AudioFormatError):
        verify_mix_archive(rewrite(data,lambda rows:[*rows,('extra',b'bad')]))
    with pytest.raises(AudioFormatError):
        verify_mix_archive(data+b'trailing')
    with pytest.raises(AudioFormatError):
        verify_mix_archive(rewrite(data,lambda rows:[row for row in rows if row[0]!='master.wav']))


def test_recipe_source_and_archive_bounds(monkeypatch):
    import sonumio.audio_core.sample_mix_archive as module
    bundle,recipe=fixture()
    with pytest.raises(AudioIntegrityError):
        preflight_mix_archive(bundle,replace(recipe,bundle_sha256='0'*64),ExportSettings())
    project,sources=project_fixture()
    other=verify_bundle(create_bundle(replace(project,gain=.7),sources))
    with pytest.raises(AudioIntegrityError):
        verify_mix_archive(create_mix_archive(bundle,recipe),replay_bundle=other)
    assert preflight_mix_archive(bundle,recipe,ExportSettings())['stream_count']==3
    monkeypatch.setattr(module,'MAX_ENCODING_SAMPLES',1)
    with pytest.raises(AudioLimitError):
        create_mix_archive(bundle,recipe)


def test_atomic_clipping_and_no_overwrite(tmp_path):
    bundle,recipe=fixture()
    loud=replace(recipe,graph=replace(recipe.graph,nodes=(replace(recipe.graph.nodes[0],inserts=(GainInsert(4),)),*recipe.graph.nodes[1:])))
    output=tmp_path/'mix.zip'
    with pytest.raises(AudioContractError,match='normalized'):
        publish_mix_archive(output,bundle,loud)
    assert not output.exists()
    with pytest.raises(AudioIntegrityError):
        publish_mix_archive(output,bundle,recipe,expected_sha256='0'*64)
    assert not output.exists()
    checked=publish_mix_archive(output,bundle,loud,ExportSettings(allow_clipping=True))
    original=output.read_bytes()
    assert checked.sha256==sha256(original).hexdigest()
    with pytest.raises(FileExistsError):
        publish_mix_archive(output,bundle,recipe)
    assert output.read_bytes()==original
    published=publish_mix_archive(output,bundle,recipe,overwrite=True)
    assert read_mix_archive(output,replay_bundle=bundle).sha256==published.sha256
    assert list(tmp_path.iterdir())==[output]


def test_cli_complete_workflow(tmp_path,capsys):
    bundle,_=fixture()
    source=tmp_path/'source.zip'
    source.write_bytes(create_bundle(bundle.project,bundle.sources))
    recipe=tmp_path/'recipe.json'; archive=tmp_path/'mix.zip'; wav=tmp_path/'out.wav'
    def run(*args):
        assert main([str(arg) for arg in args])==0
        return json.loads(capsys.readouterr().out)
    direct=run('mix-direct',source,'--region',0,13,'--retain-tracks','--output',recipe)
    assert direct['recipe_sha256']==sha256(recipe.read_bytes()).hexdigest()
    parsed=parse_recipe(recipe.read_bytes())
    assert len(parsed.options.retain_nodes)==2
    estimate=run('mix-render',source,recipe,'--estimate-only')
    assert not estimate['render_verified']
    assert not archive.exists()
    render=run('mix-render',source,recipe,'--output',archive,'--bits',16)
    assert render['wav_checksums_verified']
    verified=run('mix-verify',archive,'--project',source)
    assert verified['render_replay_verified']
    selected=run('mix-select',archive,'--node',parsed.options.retain_nodes[0],'--output',wav)
    assert sha256(wav.read_bytes()).hexdigest()==selected['record']['sha256']
    assert decode_wav_bytes(wav.read_bytes()).frames==13
    assert main(['mix-render',str(source),str(recipe),'--estimate-only','--output',str(archive)])==2
    assert main(['mix-select',str(archive),'--output',str(archive),'--overwrite'])==2
    assert main(['mix-verify',str(archive),'--expected-project-sha256','0'*64])==2
    assert 'failed' in capsys.readouterr().err
