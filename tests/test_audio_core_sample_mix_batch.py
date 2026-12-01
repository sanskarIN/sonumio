from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
import zipfile

import pytest

from sonumio.audio_core.errors import AudioContractError, AudioFormatError, AudioIntegrityError, AudioLimitError
from sonumio.audio_core.sample_mix_archive import create_mix_archive, verify_mix_archive
from sonumio.audio_core.sample_mix_batch import (MixJob, MixBatchPlan, estimate_mix_batch, create_mix_batch,
    parse_mix_batch, publish_mix_batch, select_mix_job, verify_mix_batch)
from sonumio.audio_core.sample_mix_effects import GainInsert
from sonumio.audio_core.sample_preview_export import ExportSettings
from sonumio.audio_core.sample_project_cli import main
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_bundle import create_bundle, verify_bundle
from sonumio.audio_core.sample_sequence_preview import FrameRegion
from test_audio_core_sample_mix_archive import fixture
from test_audio_core_sample_preview_export import rewrite


def batch_fixture():
    bundle,recipe=fixture()
    alternate=replace(recipe,options=replace(recipe.options,region=FrameRegion(4000,4005),retain_nodes=()))
    jobs=(MixJob('full-prefix',recipe,ExportSettings(bits=16)),
          MixJob('alternate',alternate,ExportSettings(bits=32,dither_seed=12)))
    return bundle,MixBatchPlan(bundle.archive_sha256,jobs)


def test_roundtrip_and_replay():
    bundle,plan=batch_fixture()
    assert parse_mix_batch(plan.encode())==plan
    data=create_mix_batch(bundle,plan)
    assert create_mix_batch(bundle,plan)==data
    checked=verify_mix_batch(data,expected_sha256=sha256(data).hexdigest())
    assert checked.manifest.plan==plan and not checked.replay_verified
    assert verify_mix_batch(data,replay_bundle=bundle).replay_verified
    for job in plan.jobs:
        record,nested=select_mix_job(data,job.name)
        assert record.sha256==sha256(nested).hexdigest()
        assert nested==create_mix_archive(bundle,job.recipe,job.settings)
        assert verify_mix_archive(nested).manifest.recipe==job.recipe
    with pytest.raises(SequenceError,match='unknown'):
        select_mix_job(data,'missing')


def test_budget_includes_causal_warmup(monkeypatch):
    import sonumio.audio_core.sample_mix_batch as module
    bundle,plan=batch_fixture(); info=estimate_mix_batch(bundle,plan)
    assert info.jobs[1].processing_frames==4005 and info.jobs[1].warmup_frames==4000
    assert info.output_samples==13*3+5
    assert info.jobs[1].work_units>info.jobs[0].work_units
    monkeypatch.setattr(module,'MAX_BATCH_WORK',info.work_units-1)
    with pytest.raises(AudioLimitError,match='causal'):
        create_mix_batch(bundle,plan)
    monkeypatch.setattr(module,'MAX_BATCH_WORK',info.work_units)
    monkeypatch.setattr(module,'MAX_BATCH_SAMPLES',info.output_samples-1)
    with pytest.raises(AudioLimitError,match='output'):
        create_mix_batch(bundle,plan)


def test_wrong_binding_and_duplicate_jobs():
    bundle,plan=batch_fixture()
    with pytest.raises(SequenceError,match='duplicate'):
        replace(plan,jobs=(plan.jobs[0],plan.jobs[0]))
    with pytest.raises(AudioIntegrityError,match='same source'):
        replace(plan,bundle_sha256='0'*64)
    other=verify_bundle(create_bundle(replace(bundle.project,tail_frames=1),bundle.sources))
    with pytest.raises(AudioIntegrityError):
        estimate_mix_batch(other,plan)
    with pytest.raises(AudioIntegrityError):
        verify_mix_batch(create_mix_batch(bundle,plan),replay_bundle=other)


def modify_index(data,change):
    def edit(members):
        for name,content in members:
            if name=='mix-batch.json':
                obj=json.loads(content); change(obj)
                content=json.dumps(obj,sort_keys=True,separators=(',',':')).encode()
            yield name,content
    return rewrite(data,edit)


@pytest.mark.parametrize('change',[lambda m:m.update(format='wrong'),lambda m:m.update(plan_sha256='0'*64),lambda m:m.update(project_sha256='0'*64),lambda m:m.update(channels=2),lambda m:m['records'][0].update(wav_members=1),lambda m:m['records'][0].update(frames=12),lambda m:m['records'][0].update(path='../x.zip'),lambda m:m['records'][0].update(sha256='0'*64),lambda m:m['records'].reverse()])
def test_manifest_tampering(change):
    b,p=batch_fixture()
    with pytest.raises((AudioContractError,SequenceError)):
        verify_mix_batch(modify_index(create_mix_batch(b,p),change))


def test_nested_swap_and_extra_member():
    b,p=batch_fixture(); data=create_mix_batch(b,p)
    with pytest.raises(AudioIntegrityError):
        verify_mix_batch(rewrite(data,lambda rows:[(n,c[:-1]+bytes([c[-1]^1]) if n=='mixes/000.zip' else c) for n,c in rows]))
    with pytest.raises(AudioFormatError):
        verify_mix_batch(rewrite(data,lambda rows:[*rows,('unplanned',b'x')]))
    with pytest.raises(AudioFormatError):
        verify_mix_batch(data+b'extra')


def test_expected_job_digest_and_atomic_later_failure(tmp_path):
    b,p=batch_fixture(); out=tmp_path/'batch.zip'
    expected=sha256(create_mix_archive(b,p.jobs[0].recipe,p.jobs[0].settings)).hexdigest()
    p=replace(p,jobs=(replace(p.jobs[0],expected_sha256=expected),p.jobs[1]))
    assert verify_mix_batch(create_mix_batch(b,p)).manifest.plan==p
    bad=replace(p,jobs=(p.jobs[0],replace(p.jobs[1],expected_sha256='0'*64)))
    with pytest.raises(AudioIntegrityError):
        publish_mix_batch(out,b,bad)
    assert not out.exists()
    checked=publish_mix_batch(out,b,p); original=out.read_bytes()
    with pytest.raises(FileExistsError):
        publish_mix_batch(out,b,p)
    with pytest.raises(AudioIntegrityError):
        publish_mix_batch(out,b,bad,overwrite=True)
    assert out.read_bytes()==original and checked.sha256==sha256(original).hexdigest()
    assert list(tmp_path.iterdir())==[out]


def test_cli_batch_workflow(tmp_path,capsys):
    b,p=batch_fixture(); bundle=tmp_path/'bundle.zip'; plan=tmp_path/'plan.json'; out=tmp_path/'batch.zip'; job=tmp_path/'job.zip'
    bundle.write_bytes(create_bundle(b.project,b.sources)); plan.write_bytes(p.encode())
    def run(*args):
        assert main([str(arg) for arg in args])==0
        return json.loads(capsys.readouterr().out)
    assert run('mix-batch',bundle,plan,'--estimate-only')['all_jobs_preflight_passed']
    assert run('mix-batch',bundle,plan,'--output',out)['all_wav_checksums_verified']
    assert run('mix-batch-verify',out,'--project',bundle)['all_jobs_replay_verified']
    assert run('mix-batch-select',out,'alternate','--output',job)['record']['name']=='alternate'
    assert verify_mix_archive(job.read_bytes()).manifest.recipe==p.jobs[1].recipe
