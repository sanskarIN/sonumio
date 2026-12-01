from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import zipfile

import numpy as np
import pytest

from sonumio.audio_core.contracts import make_buffer
from sonumio.audio_core.errors import AudioContractError,AudioIntegrityError,AudioLimitError
from sonumio.audio_core.sample_archive_transport import _member
from sonumio.audio_core.sample_asset_identity import SourceIdentity
from sonumio.audio_core.sample_clip_batch import (
    BatchPlan,DeliveryJob,create_batch,estimate_batch,publish_batch,publish_checked_batch,select_job,verify_batch,
)
from sonumio.audio_core.sample_clip_delivery import (
    DeliveryPlan,DeliverySettings,create_delivery,extract_delivery,publish_delivery,select_delivery,verify_delivery,
)
from sonumio.audio_core.sample_clip_io import create_clip_bundle,verify_clip_bundle
from sonumio.audio_core.sample_clip_model import AudioClip,ClipRegion,ClipSession,ClipTrack
from sonumio.audio_core.sample_clip_quality import ClipQualityPolicy
from sonumio.audio_core.sample_clip_render import ClipRenderOptions
from sonumio.audio_core.sample_mix_quality import QualityRule,StreamLimits
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.waveio import inspect_wav_bytes


def fixture(gain=1.):
    audio=make_buffer(np.linspace(-.4,.5,80,dtype=np.float32)[None,:],8000)
    session=ClipSession(8000,100,1,(SourceIdentity.from_audio("sample",audio),),
        (ClipTrack("a"),ClipTrack("b",mute=True)),
        (AudioClip("one","a","sample",10,0,60,gain=gain),))
    return verify_clip_bundle(create_clip_bundle(session,{"sample":audio}))


def plan(bundle,settings=DeliverySettings()):
    return DeliveryPlan(bundle.archive_sha256,ClipRegion(5,77),("a","b"),settings=settings)


def test_lossless_stems_and_replay():
    bundle=fixture()
    p=plan(bundle)
    raw=create_delivery(bundle,p,block_frames=7)
    assert raw==create_delivery(bundle,p,block_frames=17)
    verified=verify_delivery(raw,replay_bundle=bundle,block_frames=11)
    assert verified.replay_verified
    result=bundle.prepare(ClipRenderOptions(p.region,retain_tracks=p.tracks)).render()
    for track in (None,"a","b"):
        record,pcm=select_delivery(raw,track)
        expected=result.audio if track is None else result.tracks[track]
        assert pcm==expected.samples.astype("<f4").tobytes()
        assert record.sha256==sha256(pcm).hexdigest()


@pytest.mark.parametrize("bits",[8,16,24,32])
@pytest.mark.parametrize("seed",[None,123])
def test_wav_delivery_replay(bits,seed):
    bundle=fixture()
    p=plan(bundle,DeliverySettings("wav",bits,dither_seed=seed))
    raw=create_delivery(bundle,p,block_frames=5)
    assert verify_delivery(raw,replay_bundle=bundle,block_frames=19).replay_verified
    record,wav=select_delivery(raw,"a")
    info,_=inspect_wav_bytes(wav)
    assert (info.sample_rate,info.channels,info.frames,info.bits_per_sample)==(8000,1,p.region.frames,bits)


def test_overrange_preservation_and_wav_guard():
    bundle=fixture(4.)
    raw=create_delivery(bundle,plan(bundle))
    assert verify_delivery(raw).manifest.records[0].peak>1
    with pytest.raises(AudioContractError):
        create_delivery(bundle,plan(bundle,DeliverySettings("wav")))
    p=plan(bundle,DeliverySettings("wav",headroom_db=-12))
    assert verify_delivery(create_delivery(bundle,p)).manifest.records[0].peak>1


def test_publish_and_extract_digest_guards(tmp_path):
    bundle=fixture()
    p=plan(bundle)
    path=tmp_path/"delivery.zip"
    verified=publish_delivery(path,bundle,p)
    raw=path.read_bytes()
    out=tmp_path/"stem.f32le"
    record=extract_delivery(out,raw,"a",expected_sha256=verified.archive_sha256)
    assert sha256(out.read_bytes()).hexdigest()==record.sha256
    with pytest.raises(AudioIntegrityError):
        extract_delivery(out,raw,"b",overwrite=True,expected_output_sha256="0"*64)
    assert sha256(out.read_bytes()).hexdigest()==record.sha256
    with pytest.raises(AudioIntegrityError):
        publish_delivery(path,bundle,p,overwrite=True,expected_sha256="0"*64)
    assert path.read_bytes()==raw


def test_tampered_member_is_rejected():
    bundle=fixture()
    raw=create_delivery(bundle,plan(bundle))
    out=BytesIO()
    with zipfile.ZipFile(BytesIO(raw)) as reader,zipfile.ZipFile(out,"w") as writer:
        for name in reader.namelist():
            payload=reader.read(name)
            if name=="master.f32le":
                payload=bytes([payload[0]^1])+payload[1:]
            writer.writestr(_member(name),payload)
    with pytest.raises(AudioIntegrityError):
        verify_delivery(out.getvalue())


def test_replay_wrong_bundle():
    bundle=fixture()
    raw=create_delivery(bundle,plan(bundle))
    with pytest.raises(AudioIntegrityError):
        verify_delivery(raw,replay_bundle=fixture(.5))


def test_invalid_lossless_settings_and_selection():
    with pytest.raises(SequenceError):
        DeliverySettings(headroom_db=-1)
    bundle=fixture()
    raw=create_delivery(bundle,plan(bundle))
    with pytest.raises(SequenceError):
        select_delivery(raw,"missing")
    with pytest.raises(SequenceError):
        replace(plan(bundle),tracks=("b","a"))


def batch_plan(bundle):
    p=plan(bundle)
    return BatchPlan(bundle.archive_sha256,(DeliveryJob("lossless",p),
        DeliveryJob("wav",replace(p,settings=DeliverySettings("wav",16)))))


def test_batch_replay_and_selection():
    bundle=fixture()
    p=batch_plan(bundle)
    raw=create_batch(bundle,p,block_frames=7)
    verified=verify_batch(raw,replay_bundle=bundle,block_frames=21)
    assert verified.replay_verified
    for job in p.jobs:
        record,delivery=select_job(raw,job.name)
        assert verify_delivery(delivery).manifest.plan==job.plan
        assert sha256(delivery).hexdigest()==record.sha256
    assert estimate_batch(bundle,p)["work_units"]>0


def test_batch_late_failure_does_not_publish(tmp_path):
    bundle=fixture(4.)
    p=batch_plan(bundle)
    target=tmp_path/"batch.zip"
    with pytest.raises(AudioContractError):
        publish_batch(target,bundle,p)
    assert not target.exists()


def test_checked_batch_quality_failure_and_success(tmp_path):
    bundle=fixture()
    p=batch_plan(bundle)
    target=tmp_path/"batch.zip"
    policies={job.name:ClipQualityPolicy(bundle.archive_sha256,job.plan.region,6,
        (QualityRule("b",StreamLimits(minimum_rms=.01)),)) for job in p.jobs}
    with pytest.raises(AudioContractError,match="quality"):
        publish_checked_batch(target,bundle,p,policies)
    assert not target.exists()
    policies={job.name:ClipQualityPolicy(bundle.archive_sha256,job.plan.region,6,
        (QualityRule(None,StreamLimits(maximum_peak=.9)),)) for job in p.jobs}
    verified=publish_checked_batch(target,bundle,p,policies)
    assert verified.archive_sha256==sha256(target.read_bytes()).hexdigest()
