from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest

from sonumio.audio_core.contracts import make_buffer
from sonumio.audio_core.errors import AudioIntegrityError,AudioContractError
from sonumio.audio_core.sample_asset_identity import SourceIdentity
from sonumio.audio_core.sample_clip_audition import (
    AuditionPlan,AuditionSegment,estimate_audition,parse_audition_plan,publish_audition,render_audition,
)
from sonumio.audio_core.sample_clip_io import create_clip_bundle,verify_clip_bundle
from sonumio.audio_core.sample_clip_model import AudioClip,ClipRegion,ClipSession,ClipTrack
from sonumio.audio_core.sample_clip_render import ClipRenderOptions
from sonumio.audio_core.sample_sequence import SequenceError


def fixture():
    audio=make_buffer(np.linspace(-.4,.5,100,dtype=np.float32)[None,:],8000)
    session=ClipSession(8000,100,1,(SourceIdentity.from_audio("src",audio),),
        (ClipTrack("a"),),(AudioClip("one","a","src",0,0,100),))
    return verify_clip_bundle(create_clip_bundle(session,{"src":audio}))


def test_audition_gaps_repeats_and_geometry():
    bundle=fixture()
    p=AuditionPlan(bundle.archive_sha256,(
        AuditionSegment("intro",ClipRegion(0,10),gap_before=2),
        AuditionSegment("loop",ClipRegion(30,40),repeats=2,gap_before=3,gain=.5)))
    assert parse_audition_plan(p.encode())==p
    result=render_audition(bundle,p,block_frames=3)
    a=bundle.sources["src"].samples[0]
    expected=np.concatenate((np.zeros(2),a[:10],np.zeros(3),a[30:40]*.5,np.zeros(3),a[30:40]*.5))
    np.testing.assert_array_equal(result.audio.samples[0],expected.astype(np.float32))
    assert [x.output_region.start for x in result.estimate.placements]==[2,15,28]
    assert result.estimate.frames==38


@pytest.mark.parametrize("shape",["linear","equal-power"])
def test_crossfade_against_independent_reference(shape):
    bundle=fixture()
    p=AuditionPlan(bundle.archive_sha256,(
        AuditionSegment("first",ClipRegion(0,10)),
        AuditionSegment("second",ClipRegion(20,30),crossfade=4,fade_shape=shape)))
    pcm=bundle.sources["src"].samples[0].astype(float)
    phase=np.linspace(0,1,4)
    left,right=(1-phase,phase) if shape=="linear" else (np.cos(phase*np.pi/2),np.sin(phase*np.pi/2))
    expected=np.concatenate((pcm[:6],pcm[6:10]*left+pcm[20:24]*right,pcm[24:30]))
    result=render_audition(bundle,p,block_frames=3)
    np.testing.assert_allclose(result.audio.samples[0],expected.astype(np.float32),rtol=0,atol=1e-8)
    assert result.estimate.frames==16
    np.testing.assert_array_equal(result.audio.samples,render_audition(bundle,p,block_frames=7).audio.samples)


def test_crossfade_overlap_guards():
    bundle=fixture()
    with pytest.raises(SequenceError,match="first"):
        estimate_audition(bundle,AuditionPlan(bundle.archive_sha256,
            (AuditionSegment("first",ClipRegion(0,10),crossfade=3),)))
    with pytest.raises(SequenceError,match="previous"):
        estimate_audition(bundle,AuditionPlan(bundle.archive_sha256,(
            AuditionSegment("first",ClipRegion(0,10)),
            AuditionSegment("loop",ClipRegion(20,30),repeats=2,crossfade=6))))


def test_audition_source_digest_guard():
    bundle=fixture()
    p=AuditionPlan("0"*64,(AuditionSegment("one",ClipRegion(0,10)),))
    with pytest.raises(AudioIntegrityError):
        render_audition(bundle,p)


def test_audition_publication_and_clipping(tmp_path):
    bundle=fixture()
    p=AuditionPlan(bundle.archive_sha256,(AuditionSegment("one",ClipRegion(0,100),gain=4),))
    path=tmp_path/"result.wav"
    with pytest.raises(AudioContractError):
        publish_audition(path,bundle,p)
    assert not path.exists()
    path=tmp_path/"result.f32le"
    result=publish_audition(path,bundle,p,encoding="f32le")
    assert result["output_sha256"]==sha256(path.read_bytes()).hexdigest()
    with pytest.raises(AudioIntegrityError):
        publish_audition(path,bundle,p,encoding="f32le",expected_sha256="0"*64,overwrite=True)
    assert result["output_sha256"]==sha256(path.read_bytes()).hexdigest()
