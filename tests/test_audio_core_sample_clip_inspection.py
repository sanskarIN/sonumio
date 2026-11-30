from dataclasses import replace

import numpy as np
import pytest

from sonumio.audio_core.contracts import make_buffer
from sonumio.audio_core.errors import AudioIntegrityError
from sonumio.audio_core.sample_asset_identity import SourceIdentity
from sonumio.audio_core.sample_clip_compare import ClipComparisonPlan,TrackPair,compare_audio,compare_manifests,render_null
from sonumio.audio_core.sample_clip_inspection import inspect_timeline,inspect_waveforms
from sonumio.audio_core.sample_clip_io import create_clip_bundle,verify_clip_bundle
from sonumio.audio_core.sample_clip_model import AudioClip,ClipRegion,ClipSession,ClipTrack
from sonumio.audio_core.sample_clip_quality import ClipQualityPolicy,inspect_clip_quality,parse_quality_policy
from sonumio.audio_core.sample_clip_render import ClipRenderOptions
from sonumio.audio_core.sample_mix_quality import QualityRule,StreamLimits
from sonumio.audio_core.sample_sequence import SequenceError


def fixture():
    audio=make_buffer(np.linspace(-.4,.4,80,dtype=np.float32)[None,:],8000)
    session=ClipSession(8000,100,1,(SourceIdentity.from_audio("source",audio),),
        (ClipTrack("a"),ClipTrack("b",mute=True)),
        (AudioClip("one","a","source",10,0,30),AudioClip("two","a","source",30,10,40),
         AudioClip("three","b","source",60,0,20)))
    return session,{"source":audio}


def bundle(session,sources):
    return verify_clip_bundle(create_clip_bundle(session,sources))


def test_occupancy_distinguishes_active_and_authored():
    session,_=fixture()
    report=inspect_timeline(session)
    assert report["authored"]["coverage_frames"]==70
    assert report["active"]["coverage_frames"]==50
    assert report["active"]["overlap_frames"]==10
    assert report["active"]["peak_voices"]==2
    assert report["active"]["voice_frames"]==60
    assert report["active"]["gaps"]==[{"start":0,"stop":10},{"start":60,"stop":100}]
    assert report["tracks"]["b"]["coverage_frames"]==20


@pytest.mark.parametrize("start,stop",[(0,100),(20,50),(35,65),(80,100)])
def test_occupancy_matches_brute_force(start,stop):
    session,_=fixture()
    region=ClipRegion(start,stop)
    report=inspect_timeline(session,region)["authored"]
    count=np.array([sum(c.start<=i<c.stop for c in session.clips) for i in range(start,stop)])
    assert report["coverage_frames"]==np.count_nonzero(count)
    assert report["overlap_frames"]==np.count_nonzero(count>1)
    assert report["voice_frames"]==np.sum(count)
    assert report["peak_voices"]==np.max(count)


def test_waveform_partition_invariance():
    session,sources=fixture()
    verified=bundle(session,sources)
    one=inspect_waveforms(verified,ClipRenderOptions(session.region,7,("a","b")),bins=9)
    two=inspect_waveforms(verified,ClipRenderOptions(session.region,31,("b","a")),bins=9)
    assert one.as_dict()==two.as_dict()
    assert dict(one.tracks)["b"].channels[0].peak==0
    rendered=verified.prepare().render().audio.samples[0]
    assert one.master.channels[0].rms==pytest.approx(np.sqrt(np.mean(rendered.astype(float)**2)))


def test_manifest_diff_counts_and_truncation():
    session,_=fixture()
    after=replace(session,clips=(replace(session.clips[0],gain=.5),session.clips[1]),master_gain=.5)
    report=compare_manifests(session,after,detail_limit=1)
    assert report["counts"]["clips"]=={"added":0,"removed":1,"modified":1}
    assert report["settings_changed"]==["master_gain"]
    assert report["details_truncated"]


def test_aligned_delta_matches_independent_reference():
    session,sources=fixture()
    before=bundle(session,sources)
    after=bundle(replace(session,master_gain=.5),sources)
    plan=ClipComparisonPlan(before.archive_sha256,after.archive_sha256,
        ClipRegion(5,75),ClipRegion(10,80),(TrackPair("a","a","a"),))
    first=compare_audio(before,after,plan,block_frames=7)
    second=compare_audio(before,after,plan,block_frames=16)
    assert first.as_dict()==second.as_dict()
    x=before.prepare(ClipRenderOptions(plan.before_region)).render().audio.samples.astype(float)
    y=after.prepare(ClipRenderOptions(plan.after_region)).render().audio.samples.astype(float)
    expected=y-x
    channel=first.master.channels[0]
    assert channel.difference_rms==pytest.approx(np.sqrt(np.mean(expected**2)))
    np.testing.assert_array_equal(render_null(before,after,plan,block_frames=9).samples,expected.astype(np.float32))


def test_silent_pair_and_identical_master():
    session,sources=fixture()
    original=bundle(session,sources)
    plan=ClipComparisonPlan(original.archive_sha256,original.archive_sha256,session.region,session.region,
                            (TrackPair("silence",None,"b"),))
    comparison=compare_audio(original,original,plan)
    assert comparison.master.samples_equal
    assert comparison.tracks[0].samples_equal
    np.testing.assert_array_equal(render_null(original,original,plan,track="silence").samples,0)


def test_comparison_rejects_digest_and_invalid_geometry():
    session,sources=fixture()
    verified=bundle(session,sources)
    with pytest.raises(SequenceError):
        ClipComparisonPlan(verified.archive_sha256,verified.archive_sha256,ClipRegion(0,5),ClipRegion(0,6))
    plan=ClipComparisonPlan("0"*64,verified.archive_sha256,session.region,session.region)
    with pytest.raises(AudioIntegrityError):
        compare_audio(verified,verified,plan)


def test_quality_policy_roundtrip_and_failed_silence():
    session,sources=fixture()
    verified=bundle(session,sources)
    policy=ClipQualityPolicy(verified.archive_sha256,session.region,10,
        (QualityRule(None,StreamLimits(maximum_peak=.9)),
         QualityRule("b",StreamLimits(minimum_rms=.001))))
    assert parse_quality_policy(policy.encode())==policy
    report=inspect_clip_quality(verified,policy,block_frames=7)
    assert not report.passed
    assert report.streams[0].passed
    assert report.streams[1].findings[0].code=="rms-low"
    assert report.as_dict()==inspect_clip_quality(verified,policy,block_frames=13).as_dict()


def test_quality_guards():
    session,sources=fixture()
    verified=bundle(session,sources)
    policy=ClipQualityPolicy("0"*64,session.region,10,(QualityRule(),))
    with pytest.raises(AudioIntegrityError):
        inspect_clip_quality(verified,policy)
    policy=replace(policy,archive_sha256=verified.archive_sha256,
                   rules=(QualityRule(None,StreamLimits(minimum_correlation=.2)),))
    with pytest.raises(SequenceError,match="stereo"):
        inspect_clip_quality(verified,policy)
