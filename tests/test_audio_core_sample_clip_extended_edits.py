from dataclasses import replace

import numpy as np
import pytest

from sonumio.audio_core.contracts import make_buffer
from sonumio.audio_core.errors import AudioIntegrityError
from sonumio.audio_core.sample_asset_identity import SourceIdentity
from sonumio.audio_core.sample_clip_io import session_sha256
from sonumio.audio_core.sample_clip_model import AudioClip,ClipRegion,ClipSession,ClipTrack
from sonumio.audio_core.sample_clip_render import ClipRenderOptions,render_clips
from sonumio.audio_core.sample_clip_take import CompPlan,TakeChoice,compile_comp,suggest_coverage
from sonumio.audio_core.sample_clip_transaction import apply_clip_edits,encode_edit_plan
from sonumio.audio_core.sample_sequence import SequenceError


def fixture():
    audio=make_buffer(np.linspace(-.4,.4,80,dtype=np.float32)[None,:],8000)
    session=ClipSession(8000,100,1,(SourceIdentity.from_audio("src",audio),),
        (ClipTrack("take-a"),ClipTrack("take-b"),ClipTrack("comp")),
        (AudioClip("a","take-a","src",10,0,50,fade_in=5),
         AudioClip("b","take-b","src",20,10,60,reverse=True,fade_out=7)))
    return session,{"src":audio}


def test_comp_preserves_sample_coordinates():
    session,sources=fixture()
    plan=CompPlan(session_sha256(session),"comp",
        (TakeChoice("a",ClipRegion(12,30),0),TakeChoice("b",ClipRegion(35,50),18)))
    result=compile_comp(session,plan)
    assert result.session.clips[:2]==session.clips
    assert len(result.pieces)==2
    original_a=render_clips(session,sources,ClipRenderOptions(ClipRegion(12,30),solo_tracks=("take-a",))).audio.samples
    original_b=render_clips(session,sources,ClipRenderOptions(ClipRegion(35,50),solo_tracks=("take-b",))).audio.samples
    actual=render_clips(result.session,sources,ClipRenderOptions(ClipRegion(0,33),solo_tracks=("comp",))).audio.samples
    np.testing.assert_array_equal(actual,np.concatenate((original_a,original_b),axis=1))


def test_comp_stale_and_overlap_rejected():
    session,_=fixture()
    plan=CompPlan("0"*64,"comp",(TakeChoice("a",ClipRegion(12,30),0),))
    with pytest.raises(AudioIntegrityError):
        compile_comp(session,plan)
    with pytest.raises(SequenceError,match="overlap"):
        CompPlan(session_sha256(session),"comp",(
            TakeChoice("a",ClipRegion(12,30),0),TakeChoice("b",ClipRegion(35,50),10)))


def test_comp_replacement_keeps_unselected_target_ranges():
    session,_=fixture()
    session=replace(session,clips=(*session.clips,AudioClip("old","comp","src",0,0,50)))
    plan=CompPlan(session_sha256(session),"comp",(TakeChoice("a",ClipRegion(12,30),10),))
    with pytest.raises(SequenceError,match="overlap"):
        compile_comp(session,plan)
    result=compile_comp(session,replace(plan,replace_target=True))
    regions=sorted((c.start,c.stop) for c in result.session.clips if c.track=="comp")
    assert regions==[(0,10),(10,28),(28,50)]


def test_take_coverage_matches_authored_ranges():
    session,_=fixture()
    report=suggest_coverage(session,("take-a","take-b"),ClipRegion(0,80))
    assert report["segments"]==[
        {"start":0,"stop":10,"candidates":[]},
        {"start":10,"stop":20,"candidates":["a"]},
        {"start":20,"stop":60,"candidates":["a","b"]},
        {"start":60,"stop":70,"candidates":["b"]},
        {"start":70,"stop":80,"candidates":[]},
    ]


def test_extended_transaction_comp_and_automation():
    session,_=fixture()
    plan=encode_edit_plan(session_sha256(session),[
        {"op":"compile-comp","target_track":"comp","choices":[
            {"clip":"a","start":12,"stop":30,"destination":0}]},
        {"op":"ramp-gain","target":"track","name":"comp","start":0,"stop":18,"first":0,"last":1},
        {"op":"set-gain-point","target":"clip","name":"a","frame":10,"value":.5},
        {"op":"move-gain-point","target":"clip","name":"a","frame":10,"destination":12},
    ])
    result=apply_clip_edits(session,plan)
    assert len(result.operations)==4
    assert result.session.tracks[2].curve.points[0].value==0
    assert result.session.clips[0].curve.points[0].frame==12
    assert session.clips[0].curve is None


def test_extended_transaction_roll_and_clear():
    session,_=fixture()
    plan=encode_edit_plan(session_sha256(session),[
        {"op":"split-clip","name":"a","frame":35,"right_name":"a-right"},
        {"op":"roll-boundary","left":"a","right":"a-right","frame":40},
        {"op":"clear-region","start":42,"stop":45,"tracks":["take-a"]},
    ])
    result=apply_clip_edits(session,plan)
    assert any(c.name=="a" and c.stop==40 for c in result.session.clips)
    assert sum(c.frames for c in result.session.clips if c.track=="take-a")==47


def test_extended_failed_transaction_leaves_input_unchanged():
    session,_=fixture()
    digest=session_sha256(session)
    data=encode_edit_plan(digest,[
        {"op":"set-gain-point","target":"track","name":"comp","frame":20,"value":.5},
        {"op":"move-gain-point","target":"track","name":"comp","frame":20,"destination":1000},
    ])
    with pytest.raises(SequenceError):
        apply_clip_edits(session,data)
    assert session_sha256(session)==digest
    assert session.tracks[2].curve is None
