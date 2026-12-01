from dataclasses import replace

import numpy as np
import pytest

from sonumio.audio_core.contracts import make_buffer
from sonumio.audio_core.sample_asset_identity import SourceIdentity
from sonumio.audio_core.sample_clip_edit import subclip
from sonumio.audio_core.sample_clip_model import AudioClip,ClipRegion,ClipSession,ClipTrack
from sonumio.audio_core.sample_clip_precision import (
    move_group,resize_clip,restore_envelope,roll_boundary,slide_clip,snap_frame,
)
from sonumio.audio_core.sample_clip_render import ClipRenderOptions,render_clips
from sonumio.audio_core.sample_sequence import SequenceError


def fixture(reverse=False):
    audio=make_buffer(np.linspace(-.5,.5,100,dtype=np.float32)[None,:],8000)
    source=SourceIdentity.from_audio("src",audio)
    whole=AudioClip("whole","a","src",10,10,90,reverse=reverse,fade_in=6,fade_out=8)
    a=subclip(whole,ClipRegion(10,35),name="left")
    b=subclip(whole,ClipRegion(35,60),name="center")
    c=subclip(whole,ClipRegion(60,90),name="right")
    session=ClipSession(8000,100,1,(source,),(ClipTrack("a"),ClipTrack("b")),(a,b,c))
    return session,{"src":audio},whole


def render(session,sources):
    return render_clips(session,sources,ClipRenderOptions(session.region,block_frames=13)).audio.samples


@pytest.mark.parametrize("reverse",[False,True])
def test_roll_preserves_original_pcm(reverse):
    session,sources,whole=fixture(reverse)
    result=roll_boundary(session,"left","center",40)
    assert result.clips[0].stop==40
    assert result.clips[1].start==40
    np.testing.assert_array_equal(render(session,sources),render(result,sources))
    np.testing.assert_array_equal(render(result,sources),render(replace(session,clips=(whole,)),sources))


@pytest.mark.parametrize("reverse",[False,True])
def test_restore_original_envelope(reverse):
    session,sources,whole=fixture(reverse)
    restored=restore_envelope(session,"center")
    clip=restored.clips[1]
    assert (clip.start,clip.stop,clip.source_start,clip.source_stop)==(10,90,10,90)
    assert clip.envelope_offset==0
    solo=replace(restored,clips=(clip,))
    np.testing.assert_array_equal(render(solo,sources),render(replace(session,clips=(whole,)),sources))


def test_slide_preserves_center_source():
    session,sources,_=fixture()
    result=slide_clip(session,"left","center","right",40)
    assert [(c.start,c.stop) for c in result.clips]==[(10,40),(40,65),(65,90)]
    assert result.clips[1].source_start==session.clips[1].source_start
    assert result.clips[1].envelope_offset==session.clips[1].envelope_offset


@pytest.mark.parametrize("region",[ClipRegion(9,35),ClipRegion(10,91)])
def test_resize_rejects_original_envelope_overflow(region):
    session,_,_=fixture()
    with pytest.raises(SequenceError,match="exceeds"):
        resize_clip(session,"left",region)


def test_group_move_is_atomic():
    session,_,_=fixture()
    result=move_group(session,("left","center"),2,track_map={"a":"b"})
    assert [c.start for c in result.clips]==[12,37,60]
    assert [c.track for c in result.clips]==["b","b","a"]
    assert session.clips[0].start==10
    with pytest.raises(SequenceError):
        move_group(session,("left","right"),11)
    with pytest.raises(SequenceError):
        move_group(session,("left","left"),0)


def test_snap_priority_and_ties():
    session,_,_=fixture()
    assert snap_frame(session,34,tolerance=3,grid=11).frame==35
    assert snap_frame(session,47,tolerance=2,grid=10).kind=="none"
    assert snap_frame(session,48,tolerance=2,grid=10).frame==50
    assert snap_frame(session,35,tolerance=0).kind.startswith("clip-")


def test_snap_exclusion_and_track_selection():
    session,_,_=fixture()
    assert snap_frame(session,35,tolerance=0,exclude=("left","center")).kind=="none"
    assert snap_frame(session,35,tolerance=0,tracks=("b",)).kind=="none"
    with pytest.raises(SequenceError):
        snap_frame(session,35,tolerance=0,tracks=("unknown",))


def test_resize_after_slip_is_source_bounded():
    session,_,_=fixture()
    changed=replace(session.clips[1],source_start=0,source_stop=25)
    session=replace(session,clips=(changed,))
    restored=restore_envelope(session,"center").clips[0]
    assert restored.source_start==0
    assert restored.start==35
