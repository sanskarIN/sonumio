from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest

from sonumio.audio_core.contracts import make_buffer
from sonumio.audio_core.errors import AudioIntegrityError
from sonumio.audio_core.sample_asset_identity import SourceIdentity
from sonumio.audio_core.sample_clip_clipboard import (
    ClipClipboard, clear_region, copy_region, cut_region, decode_clipboard,
    encode_clipboard, paste_region,
)
from sonumio.audio_core.sample_clip_model import (
    AudioClip, ClipGainCurve, ClipGainPoint, ClipRegion, ClipSession, ClipTrack,
)
from sonumio.audio_core.sample_clip_render import ClipRenderOptions, render_clips
from sonumio.audio_core.sample_sequence import SequenceError


def fixture():
    source = make_buffer(np.linspace(-.3,.5,100,dtype=np.float32)[None,:],8000)
    session = ClipSession(8000,120,1,(SourceIdentity.from_audio("sample",source),),
        (ClipTrack("a"),ClipTrack("b")),
        (AudioClip("one","a","sample",10,5,55,fade_in=7,fade_out=9,reverse=True,
                   curve=ClipGainCurve((ClipGainPoint(0,.2),ClipGainPoint(40,.8)))),
         AudioClip("two","b","sample",30,50,90)))
    return session, {"sample":source}


def render(session,sources,region=None):
    return render_clips(session,sources,ClipRenderOptions(region or session.region,block_frames=11)).audio.samples


def test_cropped_clipboard_preserves_envelopes():
    session,sources=fixture()
    region=ClipRegion(20,50)
    clip=copy_region(session,sources,region)
    assert clip.session.frames==30
    assert clip.session.clips[0].envelope_offset==10
    assert clip.session.clips[0].source_stop==45
    np.testing.assert_array_equal(render(session,sources,region),render(clip.session,clip.sources))


def test_cut_and_paste_restores_pcm():
    session,sources=fixture()
    region=ClipRegion(23,41)
    cut=cut_region(session,sources,region)
    np.testing.assert_array_equal(render(cut.edit.session,cut.edit.sources)[:,23:41],0)
    restored=paste_region(cut.edit.session,cut.edit.sources,cut.clipboard,23)
    np.testing.assert_array_equal(render(session,sources),render(restored.edit.session,restored.edit.sources))
    assert len(restored.edit.session.assets)==1
    assert len(restored.edit.session.clips)>len(session.clips)


def test_clear_only_selected_tracks():
    session,sources=fixture()
    after=clear_region(session,ClipRegion(35,45),tracks=("a",))
    assert next(c for c in after.clips if c.name=="two")==session.clips[1]
    assert sum(c.frames for c in after.clips if c.track=="a")==40


def test_paste_explicit_track_mapping():
    session,sources=fixture()
    clipboard=copy_region(session,sources,ClipRegion(10,30),tracks=("a",))
    result=paste_region(session,sources,clipboard,90,track_map={"a":"b"})
    inserted=next(c for c in result.edit.session.clips if c.name==result.clip_map["one"])
    assert inserted.track=="b"
    assert inserted.start==90
    assert result.asset_map["sample"]=="sample"


@pytest.mark.parametrize("mapping",[{},{"a":"unknown"},{"a":"a","b":"b"},["a"]])
def test_reject_invalid_track_mapping(mapping):
    session,sources=fixture()
    clipboard=copy_region(session,sources,ClipRegion(10,30),tracks=("a",))
    with pytest.raises(SequenceError):
        paste_region(session,sources,clipboard,0,track_map=mapping)


def test_paste_avoids_source_collision():
    session,sources=fixture()
    clipboard=copy_region(session,sources,ClipRegion(10,30),tracks=("a",))
    other=make_buffer(np.zeros((1,100),dtype=np.float32),8000)
    dest=replace(session,assets=(SourceIdentity.from_audio("sample",other),),clips=())
    result=paste_region(dest,{"sample":other},clipboard,0)
    new_name=result.asset_map["sample"]
    assert new_name!="sample"
    assert result.edit.sources[new_name] is sources["sample"]
    assert result.edit.sources["sample"] is other
    np.testing.assert_array_equal(render(result.edit.session,result.edit.sources)[:,:20],
                                  render(clipboard.session,clipboard.sources))


def test_replace_region_keeps_other_tracks():
    session,sources=fixture()
    clipboard=copy_region(session,sources,ClipRegion(10,20),tracks=("a",))
    result=paste_region(session,sources,clipboard,35,replace_region=True)
    assert session.clips[1] in result.edit.session.clips
    assert sum(c.frames for c in result.edit.session.clips if c.track=="a")==50


def test_clipboard_archive_and_digest():
    session,sources=fixture()
    clipboard=copy_region(session,sources,ClipRegion(10,50))
    data=encode_clipboard(clipboard)
    digest=sha256(data).hexdigest()
    decoded=decode_clipboard(data,expected_sha256=digest)
    assert encode_clipboard(decoded)==data
    with pytest.raises(AudioIntegrityError):
        paste_region(session,sources,decoded,0,expected_clipboard_sha256="0"*64)
    paste_region(session,sources,decoded,0,expected_clipboard_sha256=digest)


def test_clipboard_excludes_track_processing():
    session,sources=fixture()
    session=replace(session,tracks=(ClipTrack("a",gain=.3,mute=True),ClipTrack("b")),master_gain=.5)
    clipboard=copy_region(session,sources,ClipRegion(10,30),tracks=("a",))
    assert clipboard.session.tracks==(ClipTrack("a"),)
    assert clipboard.session.master_gain==1
    with pytest.raises(SequenceError,match="processing"):
        ClipClipboard(replace(clipboard.session,master_gain=.5),clipboard.sources)


def test_reject_outside_session():
    session,sources=fixture()
    clipboard=copy_region(session,sources,ClipRegion(10,30),tracks=("a",))
    with pytest.raises(SequenceError):
        paste_region(session,sources,clipboard,101)
    with pytest.raises(SequenceError):
        copy_region(session,sources,ClipRegion(0,121))


def test_empty_clipboard_can_clear_region():
    session,sources=fixture()
    clipboard=copy_region(session,sources,ClipRegion(100,110),tracks=("a",))
    assert not clipboard.session.clips
    assert not clipboard.sources
    result=paste_region(session,sources,clipboard,20,replace_region=True)
    assert sum(c.frames for c in result.edit.session.clips if c.track=="a")==40


def test_selected_tracks_must_be_unique():
    session,sources=fixture()
    with pytest.raises(SequenceError):
        copy_region(session,sources,ClipRegion(10,30),tracks=("a","a"))
