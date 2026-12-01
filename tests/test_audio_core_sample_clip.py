from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import math
import zipfile

import numpy as np
import pytest

from sonumio.audio_core.contracts import make_buffer
from sonumio.audio_core.errors import AudioContractError, AudioFormatError, AudioIntegrityError, AudioLimitError
from sonumio.audio_core.sample_asset_identity import SourceIdentity
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_clip_model import (AudioClip, ClipGainCurve, ClipGainPoint, ClipRegion, ClipSession, ClipTrack)
from sonumio.audio_core.sample_clip_render import (ClipRenderOptions, PreparedClipSession, inspect_clip_render, render_clips)
from sonumio.audio_core.sample_clip_edit import (subclip, trim_clip, split_clip, move_clip, slip_clip,
    duplicate_clip, delete_clip, extract_region, ripple_delete, insert_silence, crossfade_clips)
from sonumio.audio_core.sample_clip_io import (create_clip_bundle, verify_clip_bundle, read_clip_bundle,
    publish_clip_bundle, encode_session, parse_session, session_sha256)


def setup(channels=1):
    signal = make_buffer(np.arange(40,dtype=np.float32)/40, 8000)
    curve = ClipGainCurve((ClipGainPoint(0,.4),ClipGainPoint(8,1),ClipGainPoint(19,.8)))
    clips = (AudioClip('first','a','source',2,3,23,fade_in=6,fade_out=5,curve=curve),
             AudioClip('second','b','source',15,5,20,reverse=True,gain=.7))
    tracks = (ClipTrack('a',curve=ClipGainCurve((ClipGainPoint(0,.5),ClipGainPoint(20,.8),ClipGainPoint(39,.3)))),ClipTrack('b',gain=.5))
    return ClipSession(8000,40,channels,(SourceIdentity.from_audio('source',signal),),tracks,clips,master_gain=.8), {'source':signal}


def render(s, sources, region=None, block=7, **opts):
    return render_clips(s,sources,ClipRenderOptions(region or s.region,block,**opts))


@pytest.mark.parametrize('channels',[1,2])
@pytest.mark.parametrize('block',[1,2,3,7,16,40])
def test_block_and_region_exact(channels,block):
    s,src=setup(channels)
    reference=render(s,src,block=40,retain_tracks=('a','b'))
    out=render(s,src,block=block,retain_tracks=('a','b'))
    np.testing.assert_array_equal(out.audio.samples,reference.audio.samples)
    for name in ('a','b'): np.testing.assert_array_equal(out.tracks[name].samples,reference.tracks[name].samples)
    part=render(s,src,ClipRegion(5,27),block=block,retain_tracks=('a',))
    np.testing.assert_array_equal(part.audio.samples,reference.audio.samples[:,5:27])
    np.testing.assert_array_equal(part.tracks['a'].samples,reference.tracks['a'].samples[:,5:27])


@pytest.mark.parametrize('shape',['linear','equal-power','smoothstep'])
@pytest.mark.parametrize('reverse',[False,True])
def test_independent_scalar_fade_reference(shape,reverse):
    s,src=setup();clip=replace(s.clips[0],fade_shape=shape,reverse=reverse,curve=None)
    s=replace(s,clips=(clip,),tracks=(ClipTrack('a'),),master_gain=1)
    actual=render(s,src).audio.samples[0]
    expected=np.zeros(s.frames)
    for i in range(clip.frames):
        a=min(1.,i/(clip.fade_in-1));b=min(1.,(clip.frames-i-1)/(clip.fade_out-1))
        f=lambda x:x if shape=='linear' else math.sin(x*math.pi/2) if shape=='equal-power' else x*x*(3-2*x)
        source_index=clip.source_stop-1-i if reverse else clip.source_start+i
        expected[clip.start+i]=float(src['source'].samples[0,source_index])*f(a)*f(b)
    np.testing.assert_allclose(actual,expected,atol=2e-8)


@pytest.mark.parametrize('reverse',[False,True])
@pytest.mark.parametrize('cut',[3,6,12,20,21])
def test_split_retains_envelope(reverse,cut):
    s,src=setup();s=replace(s,clips=(replace(s.clips[0],reverse=reverse),s.clips[1]))
    out=split_clip(s,'first',cut,'right')
    assert out.clips[-1].envelope_offset==cut-s.clips[0].start
    np.testing.assert_array_equal(render(s,src).audio.samples,render(out,src).audio.samples)


@pytest.mark.parametrize('reverse',[False,True])
def test_trim_does_not_restart_fade(reverse):
    s,src=setup();c=replace(s.clips[0],reverse=reverse);s=replace(s,clips=(c,))
    trimmed=trim_clip(s,c.name,ClipRegion(5,16))
    expected=render(s,src).audio.samples.copy();expected[:,:5]=0;expected[:,16:]=0
    np.testing.assert_array_equal(render(trimmed,src).audio.samples,expected)


@pytest.mark.parametrize('start,stop',[(0,1),(0,40),(3,19),(9,39),(35,40),(20,21)])
def test_extract_matches_original(start,stop):
    s,src=setup();r=ClipRegion(start,stop)
    cropped=extract_region(s,r)
    np.testing.assert_allclose(render(cropped,src).audio.samples,render(s,src).audio.samples[:,start:stop],atol=2e-8)


@pytest.mark.parametrize('start,stop',[(0,1),(0,15),(4,19),(12,16),(19,30),(38,40),(1,39)])
def test_ripple_matches_concatenated_original(start,stop):
    s,src=setup();before=render(s,src).audio.samples
    out=ripple_delete(s,ClipRegion(start,stop))
    assert out.frames==s.frames-(stop-start)
    np.testing.assert_allclose(render(out,src).audio.samples,np.concatenate((before[:,:start],before[:,stop:]),axis=1),atol=2e-8)


@pytest.mark.parametrize('frame',[0,2,4,15,21,35,40])
def test_insert_silence_preserves_existing_audio(frame):
    s,src=setup();before=render(s,src).audio.samples
    out=insert_silence(s,frame,9)
    np.testing.assert_allclose(render(out,src).audio.samples,np.concatenate((before[:,:frame],np.zeros((1,9)),before[:,frame:]),axis=1),atol=2e-8)


@pytest.mark.parametrize('shape',['linear','equal-power','smoothstep'])
def test_crossfade_amplitude_reference(shape):
    src=make_buffer(np.ones(12,dtype=np.float32),8000)
    s=ClipSession(8000,16,1,(SourceIdentity.from_audio('src',src),),(ClipTrack('a'),),
        (AudioClip('a','a','src',0,0,10),AudioClip('b','a','src',6,0,10)))
    out=render(crossfade_clips(s,'a','b',4,shape=shape),{'src':src}).audio.samples[0]
    expected=np.ones(16)
    if shape=='equal-power':
        t=np.arange(4)/3;expected[6:10]=np.sin(t*np.pi/2)+np.cos(t*np.pi/2)
    np.testing.assert_allclose(out,expected,atol=1e-7)


def test_move_slip_duplicate_delete_are_non_destructive():
    s,src=setup();old=s.clips[0];digest=session_sha256(s)
    moved=move_clip(s,'first',7,'b');slipped=slip_clip(moved,'first',10)
    dup=duplicate_clip(slipped,'first','duplicate',0,'a')
    gone=delete_clip(dup,'first')
    assert gone.clips[-1].name=='duplicate' and gone.clips[-1].source_start==10
    assert session_sha256(s)==digest and s.clips[0]==old
    assert src['source'].samples.flags.writeable is False


def test_track_mute_solo_and_stereo_balance():
    s,src=setup(2);s=replace(s,tracks=(replace(s.tracks[0],pan=1),replace(s.tracks[1],mute=True)))
    out=render(s,src,retain_tracks=('a','b'))
    assert not np.any(out.audio.samples[0]) and np.any(out.audio.samples[1])
    assert not np.any(out.tracks['b'].samples)
    assert not np.any(render(s,src,solo_tracks=('b',)).audio.samples)


def test_half_open_polyphony():
    s,src=setup();s=replace(s,clips=(AudioClip('one','a','source',0,0,10),AudioClip('two','a','source',10,0,10)))
    assert inspect_clip_render(s,ClipRenderOptions(s.region)).voices==1
    s=replace(s,clips=(s.clips[0],replace(s.clips[1],start=9)))
    assert inspect_clip_render(s,ClipRenderOptions(s.region)).voices==2


def test_voice_limit_before_render():
    s,src=setup();s=replace(s,clips=tuple(AudioClip(f'c{i}','a','source',0,0,2) for i in range(65)))
    with pytest.raises(AudioLimitError,match='voice'):inspect_clip_render(s,ClipRenderOptions(s.region))


@pytest.mark.parametrize('mutation',[lambda s:replace(s,frames=1),lambda s:replace(s,channels=3),lambda s:replace(s,assets=()),
    lambda s:replace(s,clips=(*s.clips,s.clips[0])),lambda s:replace(s,tracks=(*s.tracks,s.tracks[0])),
    lambda s:replace(s,master_gain=float('nan')),lambda s:replace(s,clips=(replace(s.clips[0],source_stop=41),)),
    lambda s:replace(s,clips=(replace(s.clips[0],pan=.5),))])
def test_session_contracts(mutation):
    s,_=setup()
    with pytest.raises((SequenceError,AudioContractError)):mutation(s)


@pytest.mark.parametrize('mutation',[{'fade_in':40},{'fade_shape':'bad'},{'reverse':1},{'envelope_offset':1},{'gain':float('inf')},{'source_stop':3}])
def test_clip_contracts(mutation):
    s,_=setup()
    with pytest.raises((SequenceError,AudioContractError)):replace(s.clips[0],**mutation)


def test_integrity_and_repeated_render():
    s,src=setup();prepared=PreparedClipSession(s,src,ClipRenderOptions(s.region,7))
    np.testing.assert_array_equal(prepared.render().audio.samples,prepared.render().audio.samples)
    with pytest.raises(AudioIntegrityError):render(s,{'source':make_buffer(np.zeros(40,dtype=np.float32),8000)})
    with pytest.raises(SequenceError):render(s,{})


def test_overrange_report_preserves_pcm():
    s,src=setup();s=replace(s,clips=(replace(s.clips[0],gain=4),),tracks=(ClipTrack('a',4),),master_gain=4)
    out=render(s,src)
    assert out.summary()['master']['overrange_samples']>0
    assert out.summary()['clipping_applied'] is False


def test_json_and_archive_roundtrip():
    s,src=setup(2);assert parse_session(encode_session(s))==s
    data=create_clip_bundle(s,src);assert data==create_clip_bundle(s,src)
    checked=verify_clip_bundle(data,expected_sha256=sha256(data).hexdigest())
    assert checked.session==s and checked.summary()['source_pcm_verified']
    np.testing.assert_array_equal(checked.prepare().render().audio.samples,render(s,src).audio.samples)


@pytest.mark.parametrize('mutation',[lambda x:x.replace(b'"format":',b'"unknown":'),lambda x:x.replace(b'"frames":40',b'"frames":40,"frames":40',1),lambda x:x.replace(b'"master_gain":0.8',b'"master_gain":NaN')])
def test_strict_manifest(mutation):
    s,_=setup()
    with pytest.raises((SequenceError,AudioContractError)):parse_session(mutation(encode_session(s)))


def tamper_archive(data, *, member, mutate):
    out=BytesIO()
    with zipfile.ZipFile(BytesIO(data)) as original,zipfile.ZipFile(out,'w') as changed:
        for info in original.infolist():
            raw=original.read(info);changed.writestr(info,mutate(raw) if info.filename==member else raw)
    return out.getvalue()


def test_tampered_source_and_manifest_refused():
    s,src=setup();data=create_clip_bundle(s,src)
    with pytest.raises(AudioIntegrityError):verify_clip_bundle(tamper_archive(data,member='pcm/000.f32le',mutate=lambda r:bytes([r[0]^1])+r[1:]))
    with pytest.raises(AudioFormatError):verify_clip_bundle(tamper_archive(data,member='clip-session.json',mutate=lambda r:r+b' '))
    with pytest.raises(AudioFormatError):verify_clip_bundle(data+b'garbage')
    with pytest.raises(AudioIntegrityError):verify_clip_bundle(data,expected_sha256='0'*64)


def test_atomic_bundle_publication(tmp_path):
    s,src=setup();p=tmp_path/'session.zip'
    with pytest.raises(AudioIntegrityError):publish_clip_bundle(p,s,src,expected_sha256='0'*64)
    assert not p.exists()
    verified=publish_clip_bundle(p,s,src)
    assert read_clip_bundle(p).archive_sha256==verified.archive_sha256
    original=p.read_bytes()
    with pytest.raises(FileExistsError):publish_clip_bundle(p,replace(s,master_gain=.1),src)
    assert p.read_bytes()==original
    assert publish_clip_bundle(p,replace(s,master_gain=.1),src,overwrite=True).session.master_gain==.1


def test_empty_clip_session_supported():
    s=ClipSession(8000,10,1,(),(ClipTrack('empty'),),())
    checked=verify_clip_bundle(create_clip_bundle(s,{}))
    assert not np.any(checked.prepare().render().audio.samples)
