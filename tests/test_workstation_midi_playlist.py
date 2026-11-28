"""Atomic multi-clip composition, repeatability, routing and fail-closed conflicts."""
from dataclasses import asdict,replace
from hashlib import sha256
import json
import random
import pytest
from sonumio.midi_workstation.contracts import (
    MidiWorkstationError,MidiFormatError,MidiIntegrityError,MidiLimitError,
)
from sonumio.midi_workstation.midi_playlist import (
    MidiPlaylistPlacement,MidiPlaylist,encode_playlist,decode_playlist,
    preflight_playlist,compile_playlist,
)
from sonumio.midi_workstation.midi_regions import (
    MidiRegion,ClipNote,ClipControl,encode_region,
)
from sonumio.midi_workstation.model import (
    MidiEvent,MidiFile,MidiTrack,TimeDivision,
)
from sonumio.midi_workstation.smf import encode_smf,parse_smf


def evt(t,k,ch,*data):return MidiEvent.channel(t,k,ch,*data)


def target(*tracks,end=1920):
    if not tracks:
        tracks=((evt(0,0xC,0,11),evt(10,0x9,0,60,80),
                 evt(110,0x8,0,60,0)),)
    m=MidiFile(0 if len(tracks)==1 else 1,TimeDivision(480),
               tuple(MidiTrack.from_events(tuple(t),end=end) for t in tracks))
    return parse_smf(encode_smf(m))


def region(pitch=64,*,duration=240,velocity=100,controls=()):
    r=MidiRegion('a'*64,0,0,duration,(ClipNote(0,duration//2,pitch,velocity,0),),
                 tuple(controls))
    return encode_region(r)


def placement(tick=200,pitch=64,track=0,channel=0,repeats=1,**kwargs):
    raw=region(pitch)
    return MidiPlaylistPlacement(sha256(raw).hexdigest(),raw,track,channel,tick,repeats,
                                 **kwargs)


def plan(src,*places):
    return MidiPlaylist(src.sha256,tuple(places))


def note_on(mid):
    return [e for e in mid.events if e.is_note_on]


def test_single_clip_compiles_and_preserves_original():
    src=target()
    old=encode_smf(src.midi)
    p=plan(src,placement())
    result=compile_playlist(src,p)
    assert [e.data[0] for e in note_on(result.midi)]==[60,64]
    assert result.receipt.notes_added==1
    assert result.receipt.controllers_added==0
    assert result.receipt.placements==1
    assert encode_smf(src.midi)==old
    assert parse_smf(result.binary).midi==result.midi


def test_two_clips_same_pitch_without_overlap():
    src=target()
    a=placement(tick=200)
    b=placement(tick=600)
    result=compile_playlist(src,plan(src,a,b))
    assert [e.tick for e in note_on(result.midi)]==[10,200,600]
    assert len(result.receipt.intermediate_digests)==2
    assert result.receipt.per_placement_receipts[0]['placed_notes']==1


def test_repeated_pattern_compiles_all_note_ons():
    src=target()
    p=plan(src,placement(tick=200,repeats=4))
    result=compile_playlist(src,p)
    assert [e.tick for e in note_on(result.midi)]==[10,200,440,680,920]
    assert result.receipt.notes_added==4


def test_cross_track_independent_channel_compilation():
    src=target((evt(0,0xC,0,11),), (evt(0,0xC,2,12),),end=1920)
    a=placement(tick=100,track=0,channel=0,pitch=64)
    b=placement(tick=200,track=1,channel=2,pitch=67)
    result=compile_playlist(src,plan(src,a,b))
    assert [e.data[0] for e in note_on(result.midi)]==[64,67]
    assert result.receipt.placements==2


def test_clips_colliding_with_original_same_pitch_rejected():
    src=target()
    with pytest.raises(MidiWorkstationError,match='overlaps'):
        compile_playlist(src,plan(src,placement(tick=10,pitch=60)))


def test_two_clips_colliding_with_each_other_rejected_atomically():
    src=target()
    previous=encode_smf(src.midi)
    a=placement(tick=200,pitch=64)
    b=placement(tick=250,pitch=64)
    with pytest.raises(MidiWorkstationError,match='overlaps'):
        compile_playlist(src,plan(src,a,b))
    assert encode_smf(src.midi)==previous


def test_different_pitches_can_overlap():
    src=target()
    a=placement(tick=200,pitch=64)
    b=placement(tick=250,pitch=67)
    result=compile_playlist(src,plan(src,a,b))
    assert len(note_on(result.midi))==3


def test_repeated_end_is_exact_half_open_without_collision():
    src=target()
    raw=region(66,duration=240)
    r=MidiRegion('a'*64,0,0,120,(ClipNote(0,120,66,100,0),),())
    data=encode_region(r)
    p=MidiPlaylistPlacement(sha256(data).hexdigest(),data,0,0,300,3)
    result=compile_playlist(src,plan(src,p))
    assert [e.tick for e in note_on(result.midi)]==[10,300,420,540]


def test_preflight_counts_and_destination_routes():
    src=target()
    placements=(placement(tick=200),placement(tick=600,repeats=3,pitch=70))
    report=preflight_playlist(src,plan(src,*placements))
    assert report.total_placements==2
    assert report.declared_notes==4
    assert report.declared_note_events==8
    assert report.destination_tracks==(0,)
    assert report.destination_channels==(0,)
    assert not report.as_dict()['MIDI_written']


def test_preflight_refuses_end_overrun():
    src=target(end=960)
    with pytest.raises(MidiLimitError,match='end'):
        preflight_playlist(src,plan(src,placement(tick=840,repeats=2)))


def test_preflight_refuses_bad_destination_track():
    src=target()
    with pytest.raises(MidiWorkstationError,match='nonexistent'):
        preflight_playlist(src,plan(src,placement(track=5)))


def test_source_revision_pin_is_enforced():
    src=target()
    stale=replace(plan(src,placement()),target_midi_sha256='f'*64)
    with pytest.raises(MidiIntegrityError,match='stale'):
        compile_playlist(src,stale)


def test_pinned_final_output_digest_guard():
    src=target()
    original=plan(src,placement())
    with pytest.raises(MidiIntegrityError,match='pinned output'):
        compile_playlist(src,replace(original,expected_output_sha256='f'*64))
    correct=compile_playlist(src,original)
    assert compile_playlist(src,replace(original,
         expected_output_sha256=correct.receipt.resulting_sha256)).binary==correct.binary


def test_playlist_json_exact_roundtrip():
    src=target()
    playlist=plan(src,placement(tick=300,transpose=2,velocity_percent=70))
    raw=encode_playlist(playlist)
    assert decode_playlist(raw)==playlist
    assert playlist.sha256==sha256(raw).hexdigest()


def test_reject_noncanonical_json_and_duplicate_keys():
    p=plan(target(),placement())
    raw=encode_playlist(p)
    with pytest.raises(MidiFormatError):
        decode_playlist(raw.replace(b'"protocol":',b' "protocol":'))
    with pytest.raises(MidiFormatError):
        decode_playlist(raw.replace(b'"protocol":',b'"protocol":{},"protocol":'))


def test_reject_unknown_schema_fields():
    raw=plan(target(),placement()).as_dict()
    raw['external_code']='subprocess.call(...)'
    with pytest.raises(MidiFormatError):
        decode_playlist(json.dumps(raw).encode(),require_canonical=False)


def test_reject_nonhex_embedded_clip():
    raw=plan(target(),placement()).as_dict()
    raw['placements'][0]['clip_hex']='x'
    with pytest.raises(MidiFormatError):
        decode_playlist(json.dumps(raw).encode(),require_canonical=False)


def test_reject_clip_digest_mismatch():
    p=placement()
    with pytest.raises(MidiIntegrityError):
        replace(p,clip_sha256='f'*64)


def test_reject_duplicate_placements():
    src=target()
    p=placement()
    with pytest.raises(MidiFormatError,match='unique'):
        plan(src,p,p)


def test_reject_unsorted_placements():
    src=target()
    with pytest.raises(MidiFormatError,match='sorted'):
        plan(src,placement(tick=700),placement(tick=100))


def test_performance_content_not_reinterpreted_as_audio():
    src=target()
    result=compile_playlist(src,plan(src,placement()))
    report=result.receipt.as_dict()
    assert report['hardware_output_performed'] is False
    assert report['model_inference'] is False
    assert report['intermediate_artifacts_published'] is False


def test_controller_clip_paste_is_repeatable():
    src=target()
    control=ClipControl(40,'cc',7,66)
    r=MidiRegion('a'*64,0,0,120,(),(control,))
    raw=encode_region(r)
    p=MidiPlaylistPlacement(sha256(raw).hexdigest(),raw,0,0,240,3)
    result=compile_playlist(src,plan(src,p))
    assert result.receipt.controllers_added==3
    assert sum(1 for e in result.midi.events if e.kind==0xB)==3


def test_playlist_randomized_replay_determinism():
    rng=random.Random(9902)
    src=target()
    for _ in range(100):
        pitch=rng.randrange(61,99)
        tick=rng.randrange(200,1000)
        p=plan(src,placement(tick=tick,pitch=pitch))
        one=compile_playlist(src,p)
        two=compile_playlist(src,p)
        assert one.binary==two.binary
        assert one.receipt.as_dict()==two.receipt.as_dict()
        assert one.receipt.resulting_sha256==sha256(one.binary).hexdigest()
