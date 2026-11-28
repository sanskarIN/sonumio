"""Exact meter-aware click generation and proof the source is untouched."""
from dataclasses import replace
from fractions import Fraction
import random
import pytest
from sonumio.midi_workstation.midi_click_track import ClickTrackOptions,append_click_track
from sonumio.midi_workstation.model import MidiEvent,MidiFile,MidiTrack,TimeDivision
from sonumio.midi_workstation.smf import encode_smf,parse_smf
from sonumio.midi_workstation.contracts import MidiWorkstationError,MidiLimitError


def e(tick,kind,channel,*args):return MidiEvent.channel(tick,kind,channel,*args)


def source(*,fmt=1,ppqn=480,ends=(3840,),meters=(),with_drum=False,smpte=False):
    conductor=[MidiEvent.meta(t,0x58,bytes((n,{2:1,4:2,8:3,16:4}[d],24,8))) for t,n,d in meters]
    if not conductor:conductor=[MidiEvent.meta(0,0x58,bytes((4,2,24,8)))]
    if with_drum:conductor.append(e(0,0x9,9,36,110));conductor.append(e(60,0x8,9,36,0))
    musical=[e(min(100,max(ends)//4),0x9,0,60,100),
             e(min(200,max(ends)//2),0x8,0,60,0)]
    if fmt==0:tracks=(MidiTrack.from_events(tuple(conductor+musical),end=max(ends)),)
    else:tracks=(MidiTrack.from_events(tuple(conductor),end=max(ends)),
                 MidiTrack.from_events(tuple(musical),end=max(ends)))
    division=TimeDivision(None,-25,40) if smpte else TimeDivision(ppqn)
    return parse_smf(encode_smf(MidiFile(fmt,division,tracks)))


def clicks(result):
    return [e for e in result.midi.tracks[-1].events if e.is_note_on]


def test_four_four_two_bars_are_eight_clicks_and_two_accents():
    midi=source()
    result=append_click_track(midi)
    assert len(clicks(result))==8
    assert [e.tick for e in clicks(result)]==list(range(0,3840,480))
    assert [e.data[0] for e in clicks(result)]==[37,42,42,42,37,42,42,42]
    assert result.receipt.accents==2
    assert result.receipt.ordinary_clicks==6
    assert result.receipt.rounded_positions==0
    assert result.midi.tracks[:-1]==midi.midi.tracks
    assert result.midi.format==1


@pytest.mark.parametrize('meter,expected',[
    ((3,4),[0,480,960,1440,1920,2400,2880,3360]),
    ((6,8),[0,240,480,720,960,1200,1440,1680,1920,2160,2400,2640,2880,3120,3360,3600]),
    ((2,2),[0,960,1920,2880]),
])
def test_meters_have_exact_subquarter_grid(meter,expected):
    n,d=meter
    s=source(meters=((0,n,d),))
    output=append_click_track(s)
    assert [e.tick for e in clicks(output)]==expected


def test_midbar_meter_change_starts_new_accent():
    s=source(meters=((0,4,4),(900,3,4)))
    out=append_click_track(s)
    ticks=[e.tick for e in clicks(out)]
    assert 900 in ticks
    assert [e.data[0] for e in clicks(out) if e.tick==900]==[37]
    assert out.receipt.accents>=2


def test_source_sha_and_duration_preserved():
    s=source()
    before=encode_smf(s.midi)
    out=append_click_track(s)
    assert out.receipt.source_sha256==s.sha256
    assert encode_smf(s.midi)==before
    assert out.midi.end==s.midi.end
    assert parse_smf(out.encoded).midi==out.midi


def test_format_zero_needs_explicit_promotion():
    s=source(fmt=0)
    with pytest.raises(MidiWorkstationError,match='explicit conversion'):
        append_click_track(s)
    output=append_click_track(s,ClickTrackOptions(promote_format0=True))
    assert output.midi.format==1
    assert output.midi.tracks[0]==s.midi.tracks[0]


def test_drum_channel_collision_fails_closed():
    s=source(with_drum=True)
    with pytest.raises(MidiWorkstationError,match='percussion'):
        append_click_track(s)
    result=append_click_track(s,ClickTrackOptions(allow_existing_percussion=True))
    assert result.receipt.shared_percussion_authorized


def test_smpte_requires_ppqn():
    with pytest.raises(MidiWorkstationError,match='SMPTE'):
        append_click_track(source(smpte=True))


def test_note_gate_is_clipped_on_final_bar():
    s=source(ends=(1900,))
    out=append_click_track(s,ClickTrackOptions(gate_ticks=600))
    assert out.receipt.clipped_gates>0
    assert all(e.tick<=1900 for e in out.midi.tracks[-1].events)


def test_clicks_are_bit_identical_across_replays():
    s=source()
    first=append_click_track(s).encoded
    for _ in range(12):assert append_click_track(s).encoded==first


def test_click_maximum_notes_budget_prevents_partial_result():
    with pytest.raises(MidiLimitError,match='click exceeds'):
        append_click_track(source(),ClickTrackOptions(maximum_notes=1))


def test_nonintegral_beat_rounding_requires_permission():
    s=source(ppqn=7,ends=(84,),meters=((0,6,8),))
    with pytest.raises(MidiWorkstationError,match='represented'):
        append_click_track(s,ClickTrackOptions(rounding='exact'))
    result=append_click_track(s,ClickTrackOptions(rounding='nearest'))
    assert result.receipt.rounded_positions>0


def test_unrepresentable_distinct_beats_rejected():
    s=source(ppqn=1,ends=(12,),meters=((0,6,16),))
    with pytest.raises(MidiWorkstationError):append_click_track(s)


@pytest.mark.parametrize('flag',['promote_format0','allow_existing_percussion'])
def test_policy_type_validation(flag):
    with pytest.raises(MidiWorkstationError):ClickTrackOptions(**{flag:1})


@pytest.mark.parametrize('pitch',[-1,128,True])
def test_invalid_percussion_note_pitch(pitch):
    with pytest.raises(MidiWorkstationError):ClickTrackOptions(accent_pitch=pitch)


@pytest.mark.parametrize('velocity',[-1,0,128,True])
def test_velocity_has_exact_bounds(velocity):
    with pytest.raises(MidiWorkstationError):ClickTrackOptions(ordinary_velocity=velocity)


def test_zero_duration_click_denied():
    with pytest.raises(MidiWorkstationError):ClickTrackOptions(gate_ticks=0)


def test_format_two_rejected_even_with_valid_meters():
    s=source();mixed=MidiFile(2,s.midi.division,s.midi.tracks)
    parsed=parse_smf(encode_smf(mixed))
    with pytest.raises(MidiWorkstationError,match='format 2'):
        append_click_track(parsed)


def test_click_onset_is_after_note_off_when_on_same_tick():
    s=source()
    out=append_click_track(s,ClickTrackOptions(gate_ticks=480))
    track=out.midi.tracks[-1]
    boundary=[e for e in track.events if e.tick==480]
    assert boundary[0].is_note_off
    assert boundary[1].is_note_on


def test_many_random_meter_changes_are_replayable():
    rng=random.Random(119)
    for _ in range(75):
        n=rng.choice((2,3,4,5,6,7))
        d=rng.choice((2,4,8,16))
        s=source(meters=((0,n,d),))
        out=append_click_track(s,ClickTrackOptions(gate_ticks=1))
        assert parse_smf(out.encoded).midi==out.midi
        assert out.receipt.created_clicks==len(clicks(out))
