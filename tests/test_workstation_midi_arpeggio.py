"""Reproducible, bounded note-level original symbolic arpeggio overlays."""
import hashlib
import random
import pytest
from sonumio.midi_workstation.midi_arpeggio import ArpeggioOptions,arpeggiate_midi
from sonumio.midi_workstation.model import MidiEvent,MidiFile,MidiTrack,TimeDivision
from sonumio.midi_workstation.smf import encode_smf,parse_smf
from sonumio.midi_workstation.contracts import MidiWorkstationError,MidiLimitError


def e(t,k,c,*x):return MidiEvent.channel(t,k,c,*x)


def chords(*,fmt=1,notes=(60,64,67),onset=100,stop=700,extra=(),source_ch=0):
    events=[e(0,0xc,source_ch,0)]
    events.extend(e(onset,0x9,source_ch,p,100) for p in notes)
    events.extend(e(stop,0x8,source_ch,p,0) for p in notes)
    events.extend(extra)
    track=MidiTrack.from_events(tuple(events),end=960)
    if fmt==0:tracks=(track,)
    else:tracks=(MidiTrack.from_events((MidiEvent.meta(0,0x51,(500000).to_bytes(3,'big')),),end=960),track)
    return parse_smf(encode_smf(MidiFile(fmt,TimeDivision(480),tracks)))


def opts(**kw):return ArpeggioOptions(track=1,channel=0,**kw)


def note_ons(result):return [x for x in result.midi.tracks[-1].events if x.is_note_on]


def test_three_note_chord_creates_arpeggiated_overlay():
    s=chords();out=arpeggiate_midi(s,opts())
    assert [x.data[0] for x in note_ons(out)]==[60,64,67,60,64]
    assert [x.tick for x in note_ons(out)]==[100,220,340,460,580]
    assert out.receipt.source_chords==1
    assert out.receipt.written_notes==5
    assert out.receipt.output_track==2
    assert out.receipt.output_channel==1
    assert out.midi.tracks[:-1]==s.midi.tracks


@pytest.mark.parametrize('pattern,expected',[
  ('up',(60,64,67)),('down',(67,64,60)),('updown',(60,64,67)),
])
def test_transparent_arpeggio_cycle_modes(pattern,expected):
    s=chords(stop=460)
    out=arpeggiate_midi(s,opts(pattern=pattern))
    assert tuple(x.data[0] for x in note_ons(out))==expected


def test_updown_reverses_without_repeating_extreme_endpoints():
    s=chords(stop=700)
    out=arpeggiate_midi(s,opts(pattern='updown'))
    assert [x.data[0] for x in note_ons(out)]==[60,64,67,64,60]


def test_source_events_and_conductor_unchanged():
    s=chords();before=encode_smf(s.midi)
    out=arpeggiate_midi(s,opts())
    assert out.midi.tracks[:-1]==s.midi.tracks
    assert encode_smf(s.midi)==before
    assert parse_smf(out.encoded).midi==out.midi


def test_deterministic_seeded_random_permutation():
    s=chords(notes=(60,62,64,67),stop=920)
    a=arpeggiate_midi(s,opts(pattern='seeded-random',seed=451))
    b=arpeggiate_midi(s,opts(pattern='seeded-random',seed=451))
    assert a.encoded==b.encoded
    assert sorted(x.data[0] for x in note_ons(a)[:4])==[60,62,64,67]


def test_octave_variants_generate_one_extended_cycle():
    s=chords(stop=820)
    out=arpeggiate_midi(s,opts(octaves=2))
    assert [x.data[0] for x in note_ons(out)[:6]]==[60,64,67,72,76,79]


def test_overflowing_octaves_are_recorded_not_wrapped():
    s=chords(notes=(117,120,125),stop=700)
    out=arpeggiate_midi(s,opts(octaves=2))
    assert out.receipt.truncated_octave_candidates==3
    assert all(x.data[0]<=127 for x in note_ons(out))


def test_selected_track_and_channel_is_required():
    s=chords()
    with pytest.raises(MidiWorkstationError,match='No source chord'):
        arpeggiate_midi(s,ArpeggioOptions(track=0,channel=0))


def test_drum_channel_is_not_a_pitched_source():
    with pytest.raises(MidiWorkstationError,match='not percussion'):
        ArpeggioOptions(track=1,channel=9)


def test_output_channel_cannot_hijack_source_channel():
    s=chords()
    with pytest.raises(MidiWorkstationError,match='used by original'):
        arpeggiate_midi(s,opts(output_channel=0))


def test_explicit_free_channel_is_honored():
    s=chords()
    out=arpeggiate_midi(s,opts(output_channel=4))
    assert out.receipt.output_channel==4
    assert all(e.channel_number==4 for e in out.midi.tracks[-1].events if e.is_channel)


def test_reject_format0_without_optin():
    s=chords(fmt=0)
    with pytest.raises(MidiWorkstationError,match='explicit'):
        arpeggiate_midi(s,ArpeggioOptions(track=0,channel=0))
    out=arpeggiate_midi(s,ArpeggioOptions(track=0,channel=0,promote_format0=True))
    assert out.midi.format==1
    assert out.midi.tracks[0]==s.midi.tracks[0]


def test_format2_global_transport_not_supported():
    s=chords();source=MidiFile(2,s.midi.division,s.midi.tracks)
    v=parse_smf(encode_smf(source))
    with pytest.raises(MidiWorkstationError,match='format-2'):
        arpeggiate_midi(v,opts())


def test_gate_is_limited_by_step_clock():
    s=chords()
    out=arpeggiate_midi(s,opts(gate_ticks=900,step_ticks=120))
    ons=[e.tick for e in out.midi.tracks[-1].events if e.is_note_on]
    offs=[e.tick for e in out.midi.tracks[-1].events if e.is_note_off]
    assert ons==[100,220,340,460,580]
    assert offs==[220,340,460,580,700]


def test_gate_is_limited_by_original_chord_release():
    s=chords(stop=635)
    out=arpeggiate_midi(s,opts(gate_ticks=120,step_ticks=120))
    assert out.midi.tracks[-1].events[-2].tick==635


def test_output_note_budget_rejected():
    with pytest.raises(MidiLimitError,match='requested'):
        arpeggiate_midi(chords(),opts(maximum_output_notes=2))


def test_small_input_chords_skip_and_then_fail_no_eligible():
    s=chords(notes=(60,))
    with pytest.raises(MidiWorkstationError,match='No source chord'):
        arpeggiate_midi(s,opts())


def test_onset_window_explicitly_clusters_skewed_chords():
    events=(e(100,0x9,0,60,100),e(103,0x9,0,64,100),
            e(600,0x8,0,60,0),e(600,0x8,0,64,0))
    s=chords(notes=(),extra=events)
    with pytest.raises(MidiWorkstationError,match='No source chord'):
        arpeggiate_midi(s,opts())
    out=arpeggiate_midi(s,opts(onset_window_ticks=3))
    assert note_ons(out)[0].tick==103


def test_unrepresentable_no_available_channel_rejected():
    original=chords();base=original.midi.tracks
    extended=[]
    for c in range(1,16):
        if c==9:continue
        extended.append(MidiTrack.from_events((e(0,0xc,c,0),),end=960))
    m=MidiFile(1,original.midi.division,base+tuple(extended))
    with pytest.raises(MidiLimitError,match='No free'):
        arpeggiate_midi(parse_smf(encode_smf(m)),opts())


@pytest.mark.parametrize('bad',[-1,0,8193,True])
def test_invalid_note_limit(bad):
    with pytest.raises(MidiWorkstationError):opts(maximum_output_notes=bad)


@pytest.mark.parametrize('bad',[-1,9,16,True])
def test_invalid_pitch_channel(bad):
    with pytest.raises(MidiWorkstationError):opts(output_channel=bad)


def test_randomized_source_chords_stay_at_original_pitches():
    rng=random.Random(1729)
    for i in range(75):
        values=tuple(sorted(rng.sample(range(48,85),4)))
        s=chords(notes=values,stop=940)
        out=arpeggiate_midi(s,opts())
        assert set(e.data[0] for e in note_ons(out))==set(values)
        assert out.midi.tracks[:-1]==s.midi.tracks
        assert out.receipt.output_sha256==hashlib.sha256(out.encoded).hexdigest()


def test_source_channel_is_valid_but_cannot_be_selected_for_output():
    s=chords()
    with pytest.raises(MidiWorkstationError,match="used by original"):
        arpeggiate_midi(s,opts(output_channel=0))
