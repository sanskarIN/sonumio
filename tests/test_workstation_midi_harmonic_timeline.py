"""Test duration-weighted, tempo-independent chord evidence on raw MIDI."""
from hashlib import sha256
import random
import pytest
from sonumio.midi_workstation.midi_harmonic_timeline import (
 HarmonicTimelineOptions,analyze_harmonic_timeline,
)
from sonumio.midi_workstation.model import MidiEvent,MidiFile,MidiTrack,TimeDivision
from sonumio.midi_workstation.smf import encode_smf,parse_smf
from sonumio.midi_workstation.contracts import MidiLimitError,MidiWorkstationError


def e(t,k,c,*values):return MidiEvent.channel(t,k,c,*values)


def chords(*,notes=(60,64,67),stop=1920,rate=480,fmt=1,
            events=(),drums=(),second=()):
    mus=[]
    mus.extend(e(0,0x9,0,p,100) for p in notes)
    mus.extend(e(stop,0x8,0,p,0) for p in notes)
    mus.extend(events)
    if fmt==0:
        tracks=(MidiTrack.from_events(tuple(mus+list(drums)),end=3840),)
    else:
        tracks=(MidiTrack.from_events((MidiEvent.meta(0,0x58,bytes((4,2,24,8))),),end=3840),
                MidiTrack.from_events(tuple(mus),end=3840))
        if drums:tracks+=(MidiTrack.from_events(tuple(drums),end=3840),)
        if second:tracks+=(MidiTrack.from_events(tuple(second),end=3840),)
    return parse_smf(encode_smf(MidiFile(fmt,TimeDivision(rate),tracks)))


def result(source,**settings):
    return analyze_harmonic_timeline(source,HarmonicTimelineOptions(**settings))


def test_c_major_triad_detected_in_first_measure():
    source=chords()
    report=result(source)
    first=report.analyzed_bars[0]
    assert first.number==1
    assert first.represented_pitch_classes==3
    assert first.input_notes==3
    assert first.hypotheses[0]['symbol']=='C'
    assert first.hypotheses[0]['root']==0
    assert 0<first.hypotheses[0]['score']<=1


def test_minor_triad_detected_as_hypothesis_not_fact():
    source=chords(notes=(60,63,67))
    report=result(source)
    assert report.analyzed_bars[0].hypotheses[0]['symbol']=='Cm'
    assert report.as_dict()['chord_labels_are_hypotheses'] is True


def test_second_bar_has_no_fake_harmony_when_notes_stop_at_boundary():
    report=result(chords())
    assert len(report.analyzed_bars)==2
    assert report.analyzed_bars[1].input_notes==0
    assert report.analyzed_bars[1].hypotheses==()


def test_crossbar_notes_contribute_to_each_intersected_bar():
    source=chords(stop=2600)
    report=result(source)
    assert report.analyzed_bars[0].represented_pitch_classes==3
    assert report.analyzed_bars[1].represented_pitch_classes==3
    assert report.analyzed_bars[0].total_weight>report.analyzed_bars[1].total_weight


def test_only_one_pitch_does_not_make_three_voice_chord_claim():
    report=result(chords(notes=(60,)))
    assert report.analyzed_bars[0].input_notes==1
    assert not report.analyzed_bars[0].hypotheses


def test_percussion_notes_are_excluded_from_harmony():
    drums=(e(0,0x9,9,36,127),e(200,0x8,9,36,0))
    source=chords(drums=drums)
    report=result(source)
    assert report.analyzed_bars[0].input_notes==3
    assert report.analyzed_bars[0].hypotheses[0]['symbol']=='C'


def test_source_track_filter_excludes_other_pitched_tracks():
    other=(e(0,0x9,2,62,100),e(120,0x8,2,62,0))
    source=chords(second=other)
    a=result(source,track=1)
    b=result(source,track=2)
    assert a.analyzed_bars[0].represented_pitch_classes==3
    assert b.analyzed_bars[0].represented_pitch_classes==1


def test_source_channel_filter_is_exact():
    source=chords()
    assert result(source,channel=0).analyzed_bars[0].input_notes==3
    assert result(source,channel=1).analyzed_bars[0].input_notes==0


def test_meter_clock_no_audio_rendered():
    report=result(chords())
    assert report.ppqn==480
    assert report.as_dict()['trained_model_inference'] is False
    assert report.as_dict()['original_source_modified'] is False


def test_sparse_first_bar_page_can_start_at_second_bar():
    report=result(chords(),first_bar=2,maximum_bars=1)
    assert len(report.analyzed_bars)==1
    assert report.analyzed_bars[0].number==2


def test_duration_weight_responds_to_note_release():
    a=result(chords(stop=1920))
    b=result(chords(stop=600))
    assert a.analyzed_bars[0].total_weight>b.analyzed_bars[0].total_weight


def test_velocity_weight_affects_total_evidence():
    source=chords()
    report=result(source)
    assert report.analyzed_bars[0].total_weight==pytest.approx(3*100/127,rel=1e-10)


def test_midi_source_bytes_are_unchanged():
    source=chords();before=encode_smf(source.midi)
    result(source)
    assert encode_smf(source.midi)==before


def test_format2_rejected_for_independent_timeline():
    source=chords()
    other=parse_smf(encode_smf(MidiFile(2,source.midi.division,source.midi.tracks)))
    with pytest.raises(MidiWorkstationError,match='type-2'):
        result(other)


def test_smpte_clock_rejected():
    source=chords()
    other=parse_smf(encode_smf(MidiFile(1,TimeDivision(None,-25,40),source.midi.tracks)))
    with pytest.raises(MidiWorkstationError,match='PPQN'):
        result(other)


@pytest.mark.parametrize('bad',[-1,0,1026,True])
def test_invalid_bar_or_channel_selection(bad):
    with pytest.raises(MidiWorkstationError):HarmonicTimelineOptions(first_bar=bad)


def test_requested_channel_cannot_be_bool():
    with pytest.raises(MidiWorkstationError):HarmonicTimelineOptions(channel=True)


def test_invalid_qualitative_chord_set_rejected():
    with pytest.raises(MidiWorkstationError):HarmonicTimelineOptions(qualities=('original-image',))


def test_no_neural_claim_in_result():
    obj=result(chords()).as_dict()
    assert obj['root_note_detection_guaranteed'] is False
    assert obj['perceptual_quality_established'] is False


def test_repeated_analysis_is_stable_for_random_notes():
    rng=random.Random(242)
    for i in range(100):
        pitches=tuple(sorted(rng.sample(range(45,90),3)))
        source=chords(notes=pitches)
        first=result(source).as_dict()
        second=result(source).as_dict()
        assert first==second
        assert first['source_sha256']==source.sha256
