"""Bounded rational-clock MIDI comparison, deterministic alignment and source safety."""
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
import random

import pytest
from sonumio.midi_workstation.contracts import (
    MidiWorkstationError,MidiLimitError,MidiFormatError,
)
from sonumio.midi_workstation.model import MidiEvent,MidiFile,MidiTrack,TimeDivision
from sonumio.midi_workstation.smf import encode_smf,parse_smf
from sonumio.midi_workstation.midi_compare import (
    MidiCompareOptions, TimedNote, MidiPerformanceComparison,
    compare_midi_performances, _align, _extract,
)


def ev(t,kind,ch,*data):
    return MidiEvent.channel(t,kind,ch,*data)


def snapshot(notes=(),*,ppqn=480,tempo=500000,format=0,other_tracks=()):
    e=[MidiEvent.meta(0,0x51,int(tempo).to_bytes(3,'big'))]
    for start,stop,pitch,vel,ch in notes:
        e.extend((ev(start,0x9,ch,pitch,vel),ev(stop,0x8,ch,pitch,0)))
    tracks=(MidiTrack.from_events(tuple(e),end=max((s for _,s,_,_,_ in notes),default=480)+200),)
    tracks+=tuple(MidiTrack.from_events(tuple(t),end=1000) for t in other_tracks)
    midi=MidiFile(format,TimeDivision(ppqn),tracks)
    return parse_smf(encode_smf(midi))


def notes(*rows):
    return tuple((*row,0) for row in rows)


def compare(a,b,**kw):
    return compare_midi_performances(a,b,MidiCompareOptions(**kw))


def test_identical_performances_zero_error():
    s=snapshot(notes((0,240,60,100),(300,480,64,90)))
    report=compare(s,s)
    assert report.matched_notes==2
    assert report.missing_notes==0 and report.additional_notes==0
    assert report.mean_absolute_onset_error_us==0
    assert report.maximum_absolute_release_error_us==0
    assert report.reported_pairs[0].reference_velocity==100
    assert report.as_dict()['performance_grade_inferred'] is False
    assert report.reference_sha256==s.sha256


def test_rational_tempo_clock_converts_different_ppqn():
    a=snapshot(notes((0,240,60,100)),ppqn=480)
    b=snapshot(notes((0,480,60,100)),ppqn=960)
    report=compare(a,b)
    assert report.matched_notes==1
    assert report.mean_absolute_release_error_us==0
    assert report.reported_pairs[0].recorded_duration_us==Fraction(250000)


def test_changing_tempo_produces_exact_microsecond_difference():
    a=snapshot(notes((240,480,60,100)),tempo=500000)
    b=snapshot(notes((240,480,60,100)),tempo=400000)
    report=compare(a,b,onset_tolerance_us=100000,offset_tolerance_us=100000)
    assert report.matched_notes==1
    match=report.reported_pairs[0]
    assert match.onset_error_us==Fraction(-50000)
    assert match.release_error_us==Fraction(-100000)


def test_missing_and_extra_notes_are_separately_counted():
    a=snapshot(notes((0,120,60,80),(200,300,64,90)))
    b=snapshot(notes((0,120,60,80),(500,600,67,100)))
    report=compare(a,b)
    assert (report.matched_notes,report.missing_notes,report.additional_notes)==(1,1,1)


def test_velocity_error_sign_and_average_are_exact():
    a=snapshot(notes((0,120,60,75),(200,300,64,100)))
    b=snapshot(notes((0,120,60,100),(200,300,64,90)))
    report=compare(a,b)
    assert report.mean_absolute_velocity_error==Fraction(35,2)
    assert [x.velocity_error for x in report.reported_pairs]==[25,-10]


def test_velocity_only_never_blocks_match():
    a=snapshot(notes((0,120,60,1)))
    b=snapshot(notes((0,120,60,127)))
    report=compare(a,b,velocity_weight=1000)
    assert report.matched_notes==1
    assert report.mean_absolute_velocity_error==126


def test_outside_onset_tolerance_is_unmatched():
    a=snapshot(notes((0,120,60,100)))
    b=snapshot(notes((240,360,60,100)))
    assert compare(a,b,onset_tolerance_us=1000).matched_notes==0


def test_release_tolerance_controls_matching():
    a=snapshot(notes((0,120,60,100)))
    b=snapshot(notes((0,400,60,100)))
    assert compare(a,b,offset_tolerance_us=1000).matched_notes==0
    assert compare(a,b,offset_tolerance_us=300000).matched_notes==1


def test_pitch_only_matching_tolerates_route_change():
    a=snapshot(notes((0,100,60,100)))
    b=snapshot(((0,100,60,100,3),))
    assert compare(a,b).matched_notes==0
    assert compare(a,b,match_mode='pitch').matched_notes==1


def test_channel_pitch_mode_ignores_track_placement():
    a=snapshot(notes((0,100,60,100)),format=1)
    b=snapshot((),format=1,other_tracks=((ev(0,0x9,0,60,100),ev(100,0x8,0,60,0)),))
    assert compare(a,b,match_mode='channel_pitch').matched_notes==1
    assert compare(a,b,match_mode='track_channel_pitch').matched_notes==0


def test_reported_pairs_can_be_capped_without_changing_totals():
    a=snapshot(notes((0,100,60,100),(200,300,61,100),(400,500,62,100)))
    report=compare(a,a,max_reported_pairs=1)
    assert report.matched_notes==3
    assert len(report.reported_pairs)==1
    assert report.truncated_pairs==2


def test_track_selection_and_pitch_range_filtering():
    a=snapshot(notes((0,100,60,100),(0,100,80,100)),format=1)
    b=snapshot(notes((0,100,60,100)),format=1)
    report=compare(a,b,minimum_pitch=58,maximum_pitch=64)
    assert report.reference_notes==report.recorded_notes==1
    assert compare(a,b,reference_track=0,recorded_track=0).missing_notes==1


def test_format_two_requires_selected_sequence_track():
    s=snapshot(notes((0,100,60,100)),format=2)
    with pytest.raises(MidiWorkstationError,match='Format-2'):
        compare(s,s)
    assert compare(s,s,reference_track=0,recorded_track=0).matched_notes==1


def test_unterminated_notes_need_explicit_policy():
    midi=MidiFile(0,TimeDivision(480),(
        MidiTrack.from_events((ev(10,0x9,0,60,100),),end=480),))
    s=parse_smf(encode_smf(midi))
    with pytest.raises(MidiFormatError,match='Unterminated'):
        compare(s,s)
    assert compare(s,s,allow_dangling_notes=True).matched_notes==1


def test_unmatched_noteoffs_need_explicit_policy():
    midi=MidiFile(0,TimeDivision(480),(
        MidiTrack.from_events((ev(5,0x8,0,60,0),ev(10,0x9,0,60,100),
                               ev(100,0x8,0,60,0)),end=480),))
    s=parse_smf(encode_smf(midi))
    with pytest.raises(MidiFormatError):
        compare(s,s)
    assert compare(s,s,allow_unmatched_note_offs=True).matched_notes==1


def test_input_binary_stays_unchanged():
    a=snapshot(notes((0,120,60,100)))
    b=snapshot(notes((10,130,60,100)))
    before_a=encode_smf(a.midi)
    before_b=encode_smf(b.midi)
    compare(a,b,onset_tolerance_us=100000)
    assert encode_smf(a.midi)==before_a
    assert encode_smf(b.midi)==before_b


def test_dp_finds_two_pairs_where_greedy_would_one():
    # Reference onset 0 or 40 ms, recorded 30 or 70 ms.
    # A valid matching exists for both under a 35 ms window.
    a=snapshot(notes((0,100,60,99),(38,140,60,99)))
    b=snapshot(notes((28,128,60,99),(66,168,60,99)))
    report=compare(a,b,onset_tolerance_us=35000,offset_tolerance_us=35000)
    assert report.matched_notes==2


@pytest.mark.parametrize('bad',[
    dict(onset_tolerance_us=-1),dict(onset_tolerance_us=10000001),
    dict(offset_tolerance_us=-1),dict(max_states=0),dict(max_states=1000001),
    dict(match_mode='untrusted'),dict(duration_mode='unknown'),
    dict(velocity_weight=1001),dict(minimum_pitch=80,maximum_pitch=20),
    dict(allow_dangling_notes=1),dict(reference_track=64),
])
def test_invalid_comparison_contract_rejected(bad):
    with pytest.raises(MidiWorkstationError):
        MidiCompareOptions(**bad)


def test_work_budget_fails_before_quadratic_matrix_creation():
    s=snapshot(notes(*[(i*12,i*12+5,60,100) for i in range(50)]))
    with pytest.raises(MidiLimitError,match='DP'):
        compare(s,s,max_states=100)


def test_deterministic_alignment_for_ambiguous_equal_notes():
    s=snapshot(notes((0,100,60,80),(120,220,60,80),(240,340,60,80)))
    r1=compare(s,s,onset_tolerance_us=250000,offset_tolerance_us=250000)
    r2=compare(s,s,onset_tolerance_us=250000,offset_tolerance_us=250000)
    assert r1.as_dict()==r2.as_dict()


def test_empty_performance_has_zero_means():
    s=snapshot()
    r=compare(s,s)
    assert r.matched_notes==0
    assert r.mean_absolute_onset_error_us==0
    assert r.maximum_absolute_release_error_us==0


def test_randomized_rational_ppqn_equivalence():
    rng=random.Random(1949)
    for _ in range(60):
        start=rng.randrange(0,200)
        stop=start+rng.randrange(1,100)
        pitch=rng.randrange(24,100)
        a=snapshot(((start,stop,pitch,90,0),),ppqn=480)
        b=snapshot(((start*2,stop*2,pitch,90,0),),ppqn=960)
        report=compare(a,b)
        assert report.matched_notes==1
        assert report.mean_absolute_onset_error_us==0
        assert report.mean_absolute_release_error_us==0
