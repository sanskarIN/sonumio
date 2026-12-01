from dataclasses import replace
from fractions import Fraction

import pytest

from sonumio.audio_core.sample_instrument_model import InstrumentNote, PerformanceLane, PerformancePoint
from sonumio.audio_core.sample_instrument_timeline import (convert_instrument_ppq, delete_score_ticks,
    extract_score_ticks, insert_score_ticks)
from sonumio.audio_core.sample_sequence import SequenceError, TempoMap, TempoPoint
from test_audio_core_sample_instrument import fixture


def score_fixture():
    notes=(InstrumentNote("a","main",0,4,60),InstrumentNote("b","main",4,8,62),
           InstrumentNote("c","main",6,12,64),InstrumentNote("d","main",10,16,65),
           InstrumentNote("e","main",16,20,67),InstrumentNote("f","main",20,24,69))
    tempo=TempoMap(4000,(TempoPoint(0,120000),TempoPoint(8,60000),TempoPoint(16,240000)))
    controls=(PerformanceLane("main","expression",(PerformancePoint(0,.5),PerformancePoint(6,.8),PerformancePoint(12,.6),PerformancePoint(16,.4))),
              PerformanceLane("main","sustain",(PerformancePoint(4,1),PerformancePoint(20,0))))
    return fixture(notes=notes,tempo=tempo,controls=controls,length=24)[1]


def times(s): return {n.name:(n.start_tick,n.stop_tick) for n in s.notes}


def controls(s,kind): return [(p.tick,p.value) for lane in s.controls if lane.control==kind for p in lane.points]


def tempos(s): return [(p.tick,p.milli_bpm) for p in s.tempo.points]


def test_insert_crossing_requires_explicit_hold():
    s=score_fixture()
    with pytest.raises(SequenceError): insert_score_ticks(s,8,5)
    result=insert_score_ticks(s,8,5,crossing="hold");out=result.score
    assert out.length_ticks==29 and times(out)=={"a":(0,4),"b":(4,8),"c":(6,17),"d":(15,21),"e":(21,25),"f":(25,29)}
    assert tempos(out)==[(0,120000),(13,60000),(21,240000)]
    assert controls(out,"expression")==[(0,.5),(6,.8),(17,.6),(21,.4)]
    assert controls(out,"sustain")==[(4,1),(25,0)]
    assert result.clipped_notes==("c",) and result.moved_notes==("d","e","f")


def test_insert_at_zero_holds_initial_tempo_but_not_initial_control():
    s=score_fixture();out=insert_score_ticks(s,0,3).score
    assert times(out)["a"]==(3,7)
    assert tempos(out)==[(0,120000),(11,60000),(19,240000)]
    assert controls(out,"expression")[0]==(3,.5)


def test_insert_at_end_does_not_shift_finished_notes():
    s=score_fixture();out=insert_score_ticks(s,s.length_ticks,2).score
    assert out.notes==s.notes and out.length_ticks==26
    assert out.tempo==s.tempo


def test_delete_crossing_and_resume_tempo_controls_at_splice():
    s=score_fixture()
    with pytest.raises(SequenceError): delete_score_ticks(s,5,13)
    result=delete_score_ticks(s,5,13,crossing="clip");out=result.score
    assert out.length_ticks==16
    assert times(out)=={"a":(0,4),"b":(4,5),"d":(5,8),"e":(8,12),"f":(12,16)}
    assert result.removed_notes==("c",) and result.clipped_notes==("b","d")
    assert tempos(out)==[(0,120000),(5,60000),(8,240000)]
    assert controls(out,"expression")==[(0,.5),(5,.6),(8,.4)]
    assert controls(out,"sustain")==[(4,1),(12,0)]


def test_delete_initial_interval_rebases_clock_and_controls():
    s=score_fixture();out=delete_score_ticks(s,0,8,crossing="clip").score
    assert times(out)["c"]==(0,4)
    assert tempos(out)==[(0,60000),(8,240000)]
    assert controls(out,"expression")==[(0,.8),(4,.6),(8,.4)]
    assert controls(out,"sustain")==[(0,1),(12,0)]


def test_delete_final_interval_keeps_end_control_state_without_end_tempo():
    s=score_fixture();out=delete_score_ticks(s,16,24).score
    assert out.length_ticks==16 and tempos(out)==[(0,120000),(8,60000)]
    assert controls(out,"sustain")[-1]==(16,0)


def test_delete_spanning_note_preserves_one_contiguous_note():
    s=score_fixture();s=replace(s,notes=(InstrumentNote("long","main",0,24,60),))
    result=delete_score_ticks(s,5,15,crossing="clip")
    assert times(result.score)=={"long":(0,14)} and result.clipped_notes==("long",)


def test_extract_range_rebases_tempo_and_controls_with_explicit_clipping():
    s=score_fixture()
    with pytest.raises(SequenceError): extract_score_ticks(s,5,18)
    result=extract_score_ticks(s,5,18,crossing="clip",tail_frames=10);out=result.score
    assert times(out)=={"b":(0,3),"c":(1,7),"d":(5,11),"e":(11,13)}
    assert out.tail_frames==10
    assert tempos(out)==[(0,120000),(3,60000),(11,240000)]
    assert controls(out,"expression")==[(0,.5),(1,.8),(7,.6),(11,.4)]
    assert controls(out,"sustain")==[(0,1)]
    assert result.clipped_notes==("b","e")
    dropped=extract_score_ticks(s,5,18,crossing="drop").score
    assert times(dropped)=={"c":(1,7),"d":(5,11)}


def test_timeline_exact_clock_duration_after_splice():
    s=score_fixture();old=s.tempo.clock(8000)
    out=delete_score_ticks(s,5,13,crossing="clip").score
    new=out.tempo.clock(8000)
    for tick in range(0,6): assert new.exact_frame(tick)==old.exact_frame(tick)
    removed=old.exact_frame(13)-old.exact_frame(5)
    for tick in range(5,out.length_ticks+1): assert new.exact_frame(tick)==old.exact_frame(tick+8)-removed


def test_ppq_conversion_exact_round_trip_and_frame_geometry():
    s=score_fixture();result=convert_instrument_ppq(s,8000)
    assert result.maximum_error==0 and result.rounded_positions==0
    assert result.score.length_ticks==s.length_ticks*2
    assert convert_instrument_ppq(result.score,4000).score==s
    old=s.tempo.clock(8000);new=result.score.tempo.clock(8000)
    for tick in range(s.length_ticks+1): assert old.exact_frame(tick)==new.exact_frame(2*tick)


def test_ppq_requires_rounding_opt_in_and_reports_error():
    s=score_fixture()
    with pytest.raises(SequenceError,match="not exactly"): convert_instrument_ppq(s,3000)
    r=convert_instrument_ppq(s,3000,allow_rounding=True)
    assert r.maximum_error==Fraction(1,2) and r.rounded_positions>0
    assert r.score.length_ticks==18


def test_ppq_rejects_conflicting_control_collisions_even_with_rounding():
    s=score_fixture();s=replace(s,controls=(PerformanceLane("main","expression",(PerformancePoint(0,.1),PerformancePoint(1,.2))),))
    with pytest.raises(SequenceError,match="different control"): convert_instrument_ppq(s,1000,allow_rounding=True)


def test_no_empty_score_and_no_invalid_interval():
    s=score_fixture()
    for args in ((0,24),(-1,4),(4,4),(24,25)):
        with pytest.raises(SequenceError): delete_score_ticks(s,*args)
    with pytest.raises(SequenceError): insert_score_ticks(s,0,0)
