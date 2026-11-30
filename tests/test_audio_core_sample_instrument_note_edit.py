from dataclasses import replace
from fractions import Fraction

import pytest

from sonumio.audio_core.sample_instrument_model import InstrumentNote, InstrumentPart
from sonumio.audio_core.sample_instrument_note_edit import (
    HumanizeNotes, QuantizeNotes, ScaleNoteTiming, arpeggiate_chord, duplicate_notes, humanize_notes,
    legato_notes, quantize_notes, scale_note_timing, scale_note_velocity, shift_notes, transpose_notes,
)
from sonumio.audio_core.sample_sequence import SequenceError
from test_audio_core_sample_instrument import fixture


def score_fixture():
    notes=(InstrumentNote("a","main",3,7,60,80),InstrumentNote("b","main",9,14,64,90),
           InstrumentNote("c","main",9,12,67,100),InstrumentNote("d","main",22,24,72,110),
           InstrumentNote("x","aux",1,4,65,70))
    return fixture(notes=notes,parts=(InstrumentPart("main","patch"),InstrumentPart("aux","patch",transpose=12)),length=32)[1]


def by_name(s): return {n.name:n for n in s.notes}


@pytest.mark.parametrize("mode,expected",[("move",(4,8)),("endpoints",(4,8)),("end",(3,8))])
def test_quantize_modes(mode,expected):
    original=score_fixture();out=quantize_notes(original,("a",),QuantizeNotes(4,mode=mode))
    n=by_name(out)["a"]
    assert (n.start_tick,n.stop_tick)==expected
    assert original.notes[0].start_tick==3
    assert out.notes[1:]==original.notes[1:]


def test_quantize_strength_and_ties():
    s=score_fixture();n=by_name(quantize_notes(s,("b",),QuantizeNotes(8,strength_per_mille=500)))["b"]
    assert (n.start_tick,n.stop_tick)==(9,14)  # -0.5 rounds toward future
    n=by_name(quantize_notes(s,("b",),QuantizeNotes(8,strength_per_mille=1000)))["b"]
    assert (n.start_tick,n.stop_tick)==(8,13)
    n=by_name(quantize_notes(s,("d",),QuantizeNotes(8)))["d"]
    assert (n.start_tick,n.stop_tick)==(24,26)


def test_quantize_collapse_and_boundary_policies():
    s=score_fixture()
    with pytest.raises(SequenceError): quantize_notes(s,("d",),QuantizeNotes(8,mode="endpoints"))
    n=by_name(quantize_notes(s,("d",),QuantizeNotes(8,mode="endpoints",boundary="clamp")))["d"]
    assert (n.start_tick,n.stop_tick)==(24,25)
    with pytest.raises(SequenceError): shift_notes(s,("a",),-20)
    n=by_name(shift_notes(s,("a",),-20,boundary="clamp"))["a"]
    assert (n.start_tick,n.stop_tick)==(0,4)
    n=by_name(shift_notes(s,("a",),40,boundary="clamp"))["a"]
    assert (n.start_tick,n.stop_tick)==(28,32)


def test_transposition_respects_part_shift():
    s=score_fixture()
    with pytest.raises(SequenceError): transpose_notes(s,("x",),70)
    n=by_name(transpose_notes(s,("x",),70,boundary="clamp"))["x"]
    assert n.key==115 and n.key+12==127
    assert by_name(transpose_notes(s,("a",),-12))["a"].key==48


@pytest.mark.parametrize("mode,expected",[("endpoints",(6,14)),("duration",(3,11)),("move",(6,10))])
def test_scale_timing_exact(mode,expected):
    n=by_name(scale_note_timing(score_fixture(),("a",),ScaleNoteTiming(2,1,mode=mode)))["a"]
    assert (n.start_tick,n.stop_tick)==expected


def test_scale_timing_origin_and_fractional_rounding():
    n=by_name(scale_note_timing(score_fixture(),("a",),ScaleNoteTiming(1,2,origin_tick=9)))["a"]
    assert (n.start_tick,n.stop_tick)==(6,8)
    n=by_name(scale_note_timing(score_fixture(),("a",),ScaleNoteTiming(1,3,mode="duration")))["a"]
    assert (n.start_tick,n.stop_tick)==(3,4)


def test_velocity_scale_rounds_and_rejects_or_clamps():
    s=score_fixture();n=by_name(scale_note_velocity(s,("a",),numerator=1,denominator=3,offset=2))["a"]
    assert n.velocity==29
    with pytest.raises(SequenceError): scale_note_velocity(s,("a",),numerator=0)
    assert by_name(scale_note_velocity(s,("a",),numerator=0,boundary="clamp"))["a"].velocity==1
    assert by_name(scale_note_velocity(s,("a",),numerator=2,boundary="clamp"))["a"].velocity==127


def test_humanize_is_selection_and_order_independent():
    s=score_fixture();cfg=HumanizeNotes(123,2,2,8,"clamp")
    a=humanize_notes(s,("a","b","c"),cfg)
    b=humanize_notes(replace(s,notes=s.notes[::-1]),("c","a"),cfg)
    assert by_name(a)["a"]==by_name(b)["a"] and by_name(a)["c"]==by_name(b)["c"]
    for n in a.notes:
        old=by_name(s)[n.name]
        assert abs(n.start_tick-old.start_tick)<=2
        assert abs((n.stop_tick-n.start_tick)-(old.stop_tick-old.start_tick))<=2
        assert abs(n.velocity-old.velocity)<=8
    assert humanize_notes(s,("a",),HumanizeNotes(1))==s


def test_duplicate_repeats_new_ids_and_part_remapping():
    s=score_fixture();out=duplicate_notes(s,("a","b"),"copy",7,part="aux",repeats=2)
    assert len(out.notes)==len(s.notes)+4
    assert out.notes[:len(s.notes)]==s.notes
    n=by_name(out)["copy-2-b"]
    assert (n.start_tick,n.stop_tick,n.part)==(23,28,"aux")
    with pytest.raises(SequenceError): duplicate_notes(out,("a",),"copy",7)
    with pytest.raises(SequenceError): duplicate_notes(s,("d",),"copy",20)


def test_legato_groups_chord_onsets_and_leaves_last_note_unchanged():
    s=score_fixture();out=legato_notes(s,("a","b","c","d"),gap_ticks=1)
    n=by_name(out)
    assert n["a"].stop_tick==8 and n["b"].stop_tick==21 and n["c"].stop_tick==21
    assert n["d"]==by_name(s)["d"]
    assert n["x"]==by_name(s)["x"]
    assert by_name(legato_notes(s,("a","d"),include_unselected_boundaries=False))["a"].stop_tick==22
    with pytest.raises(SequenceError): legato_notes(s,("a",),gap_ticks=10)


@pytest.mark.parametrize("direction,first",[("up","b"),("down","c"),("selection","c")])
def test_arpeggiate_chord_direction(direction,first):
    s=score_fixture();out=arpeggiate_chord(s,("c","b"),step_ticks=3,gate_ticks=2,direction=direction)
    n=by_name(out);second="b" if first=="c" else "c"
    assert (n[first].start_tick,n[first].stop_tick)==(9,11)
    assert (n[second].start_tick,n[second].stop_tick)==(12,14)
    with pytest.raises(SequenceError): arpeggiate_chord(s,("a","c"),step_ticks=1,gate_ticks=1)


@pytest.mark.parametrize("names",[(),("missing",),("a","a"),["a"]])
def test_invalid_selections(names):
    with pytest.raises(SequenceError): shift_notes(score_fixture(),names,0)
