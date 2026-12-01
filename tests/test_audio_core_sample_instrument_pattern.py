"""Pattern expansion, deterministic identities, ownership and playback."""
from dataclasses import replace
import json
import numpy as np
import pytest

from sonumio.audio_core.errors import AudioLimitError
from sonumio.audio_core.sample_instrument_model import InstrumentNote, InstrumentPart, PerformanceLane, PerformancePoint
from sonumio.audio_core.sample_instrument_pattern import (InstrumentPattern, InstrumentPatternPlacement, InstrumentPatternPlan,
    PatternControl, PatternNote, compile_instrument_patterns)
from sonumio.audio_core.sample_instrument_pattern_io import parse_instrument_patterns, encode_instrument_patterns
from sonumio.audio_core.sample_instrument_render import PreparedInstrument
from sonumio.audio_core.sample_sequence import SequenceError, TempoMap, TempoPoint
from sonumio.audio_core.sample_sequence_project import _json
from test_audio_core_sample_instrument import fixture


def arrangement(**kwargs):
    p=InstrumentPattern('motif',8,(PatternNote('low',0,2,60,80),PatternNote('high',3,8,64,100)))
    args=dict(tempo=TempoMap(4000,(TempoPoint(0,120000),)),length_ticks=48,
              parts=(InstrumentPart('main','patch'),),patterns=(p,),
              placements=(InstrumentPatternPlacement('a','motif','main',4,repeats=3),))
    args.update(kwargs)
    return InstrumentPatternPlan(**args)


def test_repeat_geometry_and_transforms():
    plan=arrangement(); plan=replace(plan,placements=(replace(plan.placements[0],transpose=2,velocity_percent=150,gain=.5,pan=.2),))
    compiled=compile_instrument_patterns(plan)
    assert [o.start for o in compiled.occurrences]==[4,12,20]
    assert [(n.start_tick,n.stop_tick,n.key,n.velocity) for n in compiled.score.notes]==[
        (4,6,62,120),(7,12,66,127),(12,14,62,120),(15,20,66,127),(20,22,62,120),(23,28,66,127)]
    assert all(n.gain==.5 and n.pan==.2 for n in compiled.score.notes)
    assert len({n.name for n in compiled.score.notes})==6
    assert len(compiled.summary(include_origins=True)['note_origins'])==6


def test_notes_and_identity_stable_when_patterns_or_placements_reordered():
    p=arrangement();p=replace(p,placements=(p.placements[0],InstrumentPatternPlacement('z','motif','main',30)))
    a=compile_instrument_patterns(p)
    b=compile_instrument_patterns(replace(p,placements=p.placements[::-1],patterns=(replace(p.patterns[0],notes=p.patterns[0].notes[::-1]),)))
    assert a==b


def test_probability_identity_stable_when_placement_moves():
    p=arrangement();a=compile_instrument_patterns(p)
    b=compile_instrument_patterns(replace(p,placements=(replace(p.placements[0],tick=6),)))
    assert a.note_origins==b.note_origins
    assert [n.start_tick+2 for n in a.score.notes]==[n.start_tick for n in b.score.notes]


def test_pattern_overlapping_note_placements_allowed():
    p=arrangement();p=replace(p,placements=(replace(p.placements[0],stride_ticks=3),))
    result=compile_instrument_patterns(p)
    assert [r.start for r in result.occurrences]==[4,7,10]
    assert len(result.score.notes)==6


def test_muted_placement_does_not_emit_notes_or_controls():
    p=arrangement();p=replace(p,placements=(replace(p.placements[0],muted=True),))
    result=compile_instrument_patterns(p)
    assert result.muted_placements==('a',)
    assert result.score.notes==()


def control_pattern():
    p=arrangement()
    return replace(p,patterns=(replace(p.patterns[0],controls=(PatternControl('expression',
        (PerformancePoint(1,.5),PerformancePoint(4,.25))),)),))


def test_controller_resets_at_each_occurrence_and_final_stop():
    p=control_pattern();r=compile_instrument_patterns(p)
    lane=r.score.controls[0]
    assert [(x.tick,x.value) for x in lane.points]==[(5,.5),(8,.25),(12,1),(13,.5),(16,.25),(20,1),(21,.5),(24,.25),(28,1)]


def test_adjacent_pattern_controller_start_wins_over_reset():
    p=control_pattern();p=replace(p,patterns=(replace(p.patterns[0],controls=(PatternControl('expression',(PerformancePoint(0,.5),)),)),))
    lane=compile_instrument_patterns(p).score.controls[0]
    assert [(x.tick,x.value) for x in lane.points]==[(4,.5),(28,1.)]


def test_nonadjacent_pattern_controller_resets_in_gap():
    p=control_pattern();p=replace(p,placements=(replace(p.placements[0],stride_ticks=10),))
    lane=compile_instrument_patterns(p).score.controls[0]
    assert [(x.tick,x.value) for x in lane.points][:4]==[(5,.5),(8,.25),(12,1),(15,.5)]


def test_controller_overlap_rejected_but_different_part_allowed():
    p=control_pattern()
    with pytest.raises(SequenceError,match='overlapping'):
        compile_instrument_patterns(replace(p,placements=(replace(p.placements[0],stride_ticks=4),)))
    p=replace(p,parts=(*p.parts,InstrumentPart('other','patch')),placements=(*p.placements,InstrumentPatternPlacement('b','motif','other',4)))
    assert len(compile_instrument_patterns(p).score.controls)==2


def test_base_lane_ownership_conflict_and_unrelated_lane():
    p=control_pattern();base=PerformanceLane('main','expression',(PerformancePoint(0,.2),))
    with pytest.raises(SequenceError,match='base lane'):
        compile_instrument_patterns(replace(p,base_controls=(base,)))
    result=compile_instrument_patterns(replace(p,base_controls=(replace(base,control='pan'),)))
    assert [lane.control for lane in result.score.controls]==['expression','pan']


def test_pattern_notes_match_manually_authored_render():
    p=arrangement();compiled=compile_instrument_patterns(p)
    bank,_,sources,options=fixture()
    expected=tuple(InstrumentNote(str(i),'main',start,stop,key,vel) for i,(start,stop,key,vel) in enumerate([
        (4,6,60,80),(7,12,64,100),(12,14,60,80),(15,20,64,100),(20,22,60,80),(23,28,64,100)]))
    actual=PreparedInstrument(bank,compiled.score,sources,options).render(block_frames=3).audio.samples
    manual=PreparedInstrument(bank,replace(compiled.score,notes=expected),sources,options).render(block_frames=7).audio.samples
    np.testing.assert_array_equal(actual,manual)


def test_strict_json_round_trip():
    p=control_pattern();assert parse_instrument_patterns(encode_instrument_patterns(p))==p
    obj=json.loads(encode_instrument_patterns(p));obj['patterns'][0]['notes'][0]['part']='illegal'
    with pytest.raises(SequenceError): parse_instrument_patterns(_json(obj))


@pytest.mark.parametrize('kwargs',[{'velocity':True},{'key':128},{'start_tick':True},{'gain':float('nan')},{'stop_tick':0}])
def test_local_note_strict_validation(kwargs):
    raw=dict(name='n',start_tick=0,stop_tick=2,key=60);raw.update(kwargs)
    with pytest.raises(SequenceError): PatternNote(**raw)


def test_placement_out_of_bounds_and_expanded_budget():
    p=arrangement()
    with pytest.raises(SequenceError): replace(p,placements=(replace(p.placements[0],tick=47),))
    pattern=InstrumentPattern('motif',8,tuple(PatternNote(str(i),0,1,60) for i in range(40)))
    with pytest.raises(AudioLimitError):
        replace(p,length_ticks=2000,patterns=(pattern,),placements=(replace(p.placements[0],repeats=128),))


def test_transposed_key_and_gain_are_not_silently_clamped():
    p=arrangement();p=replace(p,patterns=(InstrumentPattern('motif',8,(PatternNote('n',0,8,120),)),),
        placements=(replace(p.placements[0],transpose=12),))
    with pytest.raises(SequenceError): compile_instrument_patterns(p)
    p=arrangement();p=replace(p,patterns=(InstrumentPattern('motif',8,(PatternNote('n',0,8,60,gain=2),)),),
        placements=(replace(p.placements[0],gain=2),))
    with pytest.raises(SequenceError): compile_instrument_patterns(p)
