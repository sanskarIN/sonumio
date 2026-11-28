"""Exact meter clocks, partial measures, snapping and source-bound pagination."""
from dataclasses import replace
from fractions import Fraction
import random
import pytest

from sonumio.midi_workstation.model import (
    MidiEvent,MidiFile,MidiTrack,TimeDivision,
)
from sonumio.midi_workstation.smf import encode_smf,parse_smf
from sonumio.midi_workstation.contracts import (
    MidiFormatError,MidiIntegrityError,MidiLimitError,MidiWorkstationError,
)
from sonumio.midi_workstation.midi_meter_grid import (
    build_musical_grid,MusicalGrid,compare_grid_positions,
)


def source(*,meters=(),ppqn=480,end=3840,fmt=0,smpte=False):
    events=[MidiEvent.meta(t,0x58,bytes((n,d.bit_length()-1,24,8)))
            for t,n,d in meters]
    if fmt==2:
        tr=(MidiTrack.from_events(tuple(events),end=end),
            MidiTrack.from_events((),end=end))
    elif fmt==1:
        tr=(MidiTrack.from_events(tuple(events),end=end),
            MidiTrack.from_events((),end=end))
    else:
        tr=(MidiTrack.from_events(tuple(events),end=end),)
    division=TimeDivision(None,-25,80) if smpte else TimeDivision(ppqn)
    return parse_smf(encode_smf(MidiFile(fmt,division,tr)))


def test_default_four_four_bars_are_integer_exact():
    grid=build_musical_grid(source())
    assert grid.total_bars==2
    assert grid.bar(1).start==0 and grid.bar(1).stop==1920
    assert grid.bar(2).start==1920 and grid.bar(2).stop==3840
    assert grid.tick_at(2,Fraction(2))==2880
    loc=grid.at_tick(2880)
    assert (loc.bar,loc.beat)==(2,Fraction(2))
    assert not grid.bar(2).truncated_by_end


def test_three_four_meter():
    grid=build_musical_grid(source(meters=((0,3,4),),end=2880))
    assert grid.total_bars==2
    assert grid.bar(1).stop==1440
    assert grid.at_tick(1440).bar==2
    assert grid.at_tick(1440).beat==0
    assert grid.tick_at(2,Fraction(1))==1920


def test_six_eight_meter_has_six_eighth_beats():
    grid=build_musical_grid(source(meters=((0,6,8),),end=2880))
    assert grid.total_bars==2
    assert grid.bar(1).stop==1440
    assert grid.at_tick(720).beat==3
    assert grid.tick_at(1,Fraction(5))==1200
    assert grid.at_tick(1439).beat==Fraction(1439,240)


def test_midbar_meter_change_creates_new_bar_and_marks_partial():
    grid=build_musical_grid(source(meters=((0,4,4),(1000,3,4)),end=3880))
    assert grid.total_bars==3
    assert grid.bar(1).stop==1000
    assert grid.bar(1).truncated_by_meter
    assert grid.bar(2).start==1000 and grid.bar(2).stop==2440
    assert grid.bar(3).start==2440 and grid.bar(3).stop==3880
    assert grid.at_tick(1000).bar==2
    assert grid.statistics()['partial_meter_change_bars']==1


def test_short_final_bar_is_declared_in_metadata():
    grid=build_musical_grid(source(end=2000))
    assert grid.total_bars==2
    assert grid.bar(2).start==1920 and grid.bar(2).stop==2000
    assert grid.bar(2).truncated_by_end
    assert not grid.bar(1).truncated_by_end
    with pytest.raises(MidiWorkstationError,match='clipped'):
        grid.tick_at(2,Fraction(1))


def test_fractional_bar_boundaries_are_represented_without_drift():
    grid=build_musical_grid(source(ppqn=481,meters=((0,5,128),),end=480))
    assert grid.bar(1).stop==Fraction(481*20,128)
    assert grid.bar(2).start==grid.bar(1).stop
    assert grid.bar(2).start.denominator>1
    assert grid.tick_at(1,Fraction(0))==0
    with pytest.raises(MidiWorkstationError,match='represented'):
        grid.tick_at(2,Fraction(0))
    assert grid.tick_at(2,Fraction(0),rounding='nearest')==75
    assert grid.at_fraction_tick(grid.bar(2).start).beat==0


def test_at_tick_end_uses_last_bar_for_context():
    grid=build_musical_grid(source(end=2000))
    loc=grid.at_tick(2000)
    assert loc.bar==2
    assert loc.beat==Fraction(80,480)
    assert grid.tick_at(2,Fraction(1,6))==2000


def test_snap_bar_to_nearest_boundary_chooses_earlier_on_ties():
    grid=build_musical_grid(source())
    assert grid.nearest_boundary(960,unit='bar')==0
    assert grid.nearest_boundary(960,unit='bar',rounding='ceil')==1920
    assert grid.nearest_boundary(1900,unit='bar')==1920
    assert grid.nearest_boundary(1800,unit='bar',rounding='floor')==0


def test_snap_beat_nearest_and_floor_and_ceil():
    grid=build_musical_grid(source())
    assert grid.nearest_boundary(200,unit='beat')==0
    assert grid.nearest_boundary(240,unit='beat')==0
    assert grid.nearest_boundary(241,unit='beat')==480
    assert grid.nearest_boundary(500,unit='beat')==480
    assert grid.nearest_boundary(500,unit='beat',rounding='ceil')==960


def test_snap_handles_clipped_final_bar():
    grid=build_musical_grid(source(end=2000))
    assert grid.nearest_boundary(1998,unit='bar')==2000
    assert grid.nearest_boundary(1998,unit='beat',rounding='ceil')==2000


def test_format_two_requires_explicit_meter_track():
    mid=source(fmt=2)
    with pytest.raises(MidiWorkstationError,match='selected track'):
        build_musical_grid(mid)
    grid=build_musical_grid(mid,track=0)
    assert grid.selected_track==0
    assert grid.total_bars==2


def test_smpte_meter_grid_rejected_without_musical_clock():
    with pytest.raises(MidiWorkstationError,match='SMPTE'):
        build_musical_grid(source(smpte=True))


def test_budget_rejects_extremely_short_bars():
    mid=source(ppqn=32767,meters=((0,1,128),),end=100000)
    with pytest.raises(MidiLimitError,match='budget'):
        build_musical_grid(mid,maximum_bars=5)


def test_invalid_negative_maximum_bars_rejected():
    with pytest.raises(MidiWorkstationError):build_musical_grid(source(),maximum_bars=0)


def test_invalid_selected_track_rejected():
    with pytest.raises(MidiWorkstationError):build_musical_grid(source(),track=4)


def test_multiple_conflicting_meter_events_rejected():
    events=(MidiEvent.meta(0,0x58,bytes((4,2,24,8))),
            MidiEvent.meta(0,0x58,bytes((3,2,24,8))))
    mid=MidiFile(0,TimeDivision(480),(MidiTrack.from_events(events,end=1920),))
    with pytest.raises(MidiFormatError,match='Conflicting'):
        build_musical_grid(parse_smf(encode_smf(mid)))


def test_grid_page_is_bounded_and_has_resume_number():
    grid=build_musical_grid(source(end=19200))
    one=grid.list_bars(first=1,limit=3)
    assert [x['number'] for x in one['bars']]==[1,2,3]
    assert one['next_bar']==4
    two=grid.list_bars(first=4,limit=3)
    assert [x['number'] for x in two['bars']]==[4,5,6]
    last=grid.list_bars(first=10,limit=3)
    assert len(last['bars'])==1 and last['next_bar'] is None


def test_grid_page_bounds_rejected():
    grid=build_musical_grid(source())
    with pytest.raises(MidiWorkstationError):grid.list_bars(first=0)
    with pytest.raises(MidiWorkstationError):grid.list_bars(limit=257)


def test_grid_statistics_reveal_signatures_and_partial_bars():
    grid=build_musical_grid(source(meters=((0,4,4),(300,6,8)),end=2000))
    stats=grid.statistics()
    assert stats['partial_meter_change_bars']==1
    assert (6,8) in stats['meter_signatures']
    assert (4,4) in stats['meter_signatures']


def test_comparison_marks_changes_without_mutation():
    a=build_musical_grid(source(end=3840))
    b=build_musical_grid(source(meters=((0,3,4),),end=3840))
    report=compare_grid_positions(a,b,(0,720,1800,2000,3839))
    assert report['changed_positions']>=1
    assert not report['source_files_modified']
    assert report['points'][0]['changed'] is False
    assert report['points'][3]['changed'] is True


def test_comparison_requires_identical_clock_geometry():
    a=build_musical_grid(source())
    b=build_musical_grid(source(end=2000))
    with pytest.raises(MidiWorkstationError):compare_grid_positions(a,b,(0,))


def test_comparison_ticks_canonical_order():
    a=build_musical_grid(source())
    with pytest.raises(MidiFormatError):compare_grid_positions(a,a,(1,0))
    with pytest.raises(MidiFormatError):compare_grid_positions(a,a,(1,1))


def test_comparison_query_budget():
    a=build_musical_grid(source())
    with pytest.raises(MidiLimitError):compare_grid_positions(a,a,tuple(range(5000)))


def test_randomized_roundtrip_fraction_positions():
    rng=random.Random(430)
    grid=build_musical_grid(source(meters=((0,7,16),(4000,5,8)),end=15000))
    for _ in range(500):
        tick=rng.randrange(15001)
        loc=grid.at_tick(tick)
        assert grid.tick_at(loc.bar,loc.beat)==tick
        assert grid.at_fraction_tick(Fraction(tick)).bar==loc.bar


def test_every_bar_is_contiguous_with_total_duration():
    grid=build_musical_grid(source(meters=((0,7,8),(2000,5,16),(9300,3,4)),end=12000))
    assert grid.bars[0].start==0
    assert grid.bars[-1].stop==12000
    assert all(a.stop==b.start for a,b in zip(grid.bars,grid.bars[1:]))
    assert all(bar.start<bar.stop for bar in grid.bars)
