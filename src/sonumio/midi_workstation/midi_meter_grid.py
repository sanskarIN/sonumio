"""Source-verified measure and beat geometry for PPQN MIDI arrangements.

Time signatures establish new bar boundaries even when a change occurs
mid-bar. Bar and beat positions use exact Fractions throughout; this module
never rounds musical coordinates without an explicit policy. Unlike MIDI
metronome clicks, measure bars are notation concepts and do not generate
hardware transport signals or modify the underlying MIDI document.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import asdict,dataclass
from fractions import Fraction
from hashlib import sha256 as _sha256

from .contracts import (
    MAX_TICK,MidiFormatError,MidiIntegrityError,MidiLimitError,
    MidiWorkstationError,integer,sha256,
)
from .model import MidiFile,MidiSnapshot
from .tempo import MeterMap,TempoMap,MeterPoint

MAX_GRID_BARS=8192
MAX_GRID_BEATS=32768
MAX_GRID_QUERIES=4096
MAX_GRID_INTERVALS=65536


def _round_fraction(value:Fraction,policy:str)->int:
    if type(value) is not Fraction or value<0:
        raise MidiWorkstationError('Expected nonnegative rational musical tick')
    if policy=='floor':return value.numerator//value.denominator
    if policy=='ceil':return -(-value.numerator//value.denominator)
    if policy=='nearest':return (2*value.numerator+value.denominator)//(2*value.denominator)
    if policy=='exact':
        if value.denominator!=1:
            raise MidiWorkstationError('Musical position cannot be represented on MIDI tick grid')
        return value.numerator
    raise MidiWorkstationError('Unknown musical grid rounding policy')


@dataclass(frozen=True,slots=True)
class BarSpan:
    number:int
    start:Fraction
    stop:Fraction
    meter_numerator:int
    meter_denominator:int
    truncated_by_meter:bool
    truncated_by_end:bool

    def __post_init__(self):
        integer(self.number,'bar number',1,MAX_GRID_BARS)
        if (type(self.start) is not Fraction or type(self.stop) is not Fraction
                or not 0<=self.start<self.stop<=MAX_TICK):
            raise MidiWorkstationError('Invalid exact musical bar bounds')
        integer(self.meter_numerator,'bar meter numerator',1,255)
        integer(self.meter_denominator,'bar meter denominator',1,128)
        if (self.meter_denominator&(self.meter_denominator-1)
                or type(self.truncated_by_meter) is not bool
                or type(self.truncated_by_end) is not bool):
            raise MidiWorkstationError('Invalid musical bar meter or clipping flags')

    @property
    def length(self)->Fraction:return self.stop-self.start

    @property
    def beat_span(self)->Fraction:
        raise MidiWorkstationError('Beat span requires original PPQN; use MusicalGrid.beat_ticks')

    def as_dict(self):
        return {'number':self.number,
                'start':{'numerator':self.start.numerator,'denominator':self.start.denominator},
                'stop':{'numerator':self.stop.numerator,'denominator':self.stop.denominator},
                'meter':{'numerator':self.meter_numerator,'denominator':self.meter_denominator},
                'truncated_by_meter':self.truncated_by_meter,
                'truncated_by_end':self.truncated_by_end}


@dataclass(frozen=True,slots=True)
class BeatLocation:
    bar:int
    beat:Fraction
    bar_start:Fraction
    bar_stop:Fraction
    meter_numerator:int
    meter_denominator:int

    def as_dict(self):
        return {'bar':self.bar,'beat_numerator':self.beat.numerator,
                'beat_denominator':self.beat.denominator,
                'bar_start_numerator':self.bar_start.numerator,
                'bar_start_denominator':self.bar_start.denominator,
                'meter_numerator':self.meter_numerator,
                'meter_denominator':self.meter_denominator}


@dataclass(frozen=True,slots=True)
class MusicalGrid:
    source_sha256:str
    ppqn:int
    end_tick:int
    bars:tuple[BarSpan,...]
    selected_track:int|None

    def __post_init__(self):
        sha256(self.source_sha256,'meter grid source digest')
        integer(self.ppqn,'meter grid PPQN',1,32767)
        integer(self.end_tick,'meter grid duration',1,MAX_TICK)
        if (type(self.bars) is not tuple or not self.bars
                or len(self.bars)>MAX_GRID_BARS or
                any(not isinstance(x,BarSpan) for x in self.bars)):
            raise MidiWorkstationError('Musical grid contains invalid bar sequence')
        if self.bars[0].start!=0 or self.bars[-1].stop!=self.end_tick:
            raise MidiFormatError('Musical grid does not cover the complete source')
        for index,bar in enumerate(self.bars):
            if bar.number!=index+1 or index and bar.start!=self.bars[index-1].stop:
                raise MidiFormatError('Musical bars are not contiguous or numbered')

    @property
    def total_bars(self):return len(self.bars)

    @property
    def boundaries(self):return tuple(x.start for x in self.bars)+(self.bars[-1].stop,)

    def bar(self,number:int)->BarSpan:
        integer(number,'requested musical bar',1,len(self.bars))
        return self.bars[number-1]

    def at_tick(self,tick:int)->BeatLocation:
        integer(tick,'musical position tick',0,self.end_tick)
        starts=self.boundaries
        index=min(len(self.bars)-1,bisect_right(starts,Fraction(tick))-1)
        bar=self.bars[index]
        width=Fraction(self.ppqn*4,bar.meter_denominator)
        beat=Fraction(tick,1).__sub__(bar.start)/width
        return BeatLocation(index+1,beat,bar.start,bar.stop,
                            bar.meter_numerator,bar.meter_denominator)

    def at_fraction_tick(self,tick:Fraction)->BeatLocation:
        if type(tick) is not Fraction or not 0<=tick<=self.end_tick:
            raise MidiWorkstationError('Exact bar position requires bounded Fraction')
        index=min(len(self.bars)-1,bisect_right(self.boundaries,tick)-1)
        bar=self.bars[index]
        return BeatLocation(index+1,(tick-bar.start)/Fraction(self.ppqn*4,bar.meter_denominator),
                            bar.start,bar.stop,bar.meter_numerator,bar.meter_denominator)

    def tick_at(self,bar:int,beat:Fraction=Fraction(0),*,rounding='exact')->int:
        selected=self.bar(bar)
        if type(beat) is not Fraction or beat<0:
            raise MidiWorkstationError('Requested beat must be nonnegative Fraction')
        t=selected.start+beat*Fraction(self.ppqn*4,selected.meter_denominator)
        if not selected.start<=t<=selected.stop:
            raise MidiWorkstationError('Requested beat extends beyond clipped bar')
        rounded=_round_fraction(t,rounding)
        if rounded>self.end_tick:
            raise MidiLimitError('Rounded musical tick exceeds file duration')
        return rounded

    def nearest_boundary(self,tick:int,*,unit='beat',rounding='nearest')->int:
        integer(tick,'snapped input tick',0,self.end_tick)
        if unit not in ('beat','bar'):
            raise MidiWorkstationError('Unknown musical snap unit')
        if rounding not in ('floor','nearest','ceil'):
            raise MidiWorkstationError('Unknown musical snap rounding mode')
        choices=set()
        for position in (max(0,self.at_tick(tick).bar-2),self.at_tick(tick).bar-1,
                         min(len(self.bars)-1,self.at_tick(tick).bar)):
            bar=self.bars[position]
            choices.update((bar.start,bar.stop))
            if unit=='beat':
                beat=Fraction(self.ppqn*4,bar.meter_denominator)
                for i in range(bar.meter_numerator+1):
                    value=bar.start+i*beat
                    if value<=bar.stop:choices.add(value)
        candidates=sorted(x for x in choices if x.denominator==1)
        if not candidates:raise MidiWorkstationError('Musical grid has no integer snap points')
        if rounding=='floor':
            possible=[x for x in candidates if x<=tick]
            result=possible[-1] if possible else candidates[0]
        elif rounding=='ceil':
            possible=[x for x in candidates if x>=tick]
            result=possible[0] if possible else candidates[-1]
        else:
            result=min(candidates,key=lambda x:(abs(x-tick),x))
        return int(result)

    def list_bars(self,*,first=1,limit=64):
        integer(first,'first listed bar',1,len(self.bars)+1)
        integer(limit,'musical grid page size',1,256)
        selection=self.bars[first-1:first-1+limit]
        return {'protocol':'sonumio-midi-musical-grid-page-v1',
                'source_sha256':self.source_sha256,
                'ppqn':self.ppqn,'total_bars':len(self.bars),
                'selected_track':self.selected_track,
                'bars':[x.as_dict() for x in selection],
                'next_bar':first+len(selection) if first+len(selection)<=len(self.bars) else None,
                'source_modified':False}

    def statistics(self):
        return {'protocol':'sonumio-midi-musical-grid-stats-v1',
                'source_sha256':self.source_sha256,'total_bars':len(self.bars),
                'partial_meter_change_bars':sum(x.truncated_by_meter for x in self.bars),
                'partial_final_bars':sum(x.truncated_by_end for x in self.bars),
                'meter_signatures':sorted(set((x.meter_numerator,x.meter_denominator)
                                         for x in self.bars)),
                'end_tick':self.end_tick,'selected_track':self.selected_track,
                'real_time_not_derived':True}


def build_musical_grid(source:MidiSnapshot,*,track:int|None=None,
                       maximum_bars=MAX_GRID_BARS)->MusicalGrid:
    if not isinstance(source,MidiSnapshot):
        raise MidiWorkstationError('Expected SHA-verified MidiSnapshot for bar grid')
    integer(maximum_bars,'musical bar budget',1,MAX_GRID_BARS)
    if source.midi.division.smpte:
        raise MidiWorkstationError('SMPTE MIDI cannot infer score bars without PPQN')
    if source.midi.format==2 and track is None:
        raise MidiWorkstationError('Format-2 independent MIDI requires a selected track')
    if track is not None:integer(track,'meter reference track',0,len(source.midi.tracks)-1)
    meter=MeterMap.from_midi(source.midi,track=track)
    end=source.midi.end if track is None else source.midi.tracks[track].end
    if not end:raise MidiWorkstationError('Empty MIDI has no duration for bar grid')
    changes=meter.points
    bars=[]
    for i,p in enumerate(changes):
        if p.tick>=end:break
        next_change=changes[i+1].tick if i+1<len(changes) else end
        limit=Fraction(min(end,next_change))
        if limit<=p.tick:continue
        width=p.measure_ticks(source.midi.division.ppqn)
        cursor=Fraction(p.tick)
        while cursor<limit:
            if len(bars)>=maximum_bars:
                raise MidiLimitError('MIDI musical grid exceeds declared measure budget')
            natural_stop=cursor+width
            actual_stop=min(natural_stop,limit)
            cut_by_change=bool(natural_stop>limit and limit<end)
            cut_by_end=bool(natural_stop>end and limit==end)
            bars.append(BarSpan(len(bars)+1,cursor,actual_stop,p.numerator,
                  p.denominator,cut_by_change,cut_by_end))
            cursor=actual_stop
    return MusicalGrid(source.sha256,source.midi.division.ppqn,end,tuple(bars),track)


def compare_grid_positions(before:MusicalGrid,after:MusicalGrid,ticks:tuple[int,...]):
    if not isinstance(before,MusicalGrid) or not isinstance(after,MusicalGrid):
        raise MidiWorkstationError('Expected two typed musical grids')
    if before.end_tick!=after.end_tick or before.ppqn!=after.ppqn:
        raise MidiWorkstationError('Comparison requires identical tick clocks')
    if type(ticks) is not tuple or len(ticks)>MAX_GRID_QUERIES:
        raise MidiLimitError('Musical grid comparison exceeds query budget')
    if ticks!=tuple(sorted(set(ticks))):
        raise MidiFormatError('Musical grid comparison ticks must be unique sorted')
    result=[]
    for tick in ticks:
        a=before.at_tick(tick);b=after.at_tick(tick)
        result.append({'tick':tick,'before_bar':a.bar,'after_bar':b.bar,
          'before_beat':[a.beat.numerator,a.beat.denominator],
          'after_beat':[b.beat.numerator,b.beat.denominator],
          'changed':a.bar!=b.bar or a.beat!=b.beat})
    return {'protocol':'sonumio-midi-musical-grid-comparison-v1',
            'before_sha256':before.source_sha256,
            'after_sha256':after.source_sha256,
            'points':result,'changed_positions':sum(row['changed'] for row in result),
            'source_files_modified':False}
