"""Exact authored and compiled occupancy diagnostics for instrument editors.

Authored key-down spans are not equivalent to audible voices: release,
choke, layering, chance, and muting can change the compiled schedule.
The report keeps both clocks and both populations separate. No FFT, audio
render, key inference or perceptual loudness estimate is implied.
"""
from __future__ import annotations
from bisect import bisect_right
from collections import defaultdict
from dataclasses import asdict, dataclass

from .errors import AudioLimitError
from .sample_instrument_io import InstrumentProject
from .sample_instrument_model import InstrumentNote
from .sample_sequence import SequenceError, MAX_FRAMES, MAX_TICKS, _integer

MAX_BINS = 512
MAX_OCCUPANCY_CELLS = 32768


@dataclass(frozen=True, slots=True)
class Occupancy:
    active_units: int
    summed_units: int
    maximum_concurrency: int
    starts: int
    stops: int


@dataclass(frozen=True, slots=True)
class Span:
    start: int
    stop: int

    def __post_init__(self):
        _integer(self.start, 'occupancy start', 0, MAX_FRAMES)
        _integer(self.stop, 'occupancy stop', self.start + 1, MAX_FRAMES)


class OccupancyIndex:
    """Sweep once; query exact half-open intervals without per-sample arrays."""
    def __init__(self, spans: tuple[Span, ...], length: int):
        _integer(length, 'occupancy length', 1, MAX_FRAMES)
        if type(spans) is not tuple or any(type(s) is not Span or s.stop > length for s in spans):
            raise SequenceError('invalid occupancy span tuple')
        delta = defaultdict(int, {0:0, length:0})
        starts, stops = defaultdict(int), defaultdict(int)
        for s in spans:
            delta[s.start] += 1
            delta[s.stop] -= 1
            starts[s.start] += 1
            stops[s.stop] += 1
        self.length = length
        self.points = tuple(sorted(delta))
        levels, sum_area, active_area = [], [0], [0]
        active = 0
        for a,b in zip(self.points,self.points[1:]):
            active += delta[a]
            levels.append(active)
            sum_area.append(sum_area[-1] + active * (b-a))
            active_area.append(active_area[-1] + (b-a if active else 0))
        self.levels = tuple(levels)
        self.summed = tuple(sum_area)
        self.active = tuple(active_area)
        self.starts = self._prefix(starts)
        self.stops = self._prefix(stops)
        # Sparse max queries using an iterative segment tree.
        size = 1
        while size < len(levels):
            size *= 2
        tree = [0] * (size * 2)
        tree[size:size+len(levels)] = levels
        for i in range(size-1,0,-1):
            tree[i] = max(tree[2*i],tree[2*i+1])
        self._tree, self._size = tuple(tree), size

    def _prefix(self, events):
        values = [0]
        for point in self.points:
            values.append(values[-1]+events.get(point,0))
        return tuple(values)

    def _integral(self, t, prefix, occupied):
        if t == self.length:
            return prefix[-1]
        i = bisect_right(self.points,t)-1
        value = int(self.levels[i]>0) if occupied else self.levels[i]
        return prefix[i] + (t-self.points[i])*value

    def _max(self, start, stop):
        a = bisect_right(self.points,start)-1+self._size
        b = bisect_right(self.points,stop-1)+self._size
        result=0
        while a<b:
            if a&1:
                result=max(result,self._tree[a]);a+=1
            if b&1:
                b-=1;result=max(result,self._tree[b])
            a//=2;b//=2
        return result

    def query(self, start, stop):
        from bisect import bisect_left
        _integer(start,'occupancy query start',0,self.length-1)
        _integer(stop,'occupancy query stop',start+1,self.length)
        # Start events counted [start, stop); end events counted (start, stop].
        a,b=bisect_left(self.points,start),bisect_left(self.points,stop)
        c,d=bisect_right(self.points,start),bisect_right(self.points,stop)
        return Occupancy(self._integral(stop,self.active,True)-self._integral(start,self.active,True),
            self._integral(stop,self.summed,False)-self._integral(start,self.summed,False),
            self._max(start,stop),self.starts[b]-self.starts[a],self.stops[d]-self.stops[c])


def _bounds(length,bins):
    count=min(length,bins)
    return tuple(i*length//count for i in range(count+1))


def _bin_report(index,bounds):
    return [{'start':a,'stop':b,**asdict(index.query(a,b))} for a,b in zip(bounds,bounds[1:])]


def _note_stats(notes, transpose, clock):
    pitch_counts=[0]*12;pitch_ticks=[0]*12;pitch_frames=[0]*12
    for note in notes:
        pitch=(note.key+transpose[note.part])%12
        pitch_counts[pitch]+=1
        pitch_ticks[pitch]+=note.stop_tick-note.start_tick
        pitch_frames[pitch]+=clock.frame(note.stop_tick)-clock.frame(note.start_tick)
    keys=[n.key+transpose[n.part] for n in notes]
    velocities=[n.velocity for n in notes]
    return {'notes':len(notes),'key_min':min(keys,default=None),'key_max':max(keys,default=None),
        'velocity_min':min(velocities,default=None),'velocity_max':max(velocities,default=None),
        'velocity_mean':sum(velocities)/len(notes) if notes else None,
        'pitch_class_note_counts':pitch_counts,'pitch_class_note_ticks':pitch_ticks,
        'pitch_class_keydown_frames':pitch_frames,
        'probabilistic_notes':sum(n.chance_per_mille!=1000 for n in notes),
        'expression_points':sum(len(c.points) for n in notes for c in n.curves)}


def inspect_instrument_score(project: InstrumentProject, *, bins=64):
    if type(project) is not InstrumentProject:
        raise SequenceError('expected InstrumentProject')
    _integer(bins,'score analysis bins',1,MAX_BINS)
    score=project.score
    if (len(score.parts)+1)*bins*2>MAX_OCCUPANCY_CELLS:
        raise AudioLimitError('score analysis cell budget exceeded')
    from .sample_instrument_compile import compile_instrument
    compiled=compile_instrument(project.bank,score,project.options)
    clock=score.tempo.clock(project.options.sample_rate)
    transpose={p.name:p.transpose for p in score.parts}
    notes=defaultdict(list);voices=defaultdict(list);controls=defaultdict(int)
    for n in score.notes: notes[n.part].append(n)
    for v in compiled.voices: voices[v.part].append(v)
    for c in score.controls: controls[c.part]+=len(c.points)
    tick_bounds=_bounds(score.length_ticks,bins)
    frame_bounds=_bounds(compiled.frames,bins)
    def row(part_name, ns, vs):
        keys=OccupancyIndex(tuple(Span(n.start_tick,n.stop_tick) for n in ns),score.length_ticks)
        rendered=OccupancyIndex(tuple(Span(v.start,v.stop) for v in vs),compiled.frames)
        result=_note_stats(ns,transpose,clock)
        result.update({'part':part_name,'voices':len(vs),'attack_voices':sum(v.zone.trigger=='attack' for v in vs),
            'release_voices':sum(v.zone.trigger=='release' for v in vs),
            'choked_voices':sum(v.choke_start is not None for v in vs),
            'realized_note_count':len({v.note for v in vs}),
            'authored_ticks':asdict(keys.query(0,score.length_ticks)),
            'compiled_frames':asdict(rendered.query(0,compiled.frames)),
            'tick_bins':_bin_report(keys,tick_bounds),'frame_bins':_bin_report(rendered,frame_bounds),
            'controller_points':sum(controls.values()) if part_name is None else controls[part_name]})
        return result
    return {'protocol':'sonumio-instrument-score-analysis-v1','project_sha256':project.sha256,
        'ppq':score.tempo.ppq,'length_ticks':score.length_ticks,'sample_rate':compiled.sample_rate,
        'body_frames':compiled.body_frames,'render_frames':compiled.frames,
        'overall':row(None,score.notes,compiled.voices),
        'parts':[row(p.name,notes[p.name],voices[p.name]) for p in score.parts],
        'compiled':compiled.summary(),'audio_rendered':False,'perceptual_analysis':False}
