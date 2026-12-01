"""Compile an offline timestamped performance capture into a portable score.

This is an input interchange for a future editor or keyboard controller,
not a hardware listener. The explicit output sample clock is inverted with
exact rational tempo arithmetic. Physical key duration, note identity and
per-note expression are independent of pedal-held audio duration.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

from .errors import AudioIntegrityError, AudioLimitError
from .sample_instrument_bundle import VerifiedInstrumentBundle, publish_instrument_bundle
from .sample_instrument_expression import NoteCurve, NoteCurvePoint, NOTE_CURVE_RANGES, MAX_NOTE_CURVE_POINTS
from .sample_instrument_io import InstrumentProject, parse_part
from .sample_instrument_model import (CONTROL_DEFAULTS, CONTROL_RANGES, InstrumentNote, InstrumentPart, InstrumentScore,
    PerformanceLane, PerformancePoint, MAX_INSTRUMENTS, MAX_INSTRUMENT_NOTES, MAX_CONTROL_POINTS)
from .sample_sequence import MAX_FRAMES, MAX_TICKS, SequenceError, TempoMap, _integer, _label, _number, _round_frame, _tuple
from .sample_sequence_io import _array, _object, _parse_tempo
from .sample_sequence_project import _decode, _json, _sha

FORMAT='sonumio-instrument-recording-v1'
MAX_EVENTS=24576
MAX_RECORDING_BYTES=4*1024*1024


@dataclass(frozen=True,slots=True)
class KeyOn:
    frame: int
    part: str
    note: str
    key: int
    velocity: int

    def __post_init__(self):
        _integer(self.frame,'capture frame',0,MAX_FRAMES)
        InstrumentNote(self.note,self.part,0,1,self.key,self.velocity)


@dataclass(frozen=True,slots=True)
class KeyOff:
    frame: int
    part: str
    note: str

    def __post_init__(self):
        _integer(self.frame,'capture frame',0,MAX_FRAMES);_label(self.part,'capture part');_label(self.note,'capture note')


@dataclass(frozen=True,slots=True)
class PartControlEvent:
    frame: int
    part: str
    control: str
    value: float

    def __post_init__(self):
        _integer(self.frame,'capture frame',0,MAX_FRAMES)
        PerformanceLane(self.part,self.control,(PerformancePoint(0,self.value),))


@dataclass(frozen=True,slots=True)
class NoteControlEvent:
    frame: int
    part: str
    note: str
    control: str
    value: float

    def __post_init__(self):
        _integer(self.frame,'capture frame',0,MAX_FRAMES);_label(self.part,'capture part');_label(self.note,'capture note')
        NoteCurve(self.control,(NoteCurvePoint(0,self.value),),'step')


EVENT_TYPES={'key-on':KeyOn,'key-off':KeyOff,'part-control':PartControlEvent,'note-control':NoteControlEvent}
TYPE_NAMES={cls:name for name,cls in EVENT_TYPES.items()}
CaptureEvent=KeyOn|KeyOff|PartControlEvent|NoteControlEvent


@dataclass(frozen=True,slots=True)
class RecordingPlan:
    bank_sha256: str
    tempo: TempoMap
    length_ticks: int
    sample_rate: int
    parts: tuple[InstrumentPart,...]
    events: tuple[CaptureEvent,...]
    maximum_frame_error: int=0
    close_open_notes: bool=False
    note_curve_mode: str='step'
    tail_frames: int=0
    seed: int=0

    def __post_init__(self):
        _sha(self.bank_sha256)
        InstrumentScore(self.tempo,self.length_ticks,self.parts,(),tail_frames=self.tail_frames,seed=self.seed)
        clock=self.tempo.clock(self.sample_rate);body=clock.frame(self.length_ticks)
        _integer(body,'recording body frames',1,MAX_FRAMES)
        _integer(self.maximum_frame_error,'maximum recording timing error',0,self.sample_rate)
        if type(self.close_open_notes) is not bool or self.note_curve_mode not in ('step','linear'):
            raise SequenceError('invalid recording event policy')
        if type(self.events) is not tuple or len(self.events)>MAX_EVENTS or any(type(e) not in TYPE_NAMES for e in self.events):
            raise SequenceError('expected bounded recording event tuple')
        if any(a.frame>b.frame for a,b in zip(self.events,self.events[1:])):
            raise SequenceError('recording frames must be nondecreasing; same-frame order is authored order')
        parts={p.name for p in self.parts}
        if any(e.frame>body or e.part not in parts for e in self.events):
            raise SequenceError('recording event outside body or unknown part')
        if sum(type(e) is KeyOn for e in self.events)>MAX_INSTRUMENT_NOTES:
            raise AudioLimitError('recording note count exceeds budget')
        if sum(type(e) is PartControlEvent for e in self.events)>MAX_CONTROL_POINTS:
            raise AudioLimitError('recording controller count exceeds budget')

    def encode(self)->bytes:
        obj=asdict(self);obj['format']=FORMAT
        obj['events']=[{'kind':TYPE_NAMES[type(e)],**asdict(e)} for e in self.events]
        raw=_json(obj)
        if len(raw)>MAX_RECORDING_BYTES: raise AudioLimitError('recording JSON exceeds budget')
        return raw

    @property
    def digest(self): return sha256(self.encode()).hexdigest()


def parse_recording(data: bytes)->RecordingPlan:
    if type(data) is not bytes or not 1<=len(data)<=MAX_RECORDING_BYTES:
        raise AudioLimitError('invalid bounded recording JSON')
    obj=_object(_decode(data),{'format','bank_sha256','tempo','length_ticks','sample_rate','parts','events'},
        {'maximum_frame_error','close_open_notes','note_curve_mode','tail_frames','seed'},'recording plan')
    if obj['format']!=FORMAT: raise SequenceError('unsupported recording format')
    events=[]
    for row in _array(obj['events'],MAX_EVENTS,'capture events'):
        if type(row) is not dict or type(row.get('kind')) is not str or row['kind'] not in EVENT_TYPES:
            raise SequenceError('unknown recording event kind')
        cls=EVENT_TYPES[row['kind']];fields=set(cls.__dataclass_fields__)
        row=_object(row,{'kind',*fields},set(),'recording event')
        events.append(cls(**{key:row[key] for key in fields}))
    kwargs={key:value for key,value in obj.items() if key not in ('format','tempo','parts','events')}
    return RecordingPlan(**kwargs,tempo=_parse_tempo(obj['tempo']),parts=tuple(parse_part(p) for p in _array(obj['parts'],MAX_INSTRUMENTS,'recording parts')),events=tuple(events))


class _InverseClock:
    def __init__(self, plan: RecordingPlan):
        self.clock=plan.tempo.clock(plan.sample_rate);self.length=plan.length_ticks
        self.limit=plan.maximum_frame_error;self.maximum=0;self.cache={}

    def tick(self, frame: int)->int:
        if frame in self.cache: return self.cache[frame]
        # Find first integer tick at or beyond requested frame using the
        # exact clock, then choose nearest rounded output frame. The last
        # endpoint must remain the exact score endpoint, not a plateau tick.
        if frame==self.clock.frame(self.length): tick=self.length
        else:
            upper=self.clock.first_tick_at_or_after(frame,self.length)
            candidates=(max(0,upper-1),upper)
            tick=min(candidates,key=lambda t:(abs(self.clock.frame(t)-frame),abs(self.clock.exact_frame(t)-frame),-t))
        error=abs(self.clock.frame(tick)-frame)
        if error>self.limit: raise SequenceError('recording timing error exceeds explicit tolerance')
        self.maximum=max(self.maximum,error);self.cache[frame]=tick
        return tick


@dataclass(frozen=True,slots=True)
class RecordingNoteReport:
    note: str
    source_start: int
    source_stop: int
    target_start_tick: int
    target_stop_tick: int
    maximum_curve_position_error_frames: float
    closed_at_end: bool


@dataclass(frozen=True,slots=True)
class RecordingResult:
    score: InstrumentScore
    plan_sha256: str
    maximum_frame_error: int
    note_reports: tuple[RecordingNoteReport,...]
    part_control_collisions: int
    note_control_collisions: int

    def summary(self)->dict:
        return {'protocol':'sonumio-instrument-recording-result-v1','plan_sha256':self.plan_sha256,
            'notes':len(self.score.notes),'control_lanes':len(self.score.controls),'maximum_frame_error':self.maximum_frame_error,
            'part_control_collisions':self.part_control_collisions,'note_control_collisions':self.note_control_collisions,
            'note_reports':[asdict(r) for r in self.note_reports],'hardware_capture':False,'model_inference':False}


def compile_recording(plan: RecordingPlan)->RecordingResult:
    if type(plan) is not RecordingPlan: raise SequenceError('expected recording plan')
    clock=_InverseClock(plan);body=clock.clock.frame(plan.length_ticks)
    active:dict[str,KeyOn]={};seen=set();notes=[];reports=[];part_values={};note_values={}
    part_collisions=note_collisions=0
    def close(event: KeyOn, stop: int, forced: bool):
        nonlocal note_collisions
        if stop<=event.frame: raise SequenceError('physical recording note duration must be positive')
        start_tick,stop_tick=clock.tick(event.frame),clock.tick(stop)
        if start_tick>=stop_tick or clock.clock.frame(start_tick)>=clock.clock.frame(stop_tick):
            raise SequenceError('recorded note collapses after tick conversion')
        curves=[];maximum_error=0.
        for kind,values in sorted(note_values.pop(event.note,{}).items()):
            points={}
            for frame,value in values:
                # Normalize against actual source key duration, then measure
                # error against the converted output clock as well.
                position=_round_frame(Fraction((frame-event.frame)*1000,stop-event.frame))
                mapped=clock.clock.frame(start_tick)+_round_frame(Fraction((clock.clock.frame(stop_tick)-clock.clock.frame(start_tick))*position,1000))
                maximum_error=max(maximum_error,abs(mapped-frame))
                if position in points: note_collisions+=1
                points[position]=value
            if maximum_error>plan.maximum_frame_error:
                raise SequenceError('note expression timing exceeds explicit recording tolerance')
            curves.append(NoteCurve(kind,tuple(NoteCurvePoint(p,v) for p,v in sorted(points.items())),plan.note_curve_mode))
        notes.append(InstrumentNote(event.note,event.part,start_tick,stop_tick,event.key,event.velocity,curves=tuple(curves)))
        reports.append(RecordingNoteReport(event.note,event.frame,stop,start_tick,stop_tick,maximum_error,forced))
    for e in plan.events:
        if type(e) is KeyOn:
            if e.note in seen or e.frame>=body: raise SequenceError('reused note identity or key-on at recording end')
            seen.add(e.note);active[e.note]=e
        elif type(e) is KeyOff:
            if e.note not in active or active[e.note].part!=e.part: raise SequenceError('unmatched recording key-off')
            close(active.pop(e.note),e.frame,False)
        elif type(e) is PartControlEvent:
            tick=clock.tick(e.frame);values=part_values.setdefault((e.part,e.control),{})
            if tick in values: part_collisions+=1
            values[tick]=e.value
        else:
            if e.note not in active or active[e.note].part!=e.part: raise SequenceError('note control outside active physical note')
            values=note_values.setdefault(e.note,{}).setdefault(e.control,[])
            if len(values)>=MAX_NOTE_CURVE_POINTS*4: raise AudioLimitError('recorded note expression exceeds event budget')
            values.append((e.frame,e.value))
    if active and not plan.close_open_notes: raise SequenceError('recording has unclosed keys')
    for e in active.values(): close(e,body,True)
    controls=[]
    for (part,kind),values in sorted(part_values.items()):
        points=[];previous=CONTROL_DEFAULTS[kind]
        for tick,value in sorted(values.items()):
            if value!=previous: points.append(PerformancePoint(tick,value));previous=value
        if points: controls.append(PerformanceLane(part,kind,tuple(points)))
    score=InstrumentScore(plan.tempo,plan.length_ticks,plan.parts,tuple(sorted(notes,key=lambda n:(n.start_tick,n.name))),tuple(controls),plan.tail_frames,plan.seed)
    return RecordingResult(score,plan.digest,clock.maximum,tuple(sorted(reports,key=lambda r:(r.source_start,r.note))),part_collisions,note_collisions)


def publish_recording(path: str|Path,bundle: VerifiedInstrumentBundle,plan: RecordingPlan,*,
                      expected_sha256: str|None=None,overwrite:bool=False):
    if type(bundle) is not VerifiedInstrumentBundle or type(plan) is not RecordingPlan:
        raise SequenceError('expected verified bank and recording plan')
    if bundle.project.bank_sha256!=plan.bank_sha256:
        raise AudioIntegrityError('recording source bank digest mismatch')
    if bundle.project.options.sample_rate!=plan.sample_rate:
        raise SequenceError('recording and project sample clocks differ')
    result=compile_recording(plan)
    project=InstrumentProject(bundle.project.bank,result.score,bundle.project.options)
    verified=publish_instrument_bundle(path,project,bundle.sources,expected_sha256=expected_sha256,overwrite=overwrite)
    return result,verified
