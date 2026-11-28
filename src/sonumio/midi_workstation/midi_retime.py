"""Exact-rational MIDI timebase retiming with explicit musical-time semantics.

Two intentionally distinct conversions:
- ``beats`` rescales PPQN without changing the quarter-note musical position.
  Original tempo metadata is retained, so real-time performance should remain
  stable except for declared tick quantization.
- ``seconds`` maps every absolute performance time onto a chosen constant
  target tempo, replacing source tempo map with one explicit new conductor
  event. Its real-time interpretation is preserved approximately, while
  musical beat positions intentionally change.

Both modes prohibit ambiguous format-2 sequences, event reordering, zero-gate
notes, extra data writes or silent drop of note/controller/SysEx messages.
Absolute SMPTE offset annotations are rejected because changing the timebase
without rewriting their frames would misrepresent clock origin.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import asdict,dataclass
from fractions import Fraction
from hashlib import sha256 as _sha256

from .contracts import (
    MAX_TICK,MidiFormatError,MidiIntegrityError,MidiLimitError,
    MidiWorkstationError,assert_keys,canonical_json,integer,
    parse_json,sha256,
)
from .model import (
    META_TEMPO,MidiEvent,MidiFile,MidiSnapshot,MidiTrack,TimeDivision,
)
from .performance import reconstruct_performance,PerformanceSettings
from .smf import encode_smf,parse_smf
from .tempo import TempoMap,DEFAULT_TEMPO

PROTOCOL='sonumio-music-timebase-retime-v1'
MAX_RETIME_PLAN_BYTES=8192
MAX_RETIME_EVENTS=60000
MAX_RETIME_TEMPO_POINTS=1024
ROUNDING=('floor','nearest','ceil','exact')


def round_exact(value:Fraction,mode:str)->int:
    if type(value) is not Fraction or value<0:
        raise MidiWorkstationError('Retimed clock must be nonnegative rational')
    if mode=='floor':return value.numerator//value.denominator
    if mode=='ceil':return -(-value.numerator//value.denominator)
    if mode=='nearest':return (2*value.numerator+value.denominator)//(2*value.denominator)
    if mode=='exact':
        if value.denominator!=1:
            raise MidiIntegrityError('Target timebase cannot represent an exact MIDI tick')
        return value.numerator
    raise MidiWorkstationError('Unknown timebase quantization policy')


@dataclass(frozen=True,slots=True)
class RetimePlan:
    source_sha256:str
    destination_ppqn:int
    time_mode:str='beats'
    rounding:str='nearest'
    constant_tempo_microseconds:int=DEFAULT_TEMPO
    reject_timing_collapse:bool=True
    maximum_tick_error:Fraction=Fraction(1,2)
    expected_output_sha256:str|None=None

    def __post_init__(self):
        sha256(self.source_sha256,'retime source digest')
        integer(self.destination_ppqn,'destination PPQN',1,32767)
        if self.time_mode not in ('beats','seconds'):
            raise MidiWorkstationError('Retime mode must be beats or seconds')
        if self.rounding not in ROUNDING:
            raise MidiWorkstationError('Unknown retime rounding policy')
        integer(self.constant_tempo_microseconds,'new constant tempo',1,0xFFFFFF)
        if type(self.reject_timing_collapse) is not bool:
            raise MidiWorkstationError('Retime collision policy must be explicit bool')
        if (type(self.maximum_tick_error) is not Fraction or
                not 0<=self.maximum_tick_error<=Fraction(1000)):
            raise MidiWorkstationError('Invalid rational error budget')
        if self.expected_output_sha256 is not None:
            sha256(self.expected_output_sha256,'retime output digest')

    def as_dict(self):
        return {'protocol':PROTOCOL,'source_sha256':self.source_sha256,
            'destination_ppqn':self.destination_ppqn,
            'time_mode':self.time_mode,'rounding':self.rounding,
            'constant_tempo_microseconds':self.constant_tempo_microseconds,
            'reject_timing_collapse':self.reject_timing_collapse,
            'maximum_tick_error':{
                'numerator':self.maximum_tick_error.numerator,
                'denominator':self.maximum_tick_error.denominator},
            'expected_output_sha256':self.expected_output_sha256}

    @property
    def sha256(self):return _sha256(encode_retime_plan(self)).hexdigest()


def encode_retime_plan(plan:RetimePlan)->bytes:
    if not isinstance(plan,RetimePlan):
        raise MidiWorkstationError('Expected typed retime plan')
    return canonical_json(plan.as_dict(),limit=MAX_RETIME_PLAN_BYTES)


def decode_retime_plan(raw:bytes)->RetimePlan:
    row=parse_json(raw,limit=MAX_RETIME_PLAN_BYTES)
    fields=assert_keys(row,{'protocol','source_sha256','destination_ppqn',
        'time_mode','rounding','constant_tempo_microseconds',
        'reject_timing_collapse','maximum_tick_error','expected_output_sha256'},
        context='retime plan')
    if fields['protocol']!=PROTOCOL:raise MidiFormatError('Unknown timebase retime schema')
    e=assert_keys(fields['maximum_tick_error'],{'numerator','denominator'},context='tick error fraction')
    if type(e['numerator']) is not int or type(e['denominator']) is not int:
        raise MidiFormatError('Retime error must use exact rational integers')
    try:error=Fraction(e['numerator'],e['denominator'])
    except ZeroDivisionError as exc:raise MidiFormatError('Invalid zero retime rational denominator') from exc
    result=RetimePlan(fields['source_sha256'],fields['destination_ppqn'],
                      fields['time_mode'],fields['rounding'],
                      fields['constant_tempo_microseconds'],
                      fields['reject_timing_collapse'],error,
                      fields['expected_output_sha256'])
    if encode_retime_plan(result)!=raw:
        raise MidiFormatError('Retime plan must use canonical JSON encoding')
    return result


@dataclass(frozen=True,slots=True)
class RetimeReport:
    source_sha256:str
    plan_sha256:str
    output_sha256:str
    output_bytes:int
    source_ppqn:int|None
    target_ppqn:int
    source_smpte:bool
    time_mode:str
    events_retimed:int
    tempo_points_removed:int
    tempo_points_inserted:int
    original_end_tick:int
    resulting_end_tick:int
    rounded_event_ticks:int
    maximum_rounding_error_numerator:int
    maximum_rounding_error_denominator:int
    source_note_count:int
    output_note_count:int
    preserved_midi_events:bool
    protocol:str='sonumio-retimed-midi-clock-receipt-v1'

    def as_dict(self):
        return {**asdict(self), 'source_modified':False,
                'note_pitches_preserved':True,
                'tempo_metadata_preserved':self.time_mode=='beats',
                'absolute_real_time_preserved_exactly':False,
                'external_hardware_used':False,
                'model_inference':False}


@dataclass(frozen=True,slots=True)
class RetimeResult:
    midi:MidiFile
    encoded:bytes
    receipt:RetimeReport

    def __post_init__(self):
        if not isinstance(self.midi,MidiFile) or type(self.encoded) is not bytes:
            raise MidiWorkstationError('Expected retimed typed MIDI and bytes')
        if _sha256(self.encoded).hexdigest()!=self.receipt.output_sha256:
            raise MidiIntegrityError('Retime output has incorrect final digest')


class _Mapper:
    def __init__(self,source:MidiFile,plan:RetimePlan):
        self.source=source
        self.plan=plan
        if source.format==2:
            raise MidiWorkstationError('Format-2 retime requires separate sequence workflow')
        if plan.time_mode=='beats' and source.division.smpte:
            raise MidiWorkstationError('Cannot preserve PPQN beats from SMPTE MIDI')
        for event in source.events:
            if event.status==0xff and event.meta_type==0x54:
                raise MidiWorkstationError('SMPTE offset metadata cannot be transparently retimed')
        self.tempo=TempoMap.from_midi(source)
        if len(self.tempo.points)>MAX_RETIME_TEMPO_POINTS:
            raise MidiLimitError('Too many tempo changes for bounded retime')
        self.segments=self.tempo.segments
        self.starts=tuple(x.start_tick for x in self.segments)
        self.cache={}
        self.maximum_error=Fraction(0)
        self.rounded=0

    def exact_tick(self,tick:int)->Fraction:
        integer(tick,'retime source tick',0,MAX_TICK)
        if self.plan.time_mode=='beats':
            return Fraction(tick*self.plan.destination_ppqn,self.source.division.ppqn)
        if self.source.division.smpte:
            elapsed=Fraction(tick*1000000,1)/self.source.division.ticks_per_second
        else:
            i=bisect_right(self.starts,tick)-1
            segment=self.segments[i]
            elapsed=(segment.start_microseconds+
                     Fraction((tick-segment.start_tick)*segment.microseconds_per_quarter,
                              self.source.division.ppqn))
        return elapsed*self.plan.destination_ppqn/self.plan.constant_tempo_microseconds

    def tick(self,tick:int)->int:
        if tick in self.cache:return self.cache[tick]
        exact=self.exact_tick(tick)
        mapped=round_exact(exact,self.plan.rounding)
        integer(mapped,'retimed MIDI tick',0,MAX_TICK)
        error=abs(exact-mapped)
        if error>self.plan.maximum_tick_error:
            raise MidiIntegrityError('Retimed event exceeds declared tick rounding error')
        self.maximum_error=max(self.maximum_error,error)
        self.rounded+=int(bool(error))
        self.cache[tick]=mapped
        return mapped


def retime_midi(source:MidiSnapshot,plan:RetimePlan)->RetimeResult:
    if not isinstance(source,MidiSnapshot) or not isinstance(plan,RetimePlan):
        raise MidiWorkstationError('Expected verified MIDI and retime plan')
    if source.sha256!=plan.source_sha256:
        raise MidiIntegrityError('Retime plan source checksum is stale')
    if sum(len(t.events) for t in source.midi.tracks)>MAX_RETIME_EVENTS:
        raise MidiLimitError('MIDI retime event budget exceeded')
    mapper=_Mapper(source.midi,plan)
    before=reconstruct_performance(source.midi,PerformanceSettings(
        dangling_note_on='reject',unmatched_note_off='reject',
        count_zero_duration=True))
    tracks=[]
    removed=0
    for track in source.midi.tracks:
        events=[]
        for original in track.events:
            if (plan.time_mode=='seconds' and original.is_tempo):
                removed+=1
                continue
            event=original.with_tick(mapper.tick(original.tick))
            events.append(event)
        if not events or not events[-1].is_eot:
            raise MidiIntegrityError('Retime unexpectedly removed source end-of-track')
        tracks.append(MidiTrack(tuple(events)))
    if plan.time_mode=='seconds':
        conductor=MidiEvent.meta(0,META_TEMPO,
                            plan.constant_tempo_microseconds.to_bytes(3,'big'))
        first=tracks[0]
        tracks[0]=MidiTrack((conductor,)+first.events)
    target=MidiFile(source.midi.format,TimeDivision(plan.destination_ppqn),tuple(tracks))
    encoded=encode_smf(target)
    parsed=parse_smf(encoded)
    if parsed.midi!=target:
        raise MidiIntegrityError('Retime binary serialization modified event order')
    after=reconstruct_performance(target,PerformanceSettings(
        dangling_note_on='reject',unmatched_note_off='reject',
        count_zero_duration=True))
    if len(before.notes)!=len(after.notes):
        raise MidiIntegrityError('Retime changed the number of paired note events')
    def fingerprint(performance):
        return [(n.track,n.channel,n.pitch,n.velocity,n.release_velocity)
                for n in performance.notes]
    if fingerprint(before)!=fingerprint(after):
        raise MidiIntegrityError('Retime changed note identity, velocity or routing')
    for a,b in zip(before.notes,after.notes):
        if plan.reject_timing_collapse and a.key_release>a.start and b.key_release<=b.start:
            raise MidiIntegrityError('Retime collapsed a positive-duration MIDI note')
        if a.sound_stop>a.start and b.sound_stop<=b.start:
            raise MidiIntegrityError('Retime collapsed a previously audible note')
    if plan.expected_output_sha256 is not None and _sha256(encoded).hexdigest()!=plan.expected_output_sha256:
        raise MidiIntegrityError('Retime output differs from expected bytes SHA-256')
    maximum=mapper.maximum_error
    return RetimeResult(target,encoded,RetimeReport(
         source.sha256,plan.sha256,_sha256(encoded).hexdigest(),len(encoded),
         source.midi.division.ppqn,plan.destination_ppqn,source.midi.division.smpte,
         plan.time_mode,sum(len(t.events) for t in source.midi.tracks),
         removed,int(plan.time_mode=='seconds'),source.midi.end,target.end,
         mapper.rounded,maximum.numerator,maximum.denominator,
         len(before.notes),len(after.notes),True))
