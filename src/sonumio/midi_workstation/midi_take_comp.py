"""Explicit, source-pinned offline MIDI comping of alternate recorded takes.

This module makes no subjective 'best-take' selection. The editor must choose
precise half-open tick regions and which SHA-verified take supplies each one.
All takes have the exact same timebase, track geometry and channel-state
(non-note) messages as the target, so note replacements cannot silently
select a different program, bank, sustain, tuning, meter or tempo context.

A note crossing any edited boundary is rejected rather than truncated; no
partial MIDI file is returned or published if a late region fails. The
combined MIDI is re-read and note pairing validated before returning.
"""
from __future__ import annotations

from dataclasses import asdict,dataclass
from hashlib import sha256 as _sha256
import re

from .contracts import (
    MAX_MIDI_BYTES,MAX_TICK,MidiFormatError,MidiIntegrityError,MidiLimitError,
    MidiWorkstationError,assert_keys,canonical_json,integer,parse_json,sha256,
)
from .model import MidiEvent,MidiFile,MidiSnapshot,MidiTrack
from .smf import encode_smf,parse_smf

PROTOCOL='sonumio-source-pinned-midi-take-comp-v1'
MAX_COMP_TAKES=16
MAX_COMP_SECTIONS=64
MAX_COMP_PLAN_BYTES=65536
MAX_COMP_NOTES=30000
MAX_COMP_EVENTS=90000
_ID=re.compile(r'^[a-z][a-z0-9_-]{0,47}$')


@dataclass(frozen=True,slots=True)
class CompTakeRef:
    identifier:str
    sha256:str

    def __post_init__(self):
        if type(self.identifier) is not str or not _ID.fullmatch(self.identifier):
            raise MidiFormatError('Take identifier must use bounded lowercase slug')
        sha256(self.sha256,'comp take source digest')


@dataclass(frozen=True,slots=True)
class CompSection:
    take_id:str
    target_track:int
    channel:int
    start:int
    stop:int

    def __post_init__(self):
        if type(self.take_id) is not str or not _ID.fullmatch(self.take_id):
            raise MidiFormatError('Comp section requires valid take ID')
        integer(self.target_track,'comp destination track',0,63)
        integer(self.channel,'comp MIDI channel',0,15)
        integer(self.start,'comp start tick',0,MAX_TICK)
        integer(self.stop,'comp stop tick',0,MAX_TICK)
        if self.stop<=self.start:
            raise MidiWorkstationError('Comp region must have positive half-open duration')

    @property
    def route(self):return self.target_track,self.channel
    @property
    def key(self):return self.target_track,self.channel,self.start,self.stop,self.take_id


@dataclass(frozen=True,slots=True)
class MidiCompPlan:
    source_sha256:str
    takes:tuple[CompTakeRef,...]
    sections:tuple[CompSection,...]
    expected_output_sha256:str|None=None
    forbid_cross_track_channels:bool=True

    def __post_init__(self):
        sha256(self.source_sha256,'comp target source digest')
        if (type(self.takes) is not tuple or not 1<=len(self.takes)<=MAX_COMP_TAKES
                or any(not isinstance(t,CompTakeRef) for t in self.takes)):
            raise MidiWorkstationError('Comp plan needs 1..16 verified take references')
        names=tuple(t.identifier for t in self.takes)
        if names!=tuple(sorted(set(names))):
            raise MidiFormatError('Comp take IDs must be sorted and distinct')
        if (type(self.sections) is not tuple or not 1<=len(self.sections)<=MAX_COMP_SECTIONS
                or any(not isinstance(s,CompSection) for s in self.sections)):
            raise MidiWorkstationError('Comp plan requires 1..64 exact source regions')
        if any(s.take_id not in names for s in self.sections):
            raise MidiWorkstationError('Comp region references undeclared take')
        keys=tuple(s.key for s in self.sections)
        if keys!=tuple(sorted(set(keys))):
            raise MidiFormatError('Comp regions must be sorted in canonical order')
        prev={}
        for section in self.sections:
            if section.start<prev.get(section.route,0):
                raise MidiWorkstationError('Comp sections on one route must not overlap')
            prev[section.route]=section.stop
        if type(self.forbid_cross_track_channels) is not bool:
            raise MidiWorkstationError('Comp channel isolation flag must be bool')
        if self.expected_output_sha256 is not None:
            sha256(self.expected_output_sha256,'expected comp MIDI digest')

    @property
    def sha256(self):return _sha256(encode_comp_plan(self)).hexdigest()

    def as_dict(self):
        return {'protocol':PROTOCOL,'source_sha256':self.source_sha256,
                'takes':[asdict(t) for t in self.takes],
                'sections':[asdict(s) for s in self.sections],
                'expected_output_sha256':self.expected_output_sha256,
                'forbid_cross_track_channels':self.forbid_cross_track_channels}


def encode_comp_plan(plan:MidiCompPlan)->bytes:
    if not isinstance(plan,MidiCompPlan):
        raise MidiWorkstationError('Expected typed MIDI comp plan')
    return canonical_json(plan.as_dict(),limit=MAX_COMP_PLAN_BYTES)


def decode_comp_plan(raw:bytes)->MidiCompPlan:
    value=parse_json(raw,limit=MAX_COMP_PLAN_BYTES)
    fields=assert_keys(value,{'protocol','source_sha256','takes','sections',
                'expected_output_sha256','forbid_cross_track_channels'},context='MIDI comp plan')
    if fields['protocol']!=PROTOCOL:raise MidiFormatError('Unknown MIDI comp plan format')
    if (type(fields['takes']) is not list or len(fields['takes'])>MAX_COMP_TAKES
            or type(fields['sections']) is not list or len(fields['sections'])>MAX_COMP_SECTIONS):
        raise MidiLimitError('Comp plan contains excessive take or section list')
    takes=tuple(CompTakeRef(**assert_keys(row,{'identifier','sha256'},context='take reference'))
                for row in fields['takes'])
    regions=tuple(CompSection(**assert_keys(row,{'take_id','target_track','channel',
                      'start','stop'},context='comp section')) for row in fields['sections'])
    plan=MidiCompPlan(fields['source_sha256'],takes,regions,
           fields['expected_output_sha256'],fields['forbid_cross_track_channels'])
    if encode_comp_plan(plan)!=raw:
        raise MidiFormatError('MIDI comp plan must use canonical JSON')
    return plan


def _note_spans(track:MidiTrack,channel:int):
    """Index strict, non-overlapping note pairs for one physical MIDI route."""
    open_notes={}
    spans=[]
    for index,event in enumerate(track.events):
        if event.channel_number!=channel or (not event.is_note_on and not event.is_note_off):
            continue
        pitch=event.data[0]
        if event.is_note_on:
            if pitch in open_notes:
                raise MidiWorkstationError('Comp requires unambiguous non-overlapping same-pitch notes')
            open_notes[pitch]=(index,event)
        else:
            if pitch not in open_notes:
                raise MidiWorkstationError('Comp source contains unmatched note-off')
            first,on=open_notes.pop(pitch)
            if event.tick<=on.tick:
                raise MidiWorkstationError('Comp source contains nonpositive note duration')
            spans.append((first,index,on.tick,event.tick,pitch))
    if open_notes:
        raise MidiWorkstationError('Comp source contains dangling note-on events')
    spans.sort(key=lambda x:(x[2],x[4],x[3]))
    return tuple(spans)


def _nonnote_events(track:MidiTrack):
    return tuple(e for e in track.events if not e.is_note_on and not e.is_note_off)


def _validate_context(target:MidiFile,alternative:MidiFile,sections:tuple[CompSection,...]):
    if (target.format!=alternative.format or target.division!=alternative.division
            or len(target.tracks)!=len(alternative.tracks)):
        raise MidiWorkstationError('Comp takes must have identical MIDI format, clock and tracks')
    for i,(original,variant) in enumerate(zip(target.tracks,alternative.tracks)):
        if original.end!=variant.end or _nonnote_events(original)!=_nonnote_events(variant):
            raise MidiWorkstationError('Comp takes differ in non-note controller/conductor state')
    for section in sections:
        if section.target_track>=len(target.tracks):
            raise MidiWorkstationError('Comp region points to missing target track')
        if section.stop>target.tracks[section.target_track].end:
            raise MidiWorkstationError('Comp region exceeds source MIDI track duration')


def _crosses(span,section:CompSection):
    _,_,start,stop,_=span
    return start<section.stop and section.start<stop and (
        start<section.start or stop>section.stop)


def _route_channel_ambiguity(midi:MidiFile,selected_routes:set[tuple[int,int]]):
    if midi.format!=1:return
    for selected_track,channel in selected_routes:
        for index,track in enumerate(midi.tracks):
            if index!=selected_track and any(e.channel_number==channel for e in track.events):
                raise MidiWorkstationError('Comp route shares channel state with another MIDI track')


@dataclass(frozen=True,slots=True)
class CompReceipt:
    source_sha256:str
    plan_sha256:str
    output_sha256:str
    output_bytes:int
    takes:int
    sections:int
    removed_original_notes:int
    inserted_take_notes:int
    unchanged_source_nonnotes:bool
    untouched_midi_tracks:int
    section_reports:tuple[dict,...]
    protocol:str='sonumio-source-pinned-midi-comp-receipt-v1'

    def as_dict(self):
        return {'protocol':self.protocol,'source_sha256':self.source_sha256,
                'plan_sha256':self.plan_sha256,'output_sha256':self.output_sha256,
                'output_bytes':self.output_bytes,'takes':self.takes,
                'sections':self.sections,
                'removed_original_notes':self.removed_original_notes,
                'inserted_take_notes':self.inserted_take_notes,
                'unchanged_source_nonnotes':self.unchanged_source_nonnotes,
                'untouched_midi_tracks':self.untouched_midi_tracks,
                'section_reports':list(self.section_reports),
                'source_files_modified':False,
                'takes_auto_ranked':False,'real_hardware_access':False,
                'trained_model_inference':False}


@dataclass(frozen=True,slots=True)
class CompResult:
    midi:MidiFile
    encoded:bytes
    receipt:CompReceipt

    def __post_init__(self):
        if not isinstance(self.midi,MidiFile) or type(self.encoded) is not bytes:
            raise MidiWorkstationError('Comp result must contain typed MIDI and bytes')
        if _sha256(self.encoded).hexdigest()!=self.receipt.output_sha256:
            raise MidiIntegrityError('Comp result bytes disagree with output SHA256')


def compose_takes(source:MidiSnapshot,takes:dict[str,MidiSnapshot],plan:MidiCompPlan)->CompResult:
    if not isinstance(source,MidiSnapshot) or not isinstance(plan,MidiCompPlan):
        raise MidiWorkstationError('Expected source MIDI and typed comp plan')
    if source.sha256!=plan.source_sha256:
        raise MidiIntegrityError('Comp target MIDI differs from pinned source revision')
    if type(takes) is not dict or set(takes)!={t.identifier for t in plan.takes}:
        raise MidiWorkstationError('Comp take map must cover the declared take IDs exactly')
    if sum(len(track.events) for track in source.midi.tracks)>MAX_COMP_EVENTS:
        raise MidiLimitError('Comp target event budget exceeded')
    for ref in plan.takes:
        variant=takes[ref.identifier]
        if not isinstance(variant,MidiSnapshot) or variant.sha256!=ref.sha256:
            raise MidiIntegrityError('Comp take source SHA256 is missing or mismatched')
        if sum(len(track.events) for track in variant.midi.tracks)>MAX_COMP_EVENTS:
            raise MidiLimitError('Comp alternate source event budget exceeded')
        _validate_context(source.midi,variant.midi,plan.sections)
    selected_routes={section.route for section in plan.sections}
    if plan.forbid_cross_track_channels:
        _route_channel_ambiguity(source.midi,selected_routes)
    for route in selected_routes:
        _note_spans(source.midi.tracks[route[0]],route[1])
        for take in takes.values():
            _note_spans(take.midi.tracks[route[0]],route[1])
    removed_per_track={i:set() for i in range(len(source.midi.tracks))}
    insert_per_track={i:[] for i in range(len(source.midi.tracks))}
    reports=[]
    removed_notes=0
    inserted_notes=0
    for section in plan.sections:
        original=source.midi.tracks[section.target_track]
        variant=takes[section.take_id].midi.tracks[section.target_track]
        base=_note_spans(original,section.channel)
        chosen=_note_spans(variant,section.channel)
        for span in (*base,*chosen):
            if _crosses(span,section):
                raise MidiWorkstationError('Comp take contains a note crossing edited region boundary')
        selected_base=[x for x in base if section.start<=x[2] and x[3]<=section.stop]
        selected_take=[x for x in chosen if section.start<=x[2] and x[3]<=section.stop]
        for on,off,*_ in selected_base:
            removed_per_track[section.target_track].update((on,off))
        for on,off,*_ in selected_take:
            insert_per_track[section.target_track].append(variant.events[on])
            insert_per_track[section.target_track].append(variant.events[off])
        removed_notes+=len(selected_base)
        inserted_notes+=len(selected_take)
        reports.append({'take_id':section.take_id,
              'target_track':section.target_track,'channel':section.channel,
              'start':section.start,'stop':section.stop,
              'removed_notes':len(selected_base),'inserted_notes':len(selected_take),
              'controller_events_preserved':True,
              'source_take_sha256':takes[section.take_id].sha256})
    if inserted_notes>MAX_COMP_NOTES:
        raise MidiLimitError('Compiled take arrangement exceeds note budget')
    tracks=[]
    for track_index,track in enumerate(source.midi.tracks):
        items=[(e.tick,0,n,e) for n,e in enumerate(track.events[:-1])
               if n not in removed_per_track[track_index]]
        for serial,event in enumerate(insert_per_track[track_index]):
            # New note-offs precede existing events, new note-ons follow;
            # original same-time state/metadata ordering is unchanged.
            priority=-1 if event.is_note_off else 1
            items.append((event.tick,priority,serial,event))
        items.sort(key=lambda row:row[:3])
        new_track=MidiTrack.from_events(tuple(row[3] for row in items),end=track.end)
        if len(new_track.events)>45000:
            raise MidiLimitError('Compiled comp track exceeds MIDI event budget')
        for channel in {s.channel for s in plan.sections if s.target_track==track_index}:
            _note_spans(new_track,channel)
        tracks.append(new_track)
    output=MidiFile(source.midi.format,source.midi.division,tuple(tracks))
    encoded=encode_smf(output)
    parsed=parse_smf(encoded)
    if parsed.midi!=output:
        raise MidiIntegrityError('Comp MIDI output changed during serialization')
    if any(_nonnote_events(a)!=_nonnote_events(b) for a,b in zip(source.midi.tracks,output.tracks)):
        raise MidiIntegrityError('Comp unexpectedly altered non-note MIDI metadata')
    digest=_sha256(encoded).hexdigest()
    if plan.expected_output_sha256 is not None and digest!=plan.expected_output_sha256:
        raise MidiIntegrityError('Comp output differs from pinned MIDI SHA256')
    untouched=sum(1 for i in range(len(source.midi.tracks)) if
                   not removed_per_track[i] and not insert_per_track[i])
    return CompResult(output,encoded,CompReceipt(
        source.sha256,plan.sha256,digest,len(encoded),len(takes),len(plan.sections),
        removed_notes,inserted_notes,True,untouched,tuple(reports)))
