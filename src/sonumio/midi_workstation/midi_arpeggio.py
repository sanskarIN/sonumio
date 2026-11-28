"""Original, deterministic MIDI arpeggio overlays from explicit source chords.

This bounded symbolic arranger consumes an actual selected source MIDI track
and channel, builds chords from physical simultaneous note-on groups, and
adds a *new* independently voiced track. It never removes the original chord
performance, silently substitutes an external sound, or claims trained AI.

Unlike chord recognition on a recording, the pitches are sourced from typed
original MIDI notes. The algorithm is a transparent repeatable note-order
transformation, with opt-in format-0 promotion and a protected free output
channel so it cannot silently hijack another instrument's MIDI routing.
"""
from __future__ import annotations

from dataclasses import asdict,dataclass
from hashlib import sha256 as _sha256
import random

from .contracts import MidiIntegrityError,MidiLimitError,MidiWorkstationError,integer
from .model import MidiEvent,MidiFile,MidiSnapshot,MidiTrack
from .performance import PerformanceSettings,reconstruct_performance
from .smf import encode_smf,parse_smf

PROTOCOL='sonumio-original-midi-arpeggiator-v1'
MAX_ARP_NOTES=8192
MAX_ARP_CHORDS=2048
MAX_ARP_SOURCE_NOTES=16384


@dataclass(frozen=True,slots=True)
class ArpeggioOptions:
    track:int
    channel:int
    step_ticks:int=120
    gate_ticks:int=90
    pattern:str='up'
    octaves:int=1
    onset_window_ticks:int=0
    velocity_milli:int=1000
    minimum_chord_size:int=2
    maximum_chord_size:int=16
    output_channel:int|None=None
    output_program:int=24
    seed:int=0
    promote_format0:bool=False
    maximum_output_notes:int=MAX_ARP_NOTES

    def __post_init__(self):
        integer(self.track,'source arpeggio track',0,63)
        integer(self.channel,'source arpeggio channel',0,15)
        if self.channel==9:
            raise MidiWorkstationError('Arpeggiation requires pitched source, not percussion')
        integer(self.step_ticks,'arpeggio step ticks',1,4096)
        integer(self.gate_ticks,'arpeggio gate ticks',1,4096)
        if self.pattern not in ('up','down','updown','seeded-random'):
            raise MidiWorkstationError('Unknown deterministic arpeggio note order')
        integer(self.octaves,'arpeggio octave range',1,3)
        integer(self.onset_window_ticks,'simultaneous onset window',0,128)
        integer(self.velocity_milli,'arpeggio velocity multiplier',1,2000)
        integer(self.minimum_chord_size,'minimum chord pitch count',2,16)
        integer(self.maximum_chord_size,'maximum chord pitch count',self.minimum_chord_size,16)
        if self.output_channel is not None:
            integer(self.output_channel,'arpeggio output channel',0,15)
            if self.output_channel==9:
                raise MidiWorkstationError('Percussion channel cannot receive pitched arpeggio')
        integer(self.output_program,'arpeggio General MIDI program',0,127)
        integer(self.seed,'arpeggio random seed',0,2**32-1)
        if type(self.promote_format0) is not bool:
            raise MidiWorkstationError('Format promotion must be explicit boolean')
        integer(self.maximum_output_notes,'maximum arpeggio output notes',1,MAX_ARP_NOTES)


@dataclass(frozen=True,slots=True)
class ArpeggioReceipt:
    source_sha256:str
    output_sha256:str
    source_track:int
    source_channel:int
    output_channel:int
    output_track:int
    source_chords:int
    source_notes:int
    written_notes:int
    truncated_octave_candidates:int
    note_order:str
    total_output_events:int
    output_bytes:int
    source_track_preserved:bool
    protocol:str=PROTOCOL

    def as_dict(self):
        return {**asdict(self),
                'source_event_stream_preserved':True,
                'trained_model_inference':False,
                'original_symbolic_generation':True,
                'audio_rendered':False,
                'external_sample_library_used':False,
                'source_file_modified':False}


@dataclass(frozen=True,slots=True)
class ArpeggioResult:
    midi:MidiFile
    encoded:bytes
    receipt:ArpeggioReceipt

    def __post_init__(self):
        if not isinstance(self.midi,MidiFile) or type(self.encoded) is not bytes:
            raise MidiWorkstationError('Expected verified symbolic arpeggio result')
        if _sha256(self.encoded).hexdigest()!=self.receipt.output_sha256:
            raise MidiIntegrityError('Arpeggio result differs from receipt SHA-256')


def _pick_output_channel(original:MidiFile,preferred:int|None):
    used={event.channel_number for _,event in original.each_channel()}
    if preferred is not None:
        if preferred in used:
            raise MidiWorkstationError('Requested output channel is used by original music')
        return preferred
    for channel in range(16):
        if channel!=9 and channel not in used:
            return channel
    raise MidiLimitError('No free pitched MIDI channel for independent arpeggio')


def _source_chords(source:MidiSnapshot,options:ArpeggioOptions):
    midi=source.midi
    if options.track>=len(midi.tracks):
        raise MidiWorkstationError('Arpeggio source track does not exist')
    notes=tuple(note for note in reconstruct_performance(midi,PerformanceSettings(
       same_pitch='reject',unmatched_note_off='reject',
       dangling_note_on='reject',sustain=False,all_notes_off=False)).notes
       if note.track==options.track and note.channel==options.channel)
    if len(notes)>MAX_ARP_SOURCE_NOTES:
        raise MidiLimitError('Arpeggio source note count exceeds budget')
    groups=[]
    current=[]
    first=None
    for note in notes:
        if first is None or note.start-first<=options.onset_window_ticks:
            current.append(note)
            if first is None:first=note.start
        else:
            groups.append(tuple(current));current=[note];first=note.start
    if current:groups.append(tuple(current))
    eligible=[]
    for notes in groups:
        if len(notes)<options.minimum_chord_size:continue
        if len(notes)>options.maximum_chord_size:
            raise MidiLimitError('Source chord exceeds declared pitch grouping budget')
        if len({n.pitch for n in notes})!=len(notes):
            raise MidiWorkstationError('Arpeggio chord contains ambiguous duplicate pitches')
        if min(n.key_release for n in notes)<=max(n.start for n in notes):
            raise MidiWorkstationError('Source chord releases before all notes begin')
        eligible.append(notes)
    if len(eligible)>MAX_ARP_CHORDS:
        raise MidiLimitError('Arpeggio chord group count exceeds budget')
    if not eligible:
        raise MidiWorkstationError('No source chord meets the selected arpeggio policy')
    return eligible,len(notes)


def _pitches(notes,octaves):
    candidates=[]
    truncated=0
    for octave in range(octaves):
        for note in sorted(notes,key=lambda x:x.pitch):
            pitch=note.pitch+octave*12
            if pitch>127:
                truncated+=1
            else:candidates.append((pitch,note.velocity))
    if not candidates:
        raise MidiWorkstationError('Arpeggio chord has no representable MIDI pitches')
    return tuple(candidates),truncated


def _pattern_values(candidates,mode,seed):
    if mode=='up':return tuple(range(len(candidates)))
    if mode=='down':return tuple(reversed(range(len(candidates))))
    if mode=='updown':
        count=len(candidates)
        return tuple(range(count))+tuple(range(count-2,0,-1)) if count>2 else tuple(range(count))
    # A seeded random permutation, not random-with-replacement, makes each
    # cycle use all chord pitches once before reshuffling deterministically.
    r=random.Random(seed)
    values=list(range(len(candidates)))
    r.shuffle(values)
    return tuple(values)


def arpeggiate_midi(source:MidiSnapshot,
                    options:ArpeggioOptions)->ArpeggioResult:
    if not isinstance(source,MidiSnapshot) or not isinstance(options,ArpeggioOptions):
        raise MidiWorkstationError('Expected typed MIDI arpeggio source and settings')
    original=source.midi
    if original.format==2:
        raise MidiWorkstationError('Independent format-2 MIDI cannot share an arpeggio transport')
    if original.format==0 and not options.promote_format0:
        raise MidiWorkstationError('Format-0 arpeggio needs explicit format-1 promotion')
    if len(original.tracks)>=64:
        raise MidiLimitError('Arpeggio destination would exceed track budget')
    output_channel=_pick_output_channel(original,options.output_channel)
    chords,source_notes=_source_chords(source,options)
    built=[MidiEvent.meta(0,0x03,b'Sonumio original arpeggio'),
           MidiEvent.channel(0,0xc,output_channel,options.output_program)]
    written=truncated=0
    for group in chords:
        pitches,missing=_pitches(group,options.octaves)
        truncated+=missing
        start=max(note.start for note in group)
        stop=min(note.key_release for note in group)
        order=_pattern_values(pitches,options.pattern,
              options.seed ^ (start*2654435761 & 0xffffffff))
        tick=start
        step=0
        while tick<stop:
            pitch,velocity=pitches[order[step%len(order)]]
            rendered_velocity=min(127,max(1,(velocity*options.velocity_milli+500)//1000))
            cutoff=min(stop,tick+options.gate_ticks,tick+options.step_ticks)
            if cutoff<=tick:
                raise MidiIntegrityError('Arpeggio generator collapsed a note duration')
            built.append(MidiEvent.channel(tick,0x9,output_channel,pitch,rendered_velocity))
            built.append(MidiEvent.channel(cutoff,0x8,output_channel,pitch,0))
            written+=1
            if written>options.maximum_output_notes:
                raise MidiLimitError('Arpeggio exceeds requested rendered note budget')
            step+=1
            tick+=options.step_ticks
    # Offs before ons at a shared time prevent ambiguous repeated notes.
    built.sort(key=lambda event:(event.tick,
       0 if event.is_note_off else 1 if event.status==0xff else
       2 if event.kind==0xc else 3))
    generated=MidiTrack.from_events(tuple(built),end=original.end)
    output=MidiFile(1,original.division,original.tracks+(generated,))
    if output.tracks[:-1]!=original.tracks:
        raise MidiIntegrityError('Original MIDI tracks changed during arpeggio overlay')
    encoded=encode_smf(output)
    if parse_smf(encoded).midi!=output:
        raise MidiIntegrityError('Arpeggio MIDI differs after canonical SMF encoding')
    return ArpeggioResult(output,encoded,ArpeggioReceipt(source.sha256,
        _sha256(encoded).hexdigest(),options.track,options.channel,
        output_channel,len(original.tracks),len(chords),source_notes,written,
        truncated,options.pattern,len(generated.events),len(encoded),True))
