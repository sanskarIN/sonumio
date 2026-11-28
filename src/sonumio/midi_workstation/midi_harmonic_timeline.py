"""Objective chord-template evidence over exact original MIDI score measures.

This read-only symbolic analysis integrates each verified physical note's
velocity-weighted overlap with each bar. It delegates triad and seventh
hypotheses to the project's existing transparent pitch-class template engine,
never claiming a calibrated classifier, accurate harmony transcription, or
trained neural inference. Non-pitched drums are always ignored.

A note tied across a measure contributes to each measure in proportion to its
overlap, rather than being attributed only to its onset. Meter-change bars
retain the exact rational cut points of the source's musical-grid module.
"""
from __future__ import annotations

from dataclasses import asdict,dataclass
from fractions import Fraction

from .contracts import MidiLimitError,MidiWorkstationError,integer
from .harmony import CHORD_INTERVALS,estimate_chords
from .midi_meter_grid import build_musical_grid
from .model import MidiSnapshot
from .performance import PerformanceSettings,reconstruct_performance

PROTOCOL='sonumio-symbolic-midi-harmonic-timeline-v1'
MAX_ANALYSIS_BARS=1024
MAX_ANALYSIS_NOTES=8192
MAX_ANALYSIS_INTERSECTIONS=1_000_000
MAX_HYPOTHESES=8


@dataclass(frozen=True,slots=True)
class HarmonicTimelineOptions:
    track:int|None=None
    channel:int|None=None
    first_bar:int=1
    maximum_bars:int=64
    candidates:int=3
    audible_notes:bool=False
    minimum_distinct_pitches:int=3
    qualities:tuple[str,...]=('major','minor','diminished','dominant7')

    def __post_init__(self):
        if self.track is not None:integer(self.track,'harmonic source track',0,63)
        if self.channel is not None:integer(self.channel,'harmonic source channel',0,15)
        integer(self.first_bar,'first requested bar',1,MAX_ANALYSIS_BARS+1)
        integer(self.maximum_bars,'maximum requested bars',1,MAX_ANALYSIS_BARS)
        integer(self.candidates,'harmonic hypotheses per bar',1,MAX_HYPOTHESES)
        integer(self.minimum_distinct_pitches,'minimum distinct chord tones',1,12)
        if type(self.audible_notes) is not bool:
            raise MidiWorkstationError('Audible duration policy must be exact boolean')
        if (type(self.qualities) is not tuple or not 1<=len(self.qualities)<=12
                or len(set(self.qualities))!=len(self.qualities)
                or any(q not in CHORD_INTERVALS for q in self.qualities)):
            raise MidiWorkstationError('Invalid supported tonal chord hypotheses')


@dataclass(frozen=True,slots=True)
class HarmonicBar:
    number:int
    start_numerator:int
    start_denominator:int
    stop_numerator:int
    stop_denominator:int
    input_notes:int
    represented_pitch_classes:int
    total_weight:float
    hypotheses:tuple[dict,...]

    def as_dict(self):return asdict(self)


@dataclass(frozen=True,slots=True)
class HarmonicTimeline:
    source_sha256:str
    ppqn:int
    total_bars:int
    analyzed_bars:tuple[HarmonicBar,...]
    selection:dict
    observations:int
    protocol:str=PROTOCOL

    def as_dict(self):
        return {**asdict(self),
           'analysis_only':True,'original_source_modified':False,
           'trained_model_inference':False,
           'chord_labels_are_hypotheses':True,
           'perceptual_quality_established':False,
           'root_note_detection_guaranteed':False}


def _notes_for_analysis(source:MidiSnapshot,options:HarmonicTimelineOptions):
    midi=source.midi
    if midi.format==2:
        raise MidiWorkstationError('Independent type-2 MIDI needs separate music analysis')
    if midi.division.smpte:
        raise MidiWorkstationError('Chord measures require a PPQN musical score clock')
    if options.track is not None and options.track>=len(midi.tracks):
        raise MidiWorkstationError('Requested chord source track does not exist')
    performed=reconstruct_performance(midi,PerformanceSettings(
        same_pitch='reject',unmatched_note_off='reject',dangling_note_on='reject',
        sustain=options.audible_notes))
    notes=tuple(note for note in performed.notes
        if note.channel!=9
        and (options.track is None or note.track==options.track)
        and (options.channel is None or note.channel==options.channel))
    if len(notes)>MAX_ANALYSIS_NOTES:
        raise MidiLimitError('Harmonic analysis exceeds source note budget')
    return notes


def _as_fraction(value:Fraction):
    return value.numerator,value.denominator


def analyze_harmonic_timeline(source:MidiSnapshot,
          options:HarmonicTimelineOptions=HarmonicTimelineOptions())->HarmonicTimeline:
    if not isinstance(source,MidiSnapshot) or not isinstance(options,HarmonicTimelineOptions):
        raise MidiWorkstationError('Expected verified MIDI and harmonic timeline options')
    # Fail before building a shared grid for independent format-2 timelines.
    if source.midi.format == 2:
        raise MidiWorkstationError('Independent type-2 MIDI needs separate music analysis')
    grid=build_musical_grid(source,maximum_bars=MAX_ANALYSIS_BARS)
    notes=_notes_for_analysis(source,options)
    selected=grid.bars[options.first_bar-1:options.first_bar-1+options.maximum_bars]
    observations=0
    result=[]
    # A bounded sorted sliding onset list avoids repeatedly scanning every
    # future note, while notes spanning many bars keep contributing correctly.
    cursor=0
    active=[]
    for bar in selected:
        while cursor<len(notes) and notes[cursor].start<bar.stop:
            active.append(notes[cursor])
            cursor+=1
        active=[note for note in active
                if (note.sound_stop if options.audible_notes else note.key_release)>bar.start]
        evidence={}
        used_notes=0
        for note in active:
            stop=note.sound_stop if options.audible_notes else note.key_release
            overlap=max(Fraction(0),min(bar.stop,Fraction(stop))-max(bar.start,Fraction(note.start)))
            if overlap<=0:continue
            observations+=1
            if observations>MAX_ANALYSIS_INTERSECTIONS:
                raise MidiLimitError('Harmonic overlap integration exceeds calculation budget')
            used_notes+=1
            # Normalize to one bar before applying MIDI velocity. This makes
            # evidence strengths comparable between short and long measures.
            weight=float(overlap/bar.length)*note.velocity/127.
            evidence[note.pitch]=evidence.get(note.pitch,0.)+weight
        pitch_classes={pitch%12 for pitch,weight in evidence.items() if weight>0}
        hypotheses=[]
        if len(pitch_classes)>=options.minimum_distinct_pitches:
            candidates=estimate_chords(tuple(sorted(evidence.items())),
               qualities=options.qualities,candidates=options.candidates,
               require_three_distinct=options.minimum_distinct_pitches>=3)
            for candidate in candidates:
                hypotheses.append({'root':candidate.chord.root,
                    'quality':candidate.chord.quality,
                    'symbol':candidate.chord.symbol,
                    'score':candidate.score,
                    'coverage':candidate.coverage,
                    'root_present':candidate.root_present,
                    'out_of_chord_weight':candidate.out_of_chord_weight})
        start_num,start_den=_as_fraction(bar.start)
        stop_num,stop_den=_as_fraction(bar.stop)
        result.append(HarmonicBar(bar.number,start_num,start_den,stop_num,stop_den,
                     used_notes,len(pitch_classes),sum(evidence.values()),
                     tuple(hypotheses)))
    return HarmonicTimeline(source.sha256,grid.ppqn,len(grid.bars),tuple(result),{
          'track':options.track,'channel':options.channel,
          'first_bar':options.first_bar,'maximum_bars':options.maximum_bars,
          'audible_notes':options.audible_notes,
          'qualities':list(options.qualities)},observations)
