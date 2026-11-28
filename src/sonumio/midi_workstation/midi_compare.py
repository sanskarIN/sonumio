"""Bounded, objective comparison of two original MIDI performances.

This is a machine-readable inspection of played note timing and velocities,
not a grading system, quality judgement, audio similarity, plagiarism check,
or neural transcription. No original recording is changed. Both inputs carry
independent tempo maps: compare real microsecond positions rather than
assuming matching ticks, PPQ divisions, or constant BPM.

Each note may match once. Exact-pitch/channel groups use a monotone dynamic
program with deterministic skip/match choices. This avoids greedy matching
errors where a close early candidate blocks a later better one. An explicit
budget caps the total number of DP states *before* allocating matrices.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from fractions import Fraction
from hashlib import sha256 as _sha256

from .contracts import MidiFormatError, MidiLimitError, MidiWorkstationError, integer
from .model import MidiFile, MidiSnapshot
from .performance import PerformanceSettings, reconstruct_performance
from .tempo import TempoMap

PROTOCOL = 'sonumio-source-pinned-midi-performance-comparison-v1'
MAX_COMPARE_STATES = 1_000_000
MAX_PAIRS = 8192
MAX_GROUPS = 4096
MAX_COMPARE_NOTES = 5000
MAX_TOLERANCE_US = 10_000_000


@dataclass(frozen=True, slots=True)
class MidiCompareOptions:
    onset_tolerance_us: int = 40_000
    offset_tolerance_us: int = 75_000
    match_mode: str = 'channel_pitch'
    duration_mode: str = 'physical'
    velocity_weight: int = 20
    max_states: int = MAX_COMPARE_STATES
    max_reported_pairs: int = MAX_PAIRS
    reference_track: int | None = None
    recorded_track: int | None = None
    minimum_pitch: int = 0
    maximum_pitch: int = 127
    allow_unmatched_note_offs: bool = False
    allow_dangling_notes: bool = False

    def __post_init__(self):
        integer(self.onset_tolerance_us, 'comparison onset tolerance', 0, MAX_TOLERANCE_US)
        integer(self.offset_tolerance_us, 'comparison offset tolerance', 0, MAX_TOLERANCE_US)
        if self.match_mode not in ('pitch', 'channel_pitch', 'track_channel_pitch'):
            raise MidiWorkstationError('Unknown MIDI comparison routing policy')
        if self.duration_mode not in ('physical', 'sustained'):
            raise MidiWorkstationError('Unknown MIDI note-duration comparison policy')
        integer(self.velocity_weight, 'velocity comparison weight', 0, 1000)
        integer(self.max_states, 'comparison DP state budget', 1, MAX_COMPARE_STATES)
        integer(self.max_reported_pairs, 'reported matches budget', 1, MAX_PAIRS)
        for value, label in ((self.reference_track, 'reference track'),
                             (self.recorded_track, 'recorded track')):
            if value is not None:
                integer(value, label, 0, 63)
        integer(self.minimum_pitch, 'minimum comparison pitch', 0, 127)
        integer(self.maximum_pitch, 'maximum comparison pitch', self.minimum_pitch, 127)
        for key in ('allow_unmatched_note_offs', 'allow_dangling_notes'):
            if type(getattr(self, key)) is not bool:
                raise MidiWorkstationError(key+' must be boolean')


@dataclass(frozen=True, slots=True)
class TimedNote:
    track: int
    channel: int
    pitch: int
    velocity: int
    onset_us: Fraction
    release_us: Fraction
    duration_us: Fraction
    onset_tick: int
    release_tick: int
    sustained: bool

    def __post_init__(self):
        integer(self.track, 'timed note track', 0, 63)
        integer(self.channel, 'timed note channel', 0, 15)
        integer(self.pitch, 'timed note pitch', 0, 127)
        integer(self.velocity, 'timed note velocity', 1, 127)
        for key in ('onset_us', 'release_us', 'duration_us'):
            value = getattr(self, key)
            if type(value) is not Fraction or value < 0:
                raise MidiWorkstationError('Timed note requires nonnegative rational duration')
        if self.release_us < self.onset_us or self.duration_us != self.release_us-self.onset_us:
            raise MidiWorkstationError('Timed note interval is inconsistent')
        if type(self.sustained) is not bool:
            raise MidiWorkstationError('Timed note sustained must be bool')

    def as_dict(self):
        return {**asdict(self), 'onset_us': _fraction(self.onset_us),
                'release_us': _fraction(self.release_us),
                'duration_us': _fraction(self.duration_us)}


@dataclass(frozen=True, slots=True)
class MidiNoteMatch:
    reference_track: int
    recorded_track: int
    channel: int
    pitch: int
    reference_onset_tick: int
    recorded_onset_tick: int
    onset_error_us: Fraction
    release_error_us: Fraction
    velocity_error: int
    reference_velocity: int
    recorded_velocity: int
    reference_duration_us: Fraction
    recorded_duration_us: Fraction

    def __post_init__(self):
        for name in ('onset_error_us','release_error_us','reference_duration_us','recorded_duration_us'):
            if type(getattr(self,name)) is not Fraction:
                raise MidiWorkstationError('MIDI match errors must use exact rational times')

    def as_dict(self):
        return {**asdict(self),
                'onset_error_us':_fraction(self.onset_error_us),
                'release_error_us':_fraction(self.release_error_us),
                'reference_duration_us':_fraction(self.reference_duration_us),
                'recorded_duration_us':_fraction(self.recorded_duration_us)}


def _fraction(value):
    return {'numerator':value.numerator, 'denominator':value.denominator}


def _round_to_microseconds(value: Fraction):
    return (2*value.numerator + value.denominator)//(2*value.denominator)


@dataclass(frozen=True,slots=True)
class MidiPerformanceComparison:
    reference_sha256: str
    recorded_sha256: str
    reference_notes: int
    recorded_notes: int
    matched_notes: int
    missing_notes: int
    additional_notes: int
    evaluated_states: int
    compared_groups: int
    onset_tolerance_us: int
    offset_tolerance_us: int
    match_mode: str
    duration_mode: str
    mean_absolute_onset_error_us: Fraction
    mean_absolute_release_error_us: Fraction
    maximum_absolute_onset_error_us: Fraction
    maximum_absolute_release_error_us: Fraction
    mean_absolute_velocity_error: Fraction
    reported_pairs: tuple[MidiNoteMatch,...]
    truncated_pairs: int
    protocol: str = PROTOCOL

    def __post_init__(self):
        if self.matched_notes+self.missing_notes!=self.reference_notes:
            raise MidiWorkstationError('Comparison count does not partition reference notes')
        if self.matched_notes+self.additional_notes!=self.recorded_notes:
            raise MidiWorkstationError('Comparison count does not partition recorded notes')
        if len(self.reported_pairs)+self.truncated_pairs!=self.matched_notes:
            raise MidiWorkstationError('Comparison pair count is inconsistent')

    def as_dict(self):
        result=asdict(self)
        for name in ('mean_absolute_onset_error_us','mean_absolute_release_error_us',
                     'maximum_absolute_onset_error_us','maximum_absolute_release_error_us',
                     'mean_absolute_velocity_error'):
            result[name]=_fraction(getattr(self,name))
        result['reported_pairs']=[pair.as_dict() for pair in self.reported_pairs]
        result['source_modified']=False
        result['model_inference']=False
        result['audio_rendered']=False
        result['perceptual_quality_established']=False
        result['performance_grade_inferred']=False
        result['remote_publication']=False
        return result


def _extract(snapshot: MidiSnapshot, *, track: int | None,
             options: MidiCompareOptions) -> tuple[TimedNote,...]:
    if track is not None and track >= len(snapshot.midi.tracks):
        raise MidiWorkstationError('MIDI comparison selected track does not exist')
    if snapshot.midi.format == 2 and track is None:
        raise MidiWorkstationError('Format-2 comparison requires explicit sequence track')
    actual = PerformanceSettings(unmatched_note_off='ignore' if options.allow_unmatched_note_offs else 'reject',
                                 dangling_note_on='close' if options.allow_dangling_notes else 'reject',
                                 isolate_tracks=True)
    performance = reconstruct_performance(snapshot.midi, actual)
    notes=[]
    clocks={}
    for note in performance.notes:
        if track is not None and note.track != track:
            continue
        if not options.minimum_pitch <= note.pitch <= options.maximum_pitch:
            continue
        if note.track not in clocks:
            clocks[note.track] = TempoMap.from_midi(snapshot.midi,
                track=note.track if snapshot.midi.format == 2 else None)
        clock=clocks[note.track]
        stop = note.key_release if options.duration_mode=='physical' else note.sound_stop
        onset=clock.tick_to_microseconds(note.start)
        released=clock.tick_to_microseconds(stop)
        notes.append(TimedNote(note.track,note.channel,note.pitch,note.velocity,
                               onset,released,released-onset,note.start,stop,note.sustained))
        if len(notes)>MAX_COMPARE_NOTES:
            raise MidiLimitError('MIDI performance comparison exceeds note budget')
    notes.sort(key=lambda n:(n.onset_us,n.track,n.channel,n.pitch,n.release_us,n.velocity))
    return tuple(notes)


def _group_key(note:TimedNote,mode:str):
    if mode=='pitch':
        return (note.pitch,)
    if mode=='channel_pitch':
        return (note.channel,note.pitch)
    return (note.track,note.channel,note.pitch)


def _groups(notes,mode):
    output=defaultdict(list)
    for note in notes:
        output[_group_key(note,mode)].append(note)
    for group in output.values():
        group.sort(key=lambda n:(n.onset_us,n.release_us,n.velocity,n.track))
    return output


def _cost(ref:TimedNote,rec:TimedNote,options:MidiCompareOptions):
    onset=abs(ref.onset_us-rec.onset_us)
    release=abs(ref.release_us-rec.release_us)
    if onset>options.onset_tolerance_us or release>options.offset_tolerance_us:
        return None
    # Canonical objective tuple: maximize matched count first, then minimize
    # weighted timing/velocity difference; Fraction never accumulates drift.
    return (onset+release + Fraction(abs(ref.velocity-rec.velocity)*options.velocity_weight,1))


def _align(a:list[TimedNote],b:list[TimedNote],options:MidiCompareOptions):
    """Monotone dynamic program, prioritizing match count and low error.

    We use a single matrix of scores and an explicit trace. Each state stores
    (matched-note-count, total-discrepancy); a match wins against skipping if
    it increases match count or, on a tie, reduces objective discrepancy.
    """
    n,m=len(a),len(b)
    limit=(n+1)*(m+1)
    if limit>options.max_states:
        raise MidiLimitError('MIDI comparison group exceeds dynamic-programming cap')
    score=[[(0,Fraction(0)) for _ in range(m+1)] for _ in range(n+1)]
    trace=[[0]*(m+1) for _ in range(n+1)]
    for i in range(1,n+1):
        trace[i][0]=1
    for j in range(1,m+1):
        trace[0][j]=2
    for i in range(1,n+1):
        for j in range(1,m+1):
            up=score[i-1][j]
            left=score[i][j-1]
            # Prefer skipping a reference over skipping a recorded item on
            # exact score ties, so the matching is stable across runtimes.
            best,how=(up,1) if (up[0]>left[0] or up[0]==left[0] and up[1]<=left[1]) else (left,2)
            cost=_cost(a[i-1],b[j-1],options)
            if cost is not None:
                count,costsum=score[i-1][j-1]
                diagonal=(count+1,costsum+cost)
                if diagonal[0]>best[0] or diagonal[0]==best[0] and diagonal[1]<=best[1]:
                    best,how=diagonal,3
            score[i][j]=best
            trace[i][j]=how
    i,j=n,m
    matches=[]
    while i or j:
        move=trace[i][j]
        if move==3:
            matches.append((a[i-1],b[j-1]))
            i-=1;j-=1
        elif move==1:
            i-=1
        elif move==2:
            j-=1
        else:
            raise MidiWorkstationError('Invalid MIDI comparison traceback state')
    matches.reverse()
    return matches,limit


def compare_midi_performances(reference: MidiSnapshot, recorded: MidiSnapshot,
                              options: MidiCompareOptions=MidiCompareOptions()):
    if (not isinstance(reference,MidiSnapshot) or not isinstance(recorded,MidiSnapshot)
            or not isinstance(options,MidiCompareOptions)):
        raise MidiWorkstationError('Expected two verified MIDI snapshots and comparison options')
    ref=_extract(reference,track=options.reference_track,options=options)
    rec=_extract(recorded,track=options.recorded_track,options=options)
    left,right=_groups(ref,options.match_mode),_groups(rec,options.match_mode)
    keys=sorted(set(left)|set(right))
    if len(keys)>MAX_GROUPS:
        raise MidiLimitError('Too many independent MIDI performance groups')
    needed=sum((len(left[key])+1)*(len(right[key])+1) for key in keys)
    if needed>options.max_states:
        raise MidiLimitError('Total performance comparison exceeds DP work budget')
    aligned=[]
    states=0
    for key in keys:
        matching,count=_align(left[key],right[key],options)
        states+=count
        aligned.extend(matching)
    aligned.sort(key=lambda x:(x[0].onset_us,x[0].track,x[0].channel,
                               x[0].pitch,x[1].onset_us,x[1].track))
    pairs=[]
    onset_sum=release_sum=maximum_onset=maximum_release=Fraction(0)
    velocity_sum=0
    for a,b in aligned:
        onset=b.onset_us-a.onset_us
        release=b.release_us-a.release_us
        onset_sum+=abs(onset)
        release_sum+=abs(release)
        maximum_onset=max(maximum_onset,abs(onset))
        maximum_release=max(maximum_release,abs(release))
        velocity_sum+=abs(b.velocity-a.velocity)
        if len(pairs)<options.max_reported_pairs:
            pairs.append(MidiNoteMatch(a.track,b.track,b.channel,b.pitch,
                   a.onset_tick,b.onset_tick,onset,release,
                   b.velocity-a.velocity,a.velocity,b.velocity,
                   a.duration_us,b.duration_us))
    count=len(aligned)
    return MidiPerformanceComparison(reference.sha256,recorded.sha256,
           len(ref),len(rec),count,len(ref)-count,len(rec)-count,states,len(keys),
           options.onset_tolerance_us,options.offset_tolerance_us,
           options.match_mode,options.duration_mode,
           onset_sum/count if count else Fraction(0),
           release_sum/count if count else Fraction(0),
           maximum_onset,maximum_release,
           Fraction(velocity_sum,count) if count else Fraction(0),
           tuple(pairs),count-len(pairs))
