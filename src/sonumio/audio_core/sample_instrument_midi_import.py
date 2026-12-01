"""Explicit Standard MIDI File to sample-instrument score mapping.

Reuse the existing bounded MIDI parser. No General MIDI soundfont is
assumed: the author maps each (track, channel) to a verified sample program.
The supported controller state is converted to the instrument's existing
stepwise expression, pan, pitch bend and sustain lanes. Unsupported events
are rejected or listed under an explicitly selected loss policy.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
from hashlib import sha256

from ..errors import GenerationError
from ..music_midi_read import MidiDocument, decode_midi, _tempo_map
from .errors import AudioIntegrityError, AudioLimitError
from .sample_instrument_io import InstrumentProject
from .sample_instrument_model import (CONTROL_DEFAULTS, InstrumentBank, InstrumentNote, InstrumentPart,
    InstrumentRenderOptions, InstrumentScore, PerformanceLane, PerformancePoint, MAX_INSTRUMENTS,
    MAX_INSTRUMENT_NOTES, MAX_CONTROL_POINTS, MAX_CONTROL_LANES)
from .sample_sequence import (MAX_FRAMES, MAX_TICKS, SequenceError, TempoMap, TempoPoint,
    _integer, _label, _number, _round_frame, _tuple)
from .sample_sequence_project import _sha


@dataclass(frozen=True, slots=True)
class MidiImportBinding:
    track: int
    channel: int
    part: str
    program: str
    expected_midi_program: int | None = None
    gain: float = 1.
    pan: float = 0.
    transpose: int = 0

    def __post_init__(self) -> None:
        _integer(self.track, "MIDI source track", 0, 31)
        _integer(self.channel, "MIDI source channel", 0, 15)
        InstrumentPart(self.part, self.program, self.gain, self.pan, self.transpose)
        if self.expected_midi_program is not None:
            _integer(self.expected_midi_program, "expected MIDI program", 0, 127)

    @property
    def source(self) -> tuple[int, int]:
        return self.track, self.channel


@dataclass(frozen=True, slots=True)
class MidiImportOptions:
    bindings: tuple[MidiImportBinding, ...]
    target_ppq: int | None = None
    max_target_tick_error: float = 0.
    max_timing_drift_us: float = 1000.
    allow_unsupported: bool = False
    allow_unmapped_channels: bool = False
    channel_scope: str = "global"
    tail_frames: int = 0
    seed: int = 0
    render: InstrumentRenderOptions = InstrumentRenderOptions()

    def __post_init__(self) -> None:
        _tuple(self.bindings, MidiImportBinding, "MIDI import bindings", 1, MAX_INSTRUMENTS)
        if len({row.source for row in self.bindings}) != len(self.bindings) or len({row.part for row in self.bindings}) != len(self.bindings):
            raise SequenceError("MIDI import sources and destination parts must each be unique")
        if self.target_ppq is not None:
            _integer(self.target_ppq, "target instrument PPQ", 1, 9600)
        _number(self.max_target_tick_error, "maximum target tick error", 0, .5)
        _number(self.max_timing_drift_us, "maximum MIDI timing drift microseconds", 0, 1_000_000)
        if type(self.allow_unsupported) is not bool or type(self.allow_unmapped_channels) is not bool:
            raise SequenceError("MIDI import loss policies must be Boolean")
        if self.channel_scope not in ("global", "track"):
            raise SequenceError("unknown MIDI channel ownership policy")
        _integer(self.tail_frames, "MIDI import audio tail", 0, MAX_FRAMES)
        _integer(self.seed, "MIDI import score seed", 0, 2**64-1)
        if type(self.render) is not InstrumentRenderOptions:
            raise SequenceError("expected instrument render options")


@dataclass(frozen=True, slots=True)
class MidiImportPartReport:
    track: int
    channel: int
    part: str
    target_program: str
    source_programs: tuple[int, ...]
    notes: int
    controls: int
    unsupported_events: tuple[tuple[str, int], ...]
    rpn_pitch_range_changes: int
    final_source_bend_range_cents: int
    target_bend_range_cents: float
    max_abs_bend_cents: float


@dataclass(frozen=True, slots=True)
class MidiImportResult:
    project: InstrumentProject
    midi_sha256: str
    midi_format: int
    source_ppq: int
    source_end_tick: int
    max_target_tick_error: float
    max_timing_drift_us: float
    parts: tuple[MidiImportPartReport, ...]
    omitted_channels: tuple[tuple[int, int, int], ...]
    sysex_events: int
    unapplied_meta_events: tuple[tuple[int, int], ...]
    channel_scope: str

    def summary(self) -> dict:
        return {"protocol": "sonumio-instrument-midi-import-v1", "midi_sha256": self.midi_sha256,
            "midi_format": self.midi_format, "source_ppq": self.source_ppq,
            "source_end_tick": self.source_end_tick, "target_ppq": self.project.score.tempo.ppq,
            "target_end_tick": self.project.score.length_ticks, "project_sha256": self.project.sha256,
            "max_target_tick_error": self.max_target_tick_error, "max_timing_drift_us": self.max_timing_drift_us,
            "parts": [asdict(row) for row in self.parts], "omitted_channels": list(self.omitted_channels),
            "sysex_events": self.sysex_events, "unapplied_meta_events": list(self.unapplied_meta_events),
            "channel_scope": self.channel_scope, "physical_key_on_off_preserved": self.max_target_tick_error == 0.,
            "physical_note_times_quantized": self.max_target_tick_error > 0.,
            "note_off_velocity_preserved": False, "sample_timbres_inferred": False, "model_inference": False}


class _TickMap:
    def __init__(self, source_ppq: int, options: MidiImportOptions):
        self.source_ppq = source_ppq
        self.target_ppq = options.target_ppq or source_ppq
        _integer(self.target_ppq,"instrument target PPQ",1,9600)
        self.maximum_error = Fraction(0)
        self.tolerance = Fraction(str(options.max_target_tick_error))
        self.used: dict[int,int] = {}

    def convert(self, tick: int) -> int:
        if tick in self.used:
            return self.used[tick]
        exact = Fraction(tick * self.target_ppq,self.source_ppq)
        mapped = _round_frame(exact)
        error = abs(exact-mapped)
        if error > self.tolerance:
            raise SequenceError("MIDI tick quantization exceeds explicit error tolerance")
        _integer(mapped,"imported instrument tick",0,MAX_TICKS)
        self.maximum_error = max(self.maximum_error,error)
        self.used[tick]=mapped
        return mapped


def _tempo(document: MidiDocument, mapping: _TickMap) -> tuple[TempoMap, tuple[tuple[int,int], ...]]:
    try:
        original = _tempo_map(document)
    except GenerationError as exc:
        raise SequenceError(str(exc)) from exc
    mapped = {}
    for tick, us in original:
        if tick >= document.end:
            continue
        position = mapping.convert(tick)
        bpm = _round_frame(Fraction(60_000_000_000,us))
        _integer(bpm,"imported milli-BPM",20_000,400_000)
        if position in mapped and mapped[position] != bpm:
            raise SequenceError("different MIDI tempos collapse onto one target tick")
        mapped[position]=bpm
    if not mapped:
        raise SequenceError("MIDI score must have a positive duration")
    points = tuple(TempoPoint(tick,bpm) for tick,bpm in sorted(mapped.items()))
    return TempoMap(mapping.target_ppq,points),original


def _timing_drift(document: MidiDocument, mapping: _TickMap, tempo: TempoMap,
                  original: tuple[tuple[int,int], ...]) -> Fraction:
    # Evaluate exact rational time at every used source tick and at original
    # tempo boundaries, rather than checking only the final file duration.
    from bisect import bisect_right
    source_ticks = [row[0] for row in original]
    source_origins = [Fraction(0)]
    for (tick,us),(next_tick,_) in zip(original,original[1:]):
        source_origins.append(source_origins[-1]+Fraction((next_tick-tick)*us,document.ppq))
    target_ticks=[point.tick for point in tempo.points]
    target_slopes=[Fraction(60_000_000_000,point.milli_bpm*tempo.ppq) for point in tempo.points]
    target_origins=[Fraction(0)]
    for i in range(1,len(target_ticks)):
        target_origins.append(target_origins[-1]+(target_ticks[i]-target_ticks[i-1])*target_slopes[i-1])
    maximum=Fraction(0)
    for source_tick,target_tick in mapping.used.items():
        a=bisect_right(source_ticks,source_tick)-1
        b=bisect_right(target_ticks,target_tick)-1
        source_time=source_origins[a]+Fraction((source_tick-source_ticks[a])*original[a][1],document.ppq)
        target_time=target_origins[b]+(target_tick-target_ticks[b])*target_slopes[b]
        maximum=max(maximum,abs(source_time-target_time))
    return maximum


class _ControllerState:
    """Track MIDI channel state and emit only supported final lane changes."""
    def __init__(self, target_bend_range: float, *, allow_unsupported: bool):
        self.target_bend_range=target_bend_range
        self.allow_unsupported=allow_unsupported
        self.volume=127
        self.expression=127
        self.pan=64
        self.sustain=False
        self.bend=8192
        self.range_msb=2
        self.range_lsb=0
        self.rpn=(127,127)
        self.unsupported: dict[str,int]={}
        self.changes=0
        self.maximum_bend=0.
        self.values: dict[str,dict[int,float]]={}

    @property
    def source_range(self) -> int:
        return self.range_msb*100+self.range_lsb

    def _reject_or_note(self, key: str) -> None:
        if not self.allow_unsupported:
            raise SequenceError(f"unsupported MIDI event requires explicit loss permission: {key}")
        self.unsupported[key]=self.unsupported.get(key,0)+1

    @staticmethod
    def _signed(value: int, center: int) -> float:
        return (value-center)/(center if value<center else center-1)

    def _pitch(self) -> float:
        cents=self._signed(self.bend,8192)*self.source_range
        self.maximum_bend=max(self.maximum_bend,abs(cents))
        if not self.target_bend_range:
            if cents:
                raise SequenceError("MIDI pitch bend exceeds zero-range target program")
            return 0.
        value=cents/self.target_bend_range
        if not -1<=value<=1:
            raise SequenceError("MIDI pitch bend exceeds target sample program range")
        return value

    def _state(self) -> dict[str,float]:
        return {"expression":self.volume*self.expression/(127.*127.), "pan":self._signed(self.pan,64),
                "sustain":float(self.sustain),"bend":self._pitch()}

    def process(self, events: tuple, source_channel: int, mapping: _TickMap,
                part: str) -> tuple[PerformanceLane, ...]:
        # Same-tick events retain wire order, but only the final channel
        # state is observed by the sample clock. Temporary RPN MSB/LSB
        # intermediate values must not create an artificial pitch failure.
        groups: dict[int,list]={}
        for event in events:
            if event.channel == source_channel:
                groups.setdefault(event.tick,[]).append(event)
        previous=dict(CONTROL_DEFAULTS)
        for source_tick, rows in sorted(groups.items()):
            touched=False
            for event in rows:
                if event.kind in (0x80,0x90,0xc0):
                    continue
                if event.kind==0xe0:
                    self.bend=event.data[0]|(event.data[1]<<7);touched=True
                    continue
                if event.kind!=0xb0:
                    self._reject_or_note(f"status-0x{event.kind:02x}")
                    continue
                cc,value=event.data
                if cc==7: self.volume=value;touched=True
                elif cc==11: self.expression=value;touched=True
                elif cc==10: self.pan=value;touched=True
                elif cc==64: self.sustain=value>=64;touched=True
                elif cc==101: self.rpn=(value,self.rpn[1])
                elif cc==100: self.rpn=(self.rpn[0],value)
                elif cc in (6,38) and self.rpn==(0,0):
                    if cc==6: self.range_msb=value
                    else:
                        if value>99: raise SequenceError("MIDI pitch-range cents must be below 100")
                        self.range_lsb=value
                    self.changes+=1;touched=True
                else:
                    self._reject_or_note(f"cc-{cc}")
            if touched:
                tick=mapping.convert(source_tick)
                state=self._state()
                for name,value in state.items():
                    if value==previous[name]:
                        continue
                    points=self.values.setdefault(name,{})
                    if tick in points and points[tick]!=value:
                        raise SequenceError("distinct MIDI controller states collapse onto one target tick")
                    points[tick]=value
                previous=state
        return tuple(PerformanceLane(part,name,tuple(PerformancePoint(tick,value) for tick,value in sorted(points.items())))
                     for name,points in sorted(self.values.items()) if points)


def import_instrument_midi(data: bytes, bank: InstrumentBank, options: MidiImportOptions, *,
                           expected_sha256: str | None = None) -> MidiImportResult:
    if type(bank) is not InstrumentBank or type(options) is not MidiImportOptions:
        raise SequenceError("expected sample bank and MIDI import options")
    if expected_sha256 is not None:
        _sha(expected_sha256)
        if type(data) is not bytes or sha256(data).hexdigest()!=expected_sha256:
            raise AudioIntegrityError("MIDI source checksum mismatch")
    try:
        document=decode_midi(data)
    except GenerationError as exc:
        raise SequenceError(str(exc)) from exc
    if document.end<1:
        raise SequenceError("MIDI document must have positive duration")
    tickmap=_TickMap(document.ppq,options)
    length=tickmap.convert(document.end)
    tempo,original=_tempo(document,tickmap)
    program_map={program.name:program for program in bank.programs}
    bindings={row.source:row for row in options.bindings}
    tracks={track.index:track for track in document.tracks}
    if any(binding.track not in tracks or binding.program not in program_map for binding in options.bindings):
        raise SequenceError("MIDI import binding references unknown track or sample program")
    active_sources={(track.index,event.channel) for track in document.tracks for event in track.channels}
    if set(bindings)-active_sources:
        raise SequenceError("MIDI import binding refers to absent source channel")
    owners: dict[int,set[int]]={}
    for track,channel in active_sources:
        owners.setdefault(channel,set()).add(track)
    if options.channel_scope=="global" and any(len(value)>1 for value in owners.values()):
        raise SequenceError("MIDI channel state spans multiple tracks; explicit track-scope policy required")
    omitted=[]
    for track,channel in sorted(active_sources-set(bindings)):
        count=sum(note.channel==channel for note in tracks[track].notes)
        if not options.allow_unmapped_channels:
            raise SequenceError("MIDI channel missing explicit sample-program binding")
        omitted.append((track,channel,count))
    sysex=sum(track.sysex_count for track in document.tracks)
    if sysex and not options.allow_unsupported:
        raise SequenceError("MIDI SysEx requires explicit unsupported-event loss permission")
    meta: dict[int,int]={}
    for track in document.tracks:
        for event in track.meta:
            if event.kind not in (0x2f,0x51):
                meta[event.kind]=meta.get(event.kind,0)+1
    notes=[];parts=[];lanes=[];reports=[]
    for binding in sorted(options.bindings,key=lambda row:row.part):
        track=tracks[binding.track]
        source_notes=[note for note in track.notes if note.channel==binding.channel]
        if len(notes)+len(source_notes)>MAX_INSTRUMENT_NOTES:
            raise AudioLimitError("MIDI imported note count exceeds sample score budget")
        programs=tuple(sorted({note.program for note in source_notes}))
        if len(programs)>1 or (binding.expected_midi_program is not None and any(p!=binding.expected_midi_program for p in programs)):
            raise SequenceError("MIDI source program changes or expected program mismatch cannot map to fixed sample part")
        parts.append(InstrumentPart(binding.part,binding.program,binding.gain,binding.pan,binding.transpose))
        for index,note in enumerate(source_notes):
            start,stop=tickmap.convert(note.start),tickmap.convert(note.stop)
            if start>=stop:
                raise SequenceError("MIDI imported note collapses at target PPQ")
            name=f"midi-{binding.track}-{binding.channel}-{index}"
            notes.append(InstrumentNote(name,binding.part,start,stop,note.pitch,note.velocity))
        state=_ControllerState(program_map[binding.program].bend_range_cents,allow_unsupported=options.allow_unsupported)
        imported=state.process(track.channels,binding.channel,tickmap,binding.part)
        lanes.extend(imported)
        if len(lanes)>MAX_CONTROL_LANES or sum(len(lane.points) for lane in lanes)>MAX_CONTROL_POINTS:
            raise AudioLimitError("MIDI imported controller geometry exceeds sample score budget")
        reports.append(MidiImportPartReport(binding.track,binding.channel,binding.part,binding.program,programs,
            len(source_notes),sum(len(lane.points) for lane in imported),tuple(sorted(state.unsupported.items())),
            state.changes,state.source_range,state.target_bend_range,state.maximum_bend))
    drift=_timing_drift(document,tickmap,tempo,original)
    if drift>Fraction(str(options.max_timing_drift_us)):
        raise SequenceError("MIDI imported timing exceeds explicit drift tolerance")
    score=InstrumentScore(tempo,length,tuple(parts),tuple(sorted(notes,key=lambda note:(note.start_tick,note.name))),
                          tuple(lanes),options.tail_frames,options.seed)
    project=InstrumentProject(bank,score,options.render)
    return MidiImportResult(project,document.source_sha256,document.format,document.ppq,document.end,
        float(tickmap.maximum_error),float(drift),tuple(reports),tuple(omitted),sysex,tuple(sorted(meta.items())),options.channel_scope)
