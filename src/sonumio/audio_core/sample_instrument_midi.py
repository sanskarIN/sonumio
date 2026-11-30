"""Standard MIDI File export for a portable pitched instrument performance.

The old arrangement MIDI exporter has its own fixed score convention. This
adapter exports the instrument score's actual PPQ, tempo map, parts, notes,
and supported channel controls. It exports no sample data or synthesizer
patch bytes. Every representational loss is explicit in the returned ledger.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
from hashlib import sha256
import struct

from ..midi_wire import MAX_MIDI_BYTES, MAX_MIDI_TICK, vlq
from .errors import AudioLimitError
from .sample_instrument_io import InstrumentProject
from .sample_instrument_model import CONTROL_DEFAULTS
from .sample_sequence import MAX_TICKS, SequenceError, _integer, _label, _number, _round_frame, _tuple

MAX_MIDI_MESSAGES = 32768
MAX_MIDI_TRACKS = 16


@dataclass(frozen=True, slots=True)
class MidiPartBinding:
    part: str
    channel: int
    program: int = 0
    bank_msb: int | None = None
    bank_lsb: int | None = None

    def __post_init__(self) -> None:
        _label(self.part, "MIDI part")
        _integer(self.channel, "MIDI channel", 0, 15)
        _integer(self.program, "MIDI program", 0, 127)
        if (self.bank_msb is None) != (self.bank_lsb is None):
            raise SequenceError("MIDI bank select requires both MSB and LSB")
        if self.bank_msb is not None:
            _integer(self.bank_msb, "MIDI bank MSB", 0, 127)
            _integer(self.bank_lsb, "MIDI bank LSB", 0, 127)


@dataclass(frozen=True, slots=True)
class MidiMeter:
    tick: int
    numerator: int
    denominator: int
    clocks_per_click: int = 24

    def __post_init__(self) -> None:
        _integer(self.tick, "meter tick", 0, MAX_TICKS - 1)
        _integer(self.numerator, "meter numerator", 1, 255)
        if type(self.denominator) is not int or self.denominator not in (1, 2, 4, 8, 16, 32, 64, 128):
            raise SequenceError("MIDI meter denominator must be a power of two through 128")
        _integer(self.clocks_per_click, "MIDI clocks per metronome click", 1, 255)


@dataclass(frozen=True, slots=True)
class InstrumentMidiOptions:
    bindings: tuple[MidiPartBinding, ...]
    meters: tuple[MidiMeter, ...] = ()
    allow_note_attribute_loss: bool = False
    probability: str = "reject"
    max_tempo_drift_us: int = 1000

    def __post_init__(self) -> None:
        _tuple(self.bindings, MidiPartBinding, "MIDI part bindings", 1, MAX_MIDI_TRACKS)
        if len({row.part for row in self.bindings}) != len(self.bindings) or len({row.channel for row in self.bindings}) != len(self.bindings):
            raise SequenceError("MIDI parts and channels must each be unique")
        _tuple(self.meters, MidiMeter, "MIDI meters", 0, 256)
        if self.meters and (self.meters[0].tick != 0 or any(a.tick >= b.tick for a,b in zip(self.meters,self.meters[1:]))):
            raise SequenceError("explicit MIDI meter map must start at zero and increase")
        if type(self.allow_note_attribute_loss) is not bool:
            raise SequenceError("MIDI attribute loss option must be Boolean")
        if self.probability not in ("reject", "include-all", "resolve"):
            raise SequenceError("unknown MIDI note probability policy")
        _integer(self.max_tempo_drift_us, "maximum MIDI tempo drift microseconds", 0, 1_000_000)


@dataclass(frozen=True, slots=True)
class MidiTempoRecord:
    tick: int
    milli_bpm: int
    microseconds_per_quarter: int
    drift_before_change_us: float


@dataclass(frozen=True, slots=True)
class MidiPartReport:
    part: str
    channel: int
    program: int
    notes: int
    muted_notes: int
    probability_skipped: int
    uncertain_notes_included: int
    note_gain_lost: int
    note_pan_lost: int
    note_curves_lost: int
    part_gain_lost: bool
    part_pan_lost: bool
    pitch_range_cents: float
    encoded_pitch_range_cents: int
    controls: int
    max_control_quantization_error: float
    max_bend_error_cents: float
    microtuning_lost: bool = False


@dataclass(frozen=True, slots=True)
class InstrumentMidiResult:
    data: bytes
    project_sha256: str
    ppq: int
    end_tick: int
    tempos: tuple[MidiTempoRecord, ...]
    parts: tuple[MidiPartReport, ...]
    endpoint_drift_us: float
    max_absolute_drift_us: float
    messages: int
    probability_policy: str

    @property
    def sha256(self) -> str:
        return sha256(self.data).hexdigest()

    def summary(self) -> dict:
        return {"protocol": "sonumio-instrument-midi-export-v1", "source_project_sha256": self.project_sha256,
            "midi_sha256": self.sha256, "bytes_written": len(self.data), "format": 1, "ppq": self.ppq,
            "end_tick": self.end_tick, "tempo_records": [asdict(row) for row in self.tempos],
            "parts": [asdict(row) for row in self.parts], "endpoint_drift_us": self.endpoint_drift_us,
            "max_absolute_drift_us": self.max_absolute_drift_us, "messages": self.messages,
            "probability_policy": self.probability_policy, "sample_timbres_preserved": False,
            "envelope_and_loop_geometry_preserved": False, "tail_frames_preserved": False,
            "master_gain_preserved": False, "audio_rendered": False, "model_inference": False}


def _vlq(value: int) -> bytes:
    return vlq(_integer(value, "MIDI variable-length integer", 0, MAX_MIDI_TICK))


def _meta(kind: int, payload: bytes) -> bytes:
    return bytes((0xff, kind)) + _vlq(len(payload)) + payload


@dataclass(frozen=True, slots=True)
class _Event:
    tick: int
    priority: int
    order: int
    payload: bytes


def _track(events: list[_Event], end_tick: int) -> bytes:
    previous = 0
    data = bytearray()
    for event in sorted(events, key=lambda row: (row.tick, row.priority, row.order)):
        if not previous <= event.tick <= end_tick:
            raise SequenceError("MIDI event outside track geometry")
        data.extend(_vlq(event.tick - previous))
        data.extend(event.payload)
        previous = event.tick
    data.extend(_vlq(end_tick - previous))
    data.extend(_meta(0x2f, b""))
    return b"MTrk" + struct.pack(">I", len(data)) + bytes(data)


def _tempo_events(project: InstrumentProject, options: InstrumentMidiOptions) -> tuple[list[_Event], tuple[MidiTempoRecord, ...], Fraction, Fraction]:
    score = project.score
    events = []
    records = []
    drift = maximum = Fraction(0)
    prior_tick = 0
    prior_delta = Fraction(0)
    for index, point in enumerate(score.tempo.points):
        drift += prior_delta * (point.tick - prior_tick) / score.tempo.ppq
        maximum = max(maximum, abs(drift))
        exact = Fraction(60_000_000_000, point.milli_bpm)
        rounded = _round_frame(exact)
        events.append(_Event(point.tick, 0, index, _meta(0x51, rounded.to_bytes(3, "big"))))
        records.append(MidiTempoRecord(point.tick, point.milli_bpm, rounded, float(drift)))
        prior_tick = point.tick
        prior_delta = rounded - exact
    drift += prior_delta * (score.length_ticks - prior_tick) / score.tempo.ppq
    maximum = max(maximum, abs(drift))
    if maximum > options.max_tempo_drift_us:
        raise SequenceError("MIDI tempo quantization exceeds explicit drift tolerance")
    for index, meter in enumerate(options.meters):
        if meter.tick >= score.length_ticks:
            raise SequenceError("MIDI meter change exceeds score length")
        payload = bytes((meter.numerator, meter.denominator.bit_length()-1, meter.clocks_per_click, 8))
        events.append(_Event(meter.tick, 1, index, _meta(0x58, payload)))
    return events, tuple(records), drift, maximum


def _cc(channel: int, control: int, value: int) -> bytes:
    return bytes((0xb0 | channel, control, value))


def _unit7(value: float) -> int:
    return min(127, max(0, int(value * 127 + .5)))


def _signed_value(value: float, center: int) -> tuple[int, float]:
    # MIDI negative and positive spans have different endpoint counts.
    scale = center if value < 0 else center - 1
    encoded = min(2*center-1, max(0, int(center + value*scale + .5)))
    decoded = (encoded-center) / (center if encoded < center else center-1)
    return encoded, decoded


def _control_event(channel: int, control: str, value: float) -> tuple[bytes, float]:
    if control == "sustain":
        return _cc(channel, 64, 127 if value else 0), 0.
    if control == "expression":
        encoded = _unit7(value)
        return _cc(channel, 11, encoded), abs(value-encoded/127.)
    if control == "pan":
        encoded, decoded = _signed_value(value, 64)
        return _cc(channel, 10, encoded), abs(value-decoded)
    if control == "bend":
        encoded, decoded = _signed_value(value, 8192)
        return bytes((0xe0 | channel, encoded & 127, encoded >> 7)), abs(value-decoded)
    raise SequenceError("unknown MIDI performance controller")


def _probability_selected(project: InstrumentProject, options: InstrumentMidiOptions) -> set[str] | None:
    if options.probability != "resolve":
        return None
    # Use the exact same probability predicate as voice compilation. Do not
    # infer decisions from the existence of voices, which could also be
    # absent due to an unmapped key or zero output gain.
    from .sample_instrument_compile import _selected
    return {note.name for note in project.score.notes if _selected(note, project.score.seed)}


def _part_events(project: InstrumentProject, binding: MidiPartBinding, options: InstrumentMidiOptions,
                 selected: set[str] | None) -> tuple[list[_Event], MidiPartReport]:
    score = project.score
    part = next(row for row in score.parts if row.name == binding.part)
    program = next(row for row in project.bank.programs if row.name == part.program)
    ch = binding.channel
    events = [_Event(0, -3, 0, _meta(3, part.name.encode("ascii")))]
    if binding.bank_msb is not None:
        events.extend((_Event(0,-2,0,_cc(ch,0,binding.bank_msb)), _Event(0,-2,1,_cc(ch,32,binding.bank_lsb))))
    events.append(_Event(0,-2,2,bytes((0xc0|ch,binding.program))))
    bend_range = int(program.bend_range_cents + .5)
    # Explicit RPN 0 sets semitones and cents on compatible MIDI receivers.
    # Null RPN immediately afterwards so later CC6 values cannot alter it.
    for index, (cc,value) in enumerate(((101,0),(100,0),(6,bend_range//100),(38,bend_range%100),(101,127),(100,127))):
        events.append(_Event(0,-1,index,_cc(ch,cc,value)))
    notes = []
    muted = skipped = uncertain = gain_loss = pan_loss = curve_loss = 0
    for note in score.notes:
        if note.part != part.name:
            continue
        if part.muted:
            muted += 1
            continue
        if note.chance_per_mille != 1000:
            if options.probability == "reject":
                raise SequenceError("MIDI export requires explicit probability policy")
            if selected is not None and note.name not in selected:
                skipped += 1
                continue
            if selected is None:
                uncertain += 1
        gain_loss += note.gain != 1.
        pan_loss += note.pan != 0.
        curve_loss += bool(note.curves)
        notes.append(note)
    part_gain_loss, part_pan_loss = bool(notes and part.gain != 1.), bool(notes and part.pan != 0.)
    microtuning_loss = bool(notes and any(program.key_tuning_cents))
    if microtuning_loss and not options.allow_note_attribute_loss:
        raise SequenceError("MIDI export requires explicit microtuning loss permission")
    if not options.allow_note_attribute_loss and (gain_loss or pan_loss or curve_loss or part_gain_loss or part_pan_loss):
        raise SequenceError("MIDI cannot encode independent note and part gain/pan or note curves without explicit loss permission")
    ends: dict[int, int] = {}
    for index, note in enumerate(sorted(notes,key=lambda row:(row.start_tick,row.key,row.stop_tick,row.name))):
        key = note.key + part.transpose
        if note.start_tick < ends.get(key,0):
            raise SequenceError("overlapping equal-pitch notes on one MIDI channel are ambiguous")
        ends[key] = note.stop_tick
        # At shared boundaries, note-off precedes note-on. Controllers are
        # applied before both so new notes see the intended channel state.
        events.append(_Event(note.start_tick, 3, index, bytes((0x90|ch,key,note.velocity))))
        events.append(_Event(note.stop_tick, 2, index, bytes((0x80|ch,key,0))))
    count = 0
    max_error = max_bend_error = 0.
    for lane in sorted(score.controls,key=lambda lane:lane.control):
        if lane.part != part.name or part.muted:
            continue
        points = [(p.tick,p.value) for p in lane.points]
        if points[0][0] > 0:
            points.insert(0,(0,CONTROL_DEFAULTS[lane.control]))
        for tick, value in points:
            payload,error = _control_event(ch,lane.control,value)
            events.append(_Event(tick,1,count,payload))
            count += 1
            max_error=max(max_error,error)
            if lane.control == "bend":
                raw = (payload[1] | (payload[2]<<7)) - 8192
                normalized = raw / (8192 if raw<0 else 8191)
                max_bend_error=max(max_bend_error,abs(normalized*bend_range-value*program.bend_range_cents))
    return events, MidiPartReport(part.name,ch,binding.program,len(notes),muted,skipped,uncertain,gain_loss,pan_loss,curve_loss,
                                  part_gain_loss,part_pan_loss,program.bend_range_cents,bend_range,count,max_error,max_bend_error,microtuning_loss)


def export_instrument_midi(project: InstrumentProject, options: InstrumentMidiOptions) -> InstrumentMidiResult:
    if type(project) is not InstrumentProject or type(options) is not InstrumentMidiOptions:
        raise SequenceError("expected instrument project and MIDI options")
    if {row.part for row in options.bindings} != {part.name for part in project.score.parts}:
        raise SequenceError("MIDI bindings must cover all score parts exactly")
    conductor, tempos, endpoint, drift = _tempo_events(project,options)
    selected = _probability_selected(project,options)
    tracks = [conductor]
    reports = []
    for binding in sorted(options.bindings,key=lambda row:row.channel):
        events,report = _part_events(project,binding,options,selected)
        tracks.append(events);reports.append(report)
    messages = sum(len(events)+1 for events in tracks)
    if messages > MAX_MIDI_MESSAGES:
        raise AudioLimitError("instrument MIDI exceeds message budget")
    header = b"MThd" + struct.pack(">IHHH",6,1,len(tracks),project.score.tempo.ppq)
    data = header + b"".join(_track(events,project.score.length_ticks) for events in tracks)
    if len(data) > MAX_MIDI_BYTES:
        raise AudioLimitError("instrument MIDI exceeds transport budget")
    return InstrumentMidiResult(data,project.sha256,project.score.tempo.ppq,project.score.length_ticks,
        tempos,tuple(reports),float(endpoint),float(drift),messages,options.probability)
