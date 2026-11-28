"""Read-only MIDI controller chase and note-state audit at an exact seek tick.

A transport restart cannot safely replay old note-on messages: that would
change their envelope timing, may create stuck notes, and would not reconstruct
external synth patches or sample state. This module therefore deliberately
reports held and pedal-sustained keys but emits only explicitly observed safe
channel-state messages for an optional transport restart.

No MIDI output is sent to a device. The returned chase tuple is a *proposal*
for a caller's trusted playback engine; bank/program changes and pitch bend
are explicit, while RPN/NRPN, SysEx, channel-mode controls and polyphonic
pressure are excluded from restoration. Device state is not assumed pristine.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from fractions import Fraction

from .automation_lanes import _RESERVED_CC
from .contracts import MAX_EVENTS, MAX_TICK, MidiFormatError, MidiLimitError, MidiWorkstationError, integer
from .model import MidiEvent, MidiFile, MidiSnapshot
from .tempo import TempoMap

PROTOCOL = "sonumio-midi-safe-seek-audit-v1"
MAX_CHASE_MESSAGES = 2048
MAX_HELD_NOTES = 4096


@dataclass(frozen=True, slots=True)
class MidiSeekOptions:
    tick: int
    track: int | None = None
    include_bank_program: bool = True
    include_cc: bool = True
    include_pitch_bend: bool = True
    include_channel_pressure: bool = True
    report_held_notes: bool = True

    def __post_init__(self) -> None:
        integer(self.tick, "MIDI seek tick", 0, MAX_TICK)
        if self.track is not None:
            integer(self.track, "selected MIDI sequence track", 0, 63)
        for name in ("include_bank_program", "include_cc", "include_pitch_bend",
                     "include_channel_pressure", "report_held_notes"):
            if type(getattr(self, name)) is not bool:
                raise MidiWorkstationError(name + " must be boolean")


@dataclass(frozen=True, slots=True)
class HeldKey:
    source_track: int
    channel: int
    pitch: int
    velocity: int
    start_tick: int
    key_released: bool
    key_release_tick: int | None

    def __post_init__(self) -> None:
        integer(self.source_track, "held-note original track", 0, 63)
        integer(self.channel, "held-note MIDI channel", 0, 15)
        integer(self.pitch, "held-note pitch", 0, 127)
        integer(self.velocity, "held-note velocity", 1, 127)
        integer(self.start_tick, "held-note start", 0, MAX_TICK)
        if type(self.key_released) is not bool:
            raise MidiWorkstationError("Held note released state must be boolean")
        if self.key_release_tick is not None:
            integer(self.key_release_tick, "held-note release", 0, MAX_TICK)


@dataclass(frozen=True, slots=True)
class MidiSeekReport:
    source_sha256: str
    seek_tick: int
    seek_microseconds_numerator: int
    seek_microseconds_denominator: int
    midi_format: int
    considered_tracks: tuple[int, ...]
    scanned_events: int
    emitted_controller_messages: int
    active_keys: int
    sustained_keys: int
    controller_modes_not_restored: int
    opaque_sysex_not_executed: int
    unknown_poly_pressure_not_restored: int
    stateful_parameter_messages_not_restored: int
    channel_mode_events_seen: int
    original_note_ons_replayed: bool
    protocol: str = PROTOCOL

    def as_dict(self) -> dict:
        return {**asdict(self), "model_inference": False,
                "original_source_mutated": False,
                "device_state_reconstructed_exactly": False,
                "active_note_envelopes_reconstructed": False,
                "remote_publication": False}


@dataclass(frozen=True, slots=True)
class MidiSeekResult:
    chase_events: tuple[MidiEvent, ...]
    held_notes: tuple[HeldKey, ...]
    report: MidiSeekReport

    def __post_init__(self) -> None:
        if type(self.chase_events) is not tuple or type(self.held_notes) is not tuple:
            raise MidiWorkstationError("Seek audit requires immutable event/note tuples")
        if any(not isinstance(x, MidiEvent) for x in self.chase_events):
            raise MidiWorkstationError("Seek chase event is not MIDI typed")
        if any(not isinstance(x, HeldKey) for x in self.held_notes):
            raise MidiWorkstationError("Seek audit held note is not typed")
        if not isinstance(self.report, MidiSeekReport):
            raise MidiWorkstationError("Seek report is not typed")

    def as_dict(self) -> dict:
        return {
            "report": self.report.as_dict(),
            "chase_events": [{"tick": e.tick, "status": e.status,
                              "data_hex": e.data.hex()} for e in self.chase_events],
            "held_notes": [asdict(note) for note in self.held_notes],
        }


def _source_tracks(midi: MidiFile, options: MidiSeekOptions) -> tuple[int, ...]:
    if options.track is not None:
        if options.track >= len(midi.tracks):
            raise MidiWorkstationError("MIDI seek track index outside source")
        return (options.track,)
    if midi.format == 2:
        raise MidiWorkstationError("MIDI format-2 seek requires one explicit sequence")
    return tuple(range(len(midi.tracks)))


def _events_before(midi: MidiFile, indices: tuple[int, ...], tick: int):
    """Stable cross-track order at identical MIDI ticks.

    Status messages within each MIDI track preserve file order; when events in
    different tracks share a timestamp, ascending track number is the
    canonical but necessarily artificial merge order. Clients must not claim
    this is a perfect physical stream reconstructed from format-1 MIDI.
    """
    events = []
    for track_index in indices:
        for order, event in enumerate(midi.tracks[track_index].events):
            if event.tick >= tick:
                break
            events.append((event.tick, track_index, order, event))
    if len(events) > MAX_EVENTS:
        raise MidiLimitError("MIDI seek scan event count exceeds budget")
    events.sort(key=lambda item: (item[0], item[1], item[2]))
    return events


def inspect_midi_seek(snapshot: MidiSnapshot,
                      options: MidiSeekOptions) -> MidiSeekResult:
    if not isinstance(snapshot, MidiSnapshot) or not isinstance(options, MidiSeekOptions):
        raise MidiWorkstationError("Expected verified MIDI snapshot and seek settings")
    midi = snapshot.midi
    selected = _source_tracks(midi, options)
    if options.tick > max(midi.tracks[i].end for i in selected):
        raise MidiWorkstationError("Seek tick exceeds selected MIDI track end")
    tempo = TempoMap.from_midi(midi, track=selected[0] if midi.format == 2 else None)
    time_us = tempo.tick_to_microseconds(options.tick)

    # Tuple sorting above lets an otherwise parallel SMF be interpreted as
    # one deterministic state history. A device may interpret it differently.
    controls: dict[tuple[int, int], int] = {}
    programs: dict[int, int] = {}
    bends: dict[int, tuple[int, int]] = {}
    channel_pressure: dict[int, int] = {}
    sustaining: dict[int, bool] = defaultdict(bool)
    active: dict[tuple[int, int], deque[HeldKey]] = defaultdict(deque)
    parked: dict[int, list[HeldKey]] = defaultdict(list)
    ignored = 0
    sysex = 0
    poly_pressure = 0
    stateful = 0
    channel_modes = 0
    scans = _events_before(midi, selected, options.tick)

    for tick, track_idx, _, event in scans:
        if event.is_sysex:
            sysex += 1
            continue
        if not event.is_channel:
            continue
        ch = event.channel_number
        kind = event.kind
        if event.is_note_on:
            key = (ch, event.data[0])
            if sum(len(items) for items in active.values()) + sum(len(items) for items in parked.values()) >= MAX_HELD_NOTES:
                raise MidiLimitError("Seek active-note audit exceeds key budget")
            active[key].append(HeldKey(track_idx, ch, event.data[0],
                                       event.data[1], tick, False, None))
        elif event.is_note_off:
            key = (ch, event.data[0])
            if active[key]:
                old = active[key].popleft()
                if sustaining[ch]:
                    parked[ch].append(HeldKey(old.source_track, old.channel,
                                              old.pitch, old.velocity, old.start_tick,
                                              True, tick))
        elif kind == 0xB:
            cc, value = event.data
            if cc >= 120:
                channel_modes += 1
                ignored += 1
                if cc in (120, 123):
                    for key in tuple(active):
                        if key[0] == ch:
                            active[key].clear()
                    parked[ch].clear()
                elif cc == 121:
                    # Reset controllers to unspecified default. Do not invent
                    # exact device defaults or resurrect prior sustain values.
                    for key in tuple(controls):
                        if key[0] == ch and key[1] not in (0, 32):
                            del controls[key]
                    sustaining[ch] = False
                    parked[ch].clear()
                continue
            if cc in _RESERVED_CC and cc not in (0, 32):
                stateful += 1
                ignored += 1
                continue
            controls[ch, cc] = value
            if cc == 64:
                sustain = value >= 64
                if sustaining[ch] and not sustain:
                    parked[ch].clear()
                sustaining[ch] = sustain
        elif kind == 0xC:
            programs[ch] = event.data[0]
        elif kind == 0xD:
            channel_pressure[ch] = event.data[0]
        elif kind == 0xE:
            bends[ch] = event.data[0], event.data[1]
        elif kind == 0xA:
            # Per-key pressure is meaningless after a seek if the active key
            # envelope was deliberately not restarted.
            poly_pressure += 1
            ignored += 1

    chase = []
    channels = sorted({ch for ch, _ in controls} | set(programs) | set(bends) | set(channel_pressure))
    for ch in channels:
        if options.include_bank_program:
            for cc in (0, 32):
                if (ch, cc) in controls:
                    chase.append(MidiEvent.channel(options.tick, 0xB, ch, cc, controls[ch, cc]))
            if ch in programs:
                chase.append(MidiEvent.channel(options.tick, 0xC, ch, programs[ch]))
        if options.include_cc:
            for _, cc in sorted(key for key in controls if key[0] == ch and key[1] not in (0, 32)):
                chase.append(MidiEvent.channel(options.tick, 0xB, ch, cc, controls[ch, cc]))
        if options.include_pitch_bend and ch in bends:
            chase.append(MidiEvent.channel(options.tick, 0xE, ch, *bends[ch]))
        if options.include_channel_pressure and ch in channel_pressure:
            chase.append(MidiEvent.channel(options.tick, 0xD, ch, channel_pressure[ch]))
    if len(chase) > MAX_CHASE_MESSAGES:
        raise MidiLimitError("MIDI seek chase exceeds controller message budget")
    held = tuple(sorted((note for notes in active.values() for note in notes),
                        key=lambda note: (note.channel, note.pitch, note.start_tick, note.source_track)))
    sustained = tuple(sorted((note for notes in parked.values() for note in notes),
                             key=lambda note: (note.channel, note.pitch, note.start_tick, note.source_track)))
    all_notes = held + sustained if options.report_held_notes else ()
    report = MidiSeekReport(snapshot.sha256, options.tick,
                            time_us.numerator, time_us.denominator,
                            midi.format, selected, len(scans), len(chase),
                            len(held), len(sustained), ignored, sysex,
                            poly_pressure, stateful, channel_modes, False)
    return MidiSeekResult(tuple(chase), tuple(all_notes), report)
