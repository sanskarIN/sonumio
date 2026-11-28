"""Deterministic offline MIDI playback packets and bounded loop scheduling.

This planner never opens a MIDI port or produces sound. It converts a
source-verified Standard MIDI File to channel-message packets with exact
rational tempo timing, optional safe controller chase, and explicit note-off
handling at clip boundaries. Loops are repeatable fixed sample-clock blocks,
not cumulative wall-clock floating-point waits.

A MIDI file is an ambiguous physical event stream when several format-1
tracks write the same channel at the same absolute timestamp. This planner
uses reproducible tick/track/file ordering and records that limitation; it
does not promise exact behavior from third-party hardware or sound banks.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import asdict, dataclass
from fractions import Fraction

from .contracts import MAX_EVENTS, MAX_TICK, MidiLimitError, MidiWorkstationError, integer
from .midi_seek import MidiSeekOptions, inspect_midi_seek
from .model import MidiEvent, MidiSnapshot
from .tempo import TempoMap

PROTOCOL = "sonumio-midi-exact-offline-transport-v1"
MAX_DURATION_SECONDS = 600
MAX_SCHEDULE_EVENTS = 90_000
MAX_LOOP_REPEATS = 64


@dataclass(frozen=True, slots=True)
class TransportClip:
    start_tick: int
    stop_tick: int
    sample_rate: int = 24_000
    selected_track: int | None = None
    include_state_chase: bool = True
    include_channel_controls: bool = True
    skip_channel_modes: bool = True
    drop_unmatched_note_offs: bool = True
    flush_unreleased_notes: bool = True
    maximum_packets: int = MAX_SCHEDULE_EVENTS

    def __post_init__(self):
        integer(self.start_tick, "transport clip start", 0, MAX_TICK)
        integer(self.stop_tick, "transport clip stop", 0, MAX_TICK)
        if self.start_tick >= self.stop_tick:
            raise MidiWorkstationError("MIDI transport clip must have positive duration")
        integer(self.sample_rate, "transport audio frame rate", 8000, 192000)
        if self.selected_track is not None:
            integer(self.selected_track, "transport selected MIDI track", 0, 63)
        integer(self.maximum_packets, "transport packet limit", 1, MAX_SCHEDULE_EVENTS)
        for flag in ("include_state_chase", "include_channel_controls",
                     "skip_channel_modes", "drop_unmatched_note_offs",
                     "flush_unreleased_notes"):
            if type(getattr(self, flag)) is not bool:
                raise MidiWorkstationError(flag + " must be boolean")


@dataclass(frozen=True, slots=True)
class PlaybackPacket:
    frame: int
    midi_tick: int
    source_track: int | None
    status: int
    data: bytes
    provenance: str = "source"

    def __post_init__(self):
        integer(self.frame, "scheduled audio frame", 0, MAX_DURATION_SECONDS * 192000)
        integer(self.midi_tick, "scheduled MIDI tick", 0, MAX_TICK)
        if self.source_track is not None:
            integer(self.source_track, "scheduled origin track", 0, 63)
        if type(self.data) is not bytes:
            raise MidiWorkstationError("Scheduled MIDI data must be immutable bytes")
        if self.provenance not in ("source", "chase", "boundary_note_off"):
            raise MidiWorkstationError("Unknown scheduled MIDI packet provenance")
        MidiEvent(self.midi_tick, self.status, self.data)
        if not 0x80 <= self.status <= 0xEF:
            raise MidiWorkstationError("Transport sends only MIDI channel messages")

    def to_json_obj(self) -> dict:
        return {"frame": self.frame, "midi_tick": self.midi_tick,
                "source_track": self.source_track, "status": self.status,
                "data_hex": self.data.hex(), "provenance": self.provenance}


@dataclass(frozen=True, slots=True)
class TransportReceipt:
    source_sha256: str
    start_tick: int
    stop_tick: int
    sample_rate: int
    output_frames: int
    original_channel_messages: int
    chase_messages: int
    scheduled_messages: int
    skipped_sysex: int
    skipped_system_metadata: int
    skipped_channel_modes: int
    dropped_unmatched_note_offs: int
    synthetic_boundary_note_offs: int
    live_note_envelopes_chased: bool
    deterministic_track_order: bool
    protocol: str = PROTOCOL

    def as_dict(self) -> dict:
        return {**asdict(self), "audio_rendered": False,
                "external_midi_port_accessed": False,
                "model_inference": False,
                "original_source_mutated": False,
                "third_party_hardware_fidelity_guaranteed": False}


@dataclass(frozen=True, slots=True)
class PlaybackSchedule:
    packets: tuple[PlaybackPacket, ...]
    output_frames: int
    sample_rate: int
    receipt: TransportReceipt

    def __post_init__(self):
        if type(self.packets) is not tuple or any(not isinstance(p, PlaybackPacket)
                                                for p in self.packets):
            raise MidiWorkstationError("Invalid immutable transport packet tuple")
        integer(self.output_frames, "scheduled duration frames", 1, MAX_DURATION_SECONDS * 192000)
        integer(self.sample_rate, "scheduled rate", 8000, 192000)
        if any(p.frame > self.output_frames for p in self.packets):
            raise MidiWorkstationError("Scheduled event exceeds clip duration")
        if any(self.packets[i].frame > self.packets[i + 1].frame
               for i in range(len(self.packets) - 1)):
            raise MidiWorkstationError("Playback packet frames are non-monotonic")

    def to_json_obj(self) -> dict:
        return {"receipt": self.receipt.as_dict(),
                "packets": [p.to_json_obj() for p in self.packets]}


class _TickClock:
    """Cached exact tempo segments; no repeated O(N) tempo reconstruction."""

    def __init__(self, midi, track):
        self.map = TempoMap.from_midi(midi, track=track)
        self.division = midi.division
        self.segments = self.map.segments
        self.starts = tuple(segment.start_tick for segment in self.segments)

    def microseconds(self, tick: int) -> Fraction:
        if self.division.smpte:
            return Fraction(tick * 1_000_000, 1) / self.division.ticks_per_second
        i = bisect_right(self.starts, tick) - 1
        segment = self.segments[i]
        return (segment.start_microseconds +
                Fraction((tick - segment.start_tick)
                         * segment.microseconds_per_quarter, self.division.ppqn))

    def frame(self, tick: int, start_us: Fraction, rate: int) -> int:
        exact = (self.microseconds(tick) - start_us) * rate / 1_000_000
        if exact < 0:
            raise MidiWorkstationError("Frame conversion precedes clip start")
        # Half-up integer rounding, no banker's rounding or float drift.
        return (2 * exact.numerator + exact.denominator) // (2 * exact.denominator)


def _scan_selected(snapshot: MidiSnapshot, plan: TransportClip):
    midi = snapshot.midi
    if plan.selected_track is not None:
        if plan.selected_track >= len(midi.tracks):
            raise MidiWorkstationError("Transport selected missing MIDI track")
        selected = (plan.selected_track,)
    elif midi.format == 2:
        raise MidiWorkstationError("Format-2 MIDI transport requires explicit sequence track")
    else:
        selected = tuple(range(len(midi.tracks)))
    if plan.stop_tick > max(midi.tracks[i].end for i in selected):
        raise MidiWorkstationError("Transport clip stop exceeds selected source end")
    events = []
    for index in selected:
        for order, event in enumerate(midi.tracks[index].events):
            if plan.start_tick <= event.tick < plan.stop_tick:
                events.append((event.tick, index, order, event))
            if event.tick >= plan.stop_tick:
                break
    events.sort(key=lambda item: (item[0], item[1], item[2]))
    return selected, events


def schedule_midi(snapshot: MidiSnapshot, plan: TransportClip) -> PlaybackSchedule:
    if not isinstance(snapshot, MidiSnapshot) or not isinstance(plan, TransportClip):
        raise MidiWorkstationError("Expected verified MIDI snapshot and transport clip")
    selected, ordered = _scan_selected(snapshot, plan)
    clock = _TickClock(snapshot.midi,
                       selected[0] if snapshot.midi.format == 2 else None)
    start = clock.microseconds(plan.start_tick)
    elapsed = clock.microseconds(plan.stop_tick) - start
    if elapsed <= 0 or elapsed > MAX_DURATION_SECONDS * 1_000_000:
        raise MidiLimitError("Transport clip exceeds bounded real-time duration")
    frames = clock.frame(plan.stop_tick, start, plan.sample_rate)
    if frames <= 0 or frames > MAX_DURATION_SECONDS * 192000:
        raise MidiLimitError("Transport clip has invalid output frame count")
    packets = []
    chase_count = 0
    if plan.include_state_chase and plan.start_tick > 0:
        chase = inspect_midi_seek(snapshot,
                 MidiSeekOptions(plan.start_tick, track=plan.selected_track,
                                 include_cc=plan.include_channel_controls))
        for event in chase.chase_events:
            packets.append(PlaybackPacket(0, plan.start_tick, None,
                                          event.status, event.data, "chase"))
        chase_count = len(chase.chase_events)
    open_notes: dict[tuple[int, int], int] = defaultdict(int)
    sys_ex = 0
    meta = 0
    modes = 0
    orphan = 0
    source_count = 0
    for tick, track_idx, _, event in ordered:
        if event.is_sysex:
            sys_ex += 1
            continue
        if not event.is_channel:
            meta += 1
            continue
        kind = event.kind
        if kind == 0xB and event.data[0] >= 120 and plan.skip_channel_modes:
            modes += 1
            continue
        if not plan.include_channel_controls and kind not in (0x8, 0x9):
            continue
        key = (event.channel_number, event.data[0]) if kind in (0x8, 0x9) else None
        if event.is_note_on:
            open_notes[key] += 1
        elif event.is_note_off:
            if open_notes[key] <= 0:
                if plan.drop_unmatched_note_offs:
                    orphan += 1
                    continue
            else:
                open_notes[key] -= 1
        frame = clock.frame(tick, start, plan.sample_rate)
        packets.append(PlaybackPacket(frame, tick, track_idx,
                                      event.status, event.data, "source"))
        source_count += 1
        if len(packets) > plan.maximum_packets:
            raise MidiLimitError("Transport packet count exceeded before finishing source")
    synthetic = 0
    if plan.flush_unreleased_notes:
        # Flush every still-held note before a loop boundary. This is a MIDI
        # note-off, not an invented note-on or a channel-wide all-notes-off.
        for (channel, pitch), count in sorted(open_notes.items()):
            for _ in range(count):
                packets.append(PlaybackPacket(frames, plan.stop_tick, None,
                                              0x80 | channel, bytes((pitch, 0)),
                                              "boundary_note_off"))
                synthetic += 1
                if len(packets) > plan.maximum_packets:
                    raise MidiLimitError("Transport boundary flush exceeds packet budget")
    if len(packets) > plan.maximum_packets:
        raise MidiLimitError("Transport packet count exceeds declared budget")
    receipt = TransportReceipt(
        snapshot.sha256, plan.start_tick, plan.stop_tick,
        plan.sample_rate, frames, source_count, chase_count,
        len(packets), sys_ex, meta, modes, orphan, synthetic,
        False, True,
    )
    return PlaybackSchedule(tuple(packets), frames, plan.sample_rate, receipt)


def repeat_schedule(schedule: PlaybackSchedule, repeats: int,
                    *, maximum_packets: int = MAX_SCHEDULE_EVENTS
                    ) -> PlaybackSchedule:
    """Repeat an already bounded packet timeline with no cumulative drift."""
    if not isinstance(schedule, PlaybackSchedule):
        raise MidiWorkstationError("Expected PlaybackSchedule")
    integer(repeats, "transport loop repeats", 1, MAX_LOOP_REPEATS)
    integer(maximum_packets, "loop maximum packets", 1, MAX_SCHEDULE_EVENTS)
    if len(schedule.packets) * repeats > maximum_packets:
        raise MidiLimitError("Transport repeat packet budget exceeded")
    duration = schedule.output_frames * repeats
    if duration > MAX_DURATION_SECONDS * 192000:
        raise MidiLimitError("Transport repeated timeline exceeds duration budget")
    result = []
    for index in range(repeats):
        base = index * schedule.output_frames
        for packet in schedule.packets:
            result.append(PlaybackPacket(
                base + packet.frame, packet.midi_tick, packet.source_track,
                packet.status, packet.data, packet.provenance,
            ))
    # For equal boundary frames, original end-of-loop note-off and the next
    # loop's chase occur in that stable order, before its note-on.
    report = TransportReceipt(
        schedule.receipt.source_sha256,
        schedule.receipt.start_tick, schedule.receipt.stop_tick,
        schedule.sample_rate, duration,
        schedule.receipt.original_channel_messages * repeats,
        schedule.receipt.chase_messages * repeats, len(result),
        schedule.receipt.skipped_sysex * repeats,
        schedule.receipt.skipped_system_metadata * repeats,
        schedule.receipt.skipped_channel_modes * repeats,
        schedule.receipt.dropped_unmatched_note_offs * repeats,
        schedule.receipt.synthetic_boundary_note_offs * repeats,
        False, True,
    )
    return PlaybackSchedule(tuple(result), duration, schedule.sample_rate, report)
