"""Bounded note-safe raw MIDI clip extraction and non-destructive paste.

Unlike score clips, MIDI regions preserve exact note-on/off velocity and a
selected set of ordinary channel controller messages. Tracks, channels and
source hashes are pinned; nothing reads an external sample, replays a SysEx
command, performs network I/O or silently changes tempo/meter metadata.

A clip can be moved to another source-verified MIDI file only with an explicit
destination track/channel and a chosen overlap policy. The timing rules are
half-open: [start, stop) for note-ons and controls, with note-offs permitted at
the exclusive end. Notes crossing the boundaries require an opt-in trim policy
that constructs new bounded on/off pairs in the clip, never truncates the
original source MIDI file.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from hashlib import sha256 as _sha256
from pathlib import Path

from .automation_lanes import _RESERVED_CC
from .automation_render import event_route, route_value
from .contracts import (
    MAX_TICK, MAX_EVENTS, MAX_EVENTS_PER_TRACK, MidiFormatError, MidiIntegrityError,
    MidiLimitError, MidiWorkstationError, assert_keys, canonical_json,
    integer, parse_json, sha256,
)
from .midi_take import _source_note_spans
from .model import MidiEvent, MidiFile, MidiSnapshot, MidiTrack
from .smf import encode_smf, parse_smf

PROTOCOL = "sonumio-source-pinned-midi-clip-v1"
MAX_CLIP_NOTES = 8192
MAX_CLIP_CONTROLS = 16384
MAX_CLIP_REPEATS = 64
MAX_CLIP_BYTES = 1024 * 1024


@dataclass(frozen=True, slots=True)
class ClipNote:
    offset: int
    duration: int
    pitch: int
    velocity: int
    release_velocity: int

    def __post_init__(self):
        integer(self.offset, "clip note offset", 0, MAX_TICK)
        integer(self.duration, "clip note duration", 1, MAX_TICK)
        if self.offset + self.duration > MAX_TICK:
            raise MidiLimitError("Clip note extends beyond maximum MIDI tick")
        integer(self.pitch, "clip note pitch", 0, 127)
        integer(self.velocity, "clip note attack velocity", 1, 127)
        integer(self.release_velocity, "clip note release velocity", 0, 127)

    @property
    def stop(self) -> int:
        return self.offset + self.duration


@dataclass(frozen=True, slots=True)
class ClipControl:
    offset: int
    parameter: str
    number: int | None
    value: int

    def __post_init__(self):
        integer(self.offset, "clip controller offset", 0, MAX_TICK)
        if self.parameter not in ("cc", "pitch_bend", "channel_pressure", "poly_pressure"):
            raise MidiWorkstationError("Unknown MIDI clip control parameter")
        if (self.parameter in ("cc", "poly_pressure")) != (self.number is not None):
            raise MidiWorkstationError("MIDI clip controller number missing or unexpected")
        if self.number is not None:
            integer(self.number, "MIDI clip controller number", 0, 127)
        if self.parameter == "cc" and self.number in _RESERVED_CC:
            raise MidiFormatError("Stateful channel-mode MIDI controller cannot be placed in a clip")
        integer(self.value, "clip control value", 0,
                16383 if self.parameter == "pitch_bend" else 127)

    @property
    def route(self):
        return self.parameter, self.number if self.number is not None else -1

    def event(self, tick: int, channel: int) -> MidiEvent:
        integer(tick, "placed controller tick", 0, MAX_TICK)
        integer(channel, "placed controller channel", 0, 15)
        if self.parameter == "cc":
            return MidiEvent.channel(tick, 0xB, channel, self.number, self.value)
        if self.parameter == "pitch_bend":
            return MidiEvent.channel(tick, 0xE, channel,
                                     self.value & 127, self.value >> 7)
        if self.parameter == "channel_pressure":
            return MidiEvent.channel(tick, 0xD, channel, self.value)
        return MidiEvent.channel(tick, 0xA, channel, self.number, self.value)


@dataclass(frozen=True, slots=True)
class MidiRegion:
    source_sha256: str
    source_track: int
    source_channel: int
    duration: int
    notes: tuple[ClipNote, ...]
    controls: tuple[ClipControl, ...]
    clipped_boundary_notes: int = 0

    def __post_init__(self):
        sha256(self.source_sha256, "MIDI region source digest")
        integer(self.source_track, "MIDI region source track", 0, 63)
        integer(self.source_channel, "MIDI region source channel", 0, 15)
        integer(self.duration, "MIDI region duration", 1, MAX_TICK)
        if (type(self.notes) is not tuple or len(self.notes) > MAX_CLIP_NOTES
                or any(not isinstance(n, ClipNote) for n in self.notes)):
            raise MidiWorkstationError("Clip note array exceeds bounded type budget")
        if (type(self.controls) is not tuple or len(self.controls) > MAX_CLIP_CONTROLS
                or any(not isinstance(c, ClipControl) for c in self.controls)):
            raise MidiWorkstationError("Clip control array exceeds bounded type budget")
        if not self.notes and not self.controls:
            raise MidiWorkstationError("Cannot publish an empty MIDI clip")
        integer(self.clipped_boundary_notes, "trimmed source notes", 0, MAX_CLIP_NOTES)
        if any(note.stop > self.duration for note in self.notes):
            raise MidiFormatError("Clip note extends beyond region duration")
        if any(control.offset >= self.duration for control in self.controls):
            raise MidiFormatError("Clip controller must lie inside half-open region")
        note_keys = [(n.offset, n.pitch, n.duration, n.velocity, n.release_velocity)
                     for n in self.notes]
        if note_keys != sorted(note_keys):
            raise MidiFormatError("Clip note array must be canonical")
        control_keys = [(c.offset, c.parameter, -1 if c.number is None else c.number, c.value)
                        for c in self.controls]
        if control_keys != sorted(control_keys):
            raise MidiFormatError("Clip controller array must be canonical")
        seen = set()
        for control in self.controls:
            identity = control.offset, control.route
            if identity in seen:
                raise MidiFormatError("Conflicting same-time controller routes in MIDI clip")
            seen.add(identity)
        # MIDI note-on/off tracking for repeated same-pitch notes is only
        # unambiguous if their durations do not overlap in the clip itself.
        pitch_end = {}
        for n in self.notes:
            if n.offset < pitch_end.get(n.pitch, 0):
                raise MidiFormatError("Overlapping same-pitch MIDI clip notes are ambiguous")
            pitch_end[n.pitch] = n.stop

    def to_json_obj(self) -> dict:
        return {"protocol": PROTOCOL,
                "source_sha256": self.source_sha256,
                "source_track": self.source_track,
                "source_channel": self.source_channel,
                "duration": self.duration,
                "notes": [asdict(n) for n in self.notes],
                "controls": [asdict(c) for c in self.controls],
                "clipped_boundary_notes": self.clipped_boundary_notes}

    @property
    def sha256(self):
        return _sha256(encode_region(self)).hexdigest()


def encode_region(region: MidiRegion) -> bytes:
    if not isinstance(region, MidiRegion):
        raise MidiWorkstationError("Expected source-verified MIDI region")
    return canonical_json(region.to_json_obj(), limit=MAX_CLIP_BYTES)


def decode_region(raw: bytes, *, require_canonical=True) -> MidiRegion:
    obj = parse_json(raw, limit=MAX_CLIP_BYTES)
    fields = assert_keys(obj, {"protocol", "source_sha256", "source_track",
                                "source_channel", "duration", "notes", "controls",
                                "clipped_boundary_notes"}, context="MIDI clip")
    if fields["protocol"] != PROTOCOL:
        raise MidiFormatError("Unsupported MIDI clip protocol")
    if (type(fields["notes"]) is not list or len(fields["notes"]) > MAX_CLIP_NOTES
            or type(fields["controls"]) is not list
            or len(fields["controls"]) > MAX_CLIP_CONTROLS):
        raise MidiFormatError("MIDI clip arrays exceed declared bound")
    notes = []
    for row in fields["notes"]:
        item = assert_keys(row, {"offset", "duration", "pitch", "velocity",
                                 "release_velocity"}, context="MIDI clip note")
        notes.append(ClipNote(**item))
    controls = []
    for row in fields["controls"]:
        item = assert_keys(row, {"offset", "parameter", "number", "value"},
                           context="MIDI clip control")
        controls.append(ClipControl(**item))
    region = MidiRegion(fields["source_sha256"], fields["source_track"],
                        fields["source_channel"], fields["duration"],
                        tuple(notes), tuple(controls), fields["clipped_boundary_notes"])
    if type(require_canonical) is not bool:
        raise MidiWorkstationError("require_canonical must be bool")
    if require_canonical and encode_region(region) != raw:
        raise MidiFormatError("MIDI clip JSON must be canonical")
    return region


@dataclass(frozen=True, slots=True)
class MidiRegionExtractOptions:
    track: int
    channel: int
    start: int
    stop: int
    boundary: str = "reject"
    include_controls: bool = True
    maximum_notes: int = MAX_CLIP_NOTES

    def __post_init__(self):
        integer(self.track, "region source track", 0, 63)
        integer(self.channel, "region source channel", 0, 15)
        integer(self.start, "region extraction start", 0, MAX_TICK)
        integer(self.stop, "region extraction stop", 1, MAX_TICK)
        if self.stop <= self.start:
            raise MidiWorkstationError("Region extraction needs positive duration")
        if self.boundary not in ("reject", "trim"):
            raise MidiWorkstationError("Unknown MIDI region note boundary policy")
        if type(self.include_controls) is not bool:
            raise MidiWorkstationError("Region controller import flag must be boolean")
        integer(self.maximum_notes, "region extract note limit", 1, MAX_CLIP_NOTES)


def extract_midi_region(snapshot: MidiSnapshot,
                        options: MidiRegionExtractOptions) -> MidiRegion:
    if not isinstance(snapshot, MidiSnapshot) or not isinstance(options, MidiRegionExtractOptions):
        raise MidiWorkstationError("Expected verified MIDI snapshot and region selection")
    if options.track >= len(snapshot.midi.tracks):
        raise MidiWorkstationError("Source MIDI region track is missing")
    source_track = snapshot.midi.tracks[options.track]
    if options.stop > source_track.end:
        raise MidiWorkstationError("Region cannot exceed its source track")
    spans, dangling = _source_note_spans(source_track.events, options.channel)
    if any(source_track.events[index].tick < options.stop for index in dangling):
        raise MidiWorkstationError("Source MIDI region intersects a dangling note-on")
    region_notes = []
    clipped = 0
    for on, off, start, stop, pitch in spans:
        if not (start < options.stop and stop > options.start):
            continue
        if start < options.start or stop > options.stop:
            if options.boundary == "reject":
                raise MidiWorkstationError("Region contains note crossing extraction boundary")
            clipped += 1
        begin = max(start, options.start)
        finish = min(stop, options.stop)
        if finish <= begin:
            continue
        start_event, end_event = source_track.events[on], source_track.events[off]
        region_notes.append(ClipNote(
            begin - options.start, finish - begin, pitch,
            start_event.data[1], end_event.data[1],
        ))
        if len(region_notes) > options.maximum_notes:
            raise MidiLimitError("MIDI clip exceeds note extraction budget")
    controls = []
    if options.include_controls:
        for event in source_track.events:
            if not options.start <= event.tick < options.stop:
                continue
            if event.channel_number != options.channel:
                continue
            route = event_route(event)
            if route is None:
                continue
            _, parameter, number = route
            controls.append(ClipControl(event.tick - options.start,
                                        parameter, None if number == -1 else number,
                                        route_value(event)))
            if len(controls) > MAX_CLIP_CONTROLS:
                raise MidiLimitError("MIDI clip exceeds controller extraction budget")
    region_notes.sort(key=lambda n: (
        n.offset, n.pitch, n.duration, n.velocity, n.release_velocity,
    ))
    controls.sort(key=lambda c: (c.offset, c.parameter,
                                 -1 if c.number is None else c.number, c.value))
    return MidiRegion(snapshot.sha256, options.track, options.channel,
                      options.stop - options.start, tuple(region_notes),
                      tuple(controls), clipped)


@dataclass(frozen=True, slots=True)
class MidiRegionPasteOptions:
    target_sha256: str
    track: int
    channel: int
    tick: int
    repeats: int = 1
    transpose: int = 0
    velocity_percent: int = 100
    policy: str = "overdub"
    clip_velocity: bool = False

    def __post_init__(self):
        sha256(self.target_sha256, "target source MIDI digest")
        integer(self.track, "destination MIDI track", 0, 63)
        integer(self.channel, "destination MIDI channel", 0, 15)
        integer(self.tick, "destination clip placement tick", 0, MAX_TICK)
        integer(self.repeats, "region repetitions", 1, MAX_CLIP_REPEATS)
        integer(self.transpose, "region note transposition", -127, 127)
        integer(self.velocity_percent, "region velocity percentage", 1, 300)
        if self.policy not in ("replace", "overdub"):
            raise MidiWorkstationError("Unknown region paste overlap policy")
        if type(self.clip_velocity) is not bool:
            raise MidiWorkstationError("Velocity clipping must be an explicit boolean")


@dataclass(frozen=True, slots=True)
class MidiPasteReceipt:
    clip_sha256: str
    clip_source_sha256: str
    target_source_sha256: str
    resulting_midi_sha256: str
    placed_notes: int
    placed_controllers: int
    removed_existing_notes: int
    removed_existing_controllers: int
    preserved_boundary_notes: int
    destination_track: int
    destination_channel: int
    repetitions: int
    protocol: str = "sonumio-midi-clip-paste-v1"

    def as_dict(self) -> dict:
        return {**asdict(self), "target_source_modified": False,
                "original_clip_modified": False,
                "model_inference": False, "remote_publication": False}


@dataclass(frozen=True, slots=True)
class MidiPasteResult:
    midi: MidiFile
    encoded: bytes
    receipt: MidiPasteReceipt

    def __post_init__(self):
        if not isinstance(self.midi, MidiFile) or type(self.encoded) is not bytes:
            raise MidiWorkstationError("MIDI paste result requires typed MIDI and bytes")
        if _sha256(self.encoded).hexdigest() != self.receipt.resulting_midi_sha256:
            raise MidiIntegrityError("Pasted region result bytes differ from digest")


def _overlaps(a_start, a_stop, b_start, b_stop):
    return a_start < b_stop and b_start < a_stop


def _gain(value: int, percent: int, clip: bool):
    new = (value * percent + 50) // 100
    if clip:
        return min(127, max(1, new))
    return integer(new, "pasted MIDI note velocity", 1, 127)


def _materialize(region: MidiRegion, options: MidiRegionPasteOptions):
    max_notes = len(region.notes) * options.repeats
    max_controls = len(region.controls) * options.repeats
    if max_notes * 2 + max_controls > MAX_EVENTS_PER_TRACK:
        raise MidiLimitError("Placed region exceeds destination event budget")
    notes = []
    controls = []
    for repetition in range(options.repeats):
        base = options.tick + repetition * region.duration
        for note in region.notes:
            pitch = integer(note.pitch + options.transpose,
                            "transposed clip pitch", 0, 127)
            start = base + note.offset
            stop = start + note.duration
            velocity = _gain(note.velocity, options.velocity_percent,
                             options.clip_velocity)
            notes.append((start, stop, pitch, velocity, note.release_velocity))
        for control in region.controls:
            controls.append(control.event(base + control.offset, options.channel))
    if len(notes) * 2 + len(controls) > MAX_EVENTS_PER_TRACK:
        raise MidiLimitError("Region paste exceeds event budget")
    return notes, controls


def paste_midi_region(target: MidiSnapshot, region: MidiRegion,
                      options: MidiRegionPasteOptions) -> MidiPasteResult:
    if (not isinstance(target, MidiSnapshot) or not isinstance(region, MidiRegion)
            or not isinstance(options, MidiRegionPasteOptions)):
        raise MidiWorkstationError("Expected typed target MIDI, clip and paste plan")
    if target.sha256 != options.target_sha256:
        raise MidiIntegrityError("Paste target source SHA256 differs from pinned revision")
    if options.track >= len(target.midi.tracks):
        raise MidiWorkstationError("Paste destination track does not exist")
    stop_tick = options.tick + region.duration * options.repeats
    track = target.midi.tracks[options.track]
    if stop_tick > track.end or stop_tick > MAX_TICK:
        raise MidiLimitError("Pasted region extends beyond destination end marker")
    placed_notes, placed_controls = _materialize(region, options)
    # Check pasted same-key notes against each other across repetitions.
    by_pitch = defaultdict(list)
    for start, stop, pitch, _, _ in placed_notes:
        by_pitch[pitch].append((start, stop))
    for events in by_pitch.values():
        events.sort()
        if any(a_stop > b_start for (_, a_stop), (b_start, _) in zip(events, events[1:])):
            raise MidiWorkstationError("Pasted same-pitch clip notes overlap one another")
    original_spans, dangling = _source_note_spans(track.events, options.channel)
    remove = set()
    removed_notes = 0
    preserved = 0
    for on, off, start, end, pitch in original_spans:
        if (options.policy == "replace" and placed_notes
                and options.tick <= start and end <= stop_tick):
            remove.update((on, off))
            removed_notes += 1
            continue
        if _overlaps(start, end, options.tick, stop_tick):
            preserved += 1
        if any(pitch == added_pitch and _overlaps(start, end, new_start, new_stop)
               for new_start, new_stop, added_pitch, _, _ in placed_notes):
            raise MidiWorkstationError("Pasted note overlaps existing same-channel pitch")
    if any(track.events[index].tick < stop_tick for index in dangling):
        raise MidiWorkstationError("Pasting into track with unresolved overlapping notes")
    # Format-1 channel state is shared even when note messages are physically
    # stored in different tracks. Reject same-key overlaps with those tracks.
    if target.midi.format != 2:
        for other_index, other in enumerate(target.midi.tracks):
            if other_index == options.track:
                continue
            other_spans, other_dangling = _source_note_spans(other.events, options.channel)
            if any(_overlaps(start, stop, a, b) and pitch == p
                   for _, _, start, stop, pitch in other_spans
                   for a, b, p, _, _ in placed_notes):
                raise MidiWorkstationError("Pasted pitch conflicts with another track sharing MIDI channel")
            if any(other.events[index].tick < stop_tick for index in other_dangling):
                raise MidiWorkstationError("Other shared-channel MIDI track has unresolved note-on")
    controller_routes = {(event.kind, event.data[0] if event.kind in (0xB, 0xA) else -1)
                         for event in placed_controls}
    locations = {(event.tick, event.kind,
                  event.data[0] if event.kind in (0xB, 0xA) else -1)
                 for event in placed_controls}
    if len(locations) != len(placed_controls):
        raise MidiWorkstationError("Repetition produced duplicate same-time controller routes")
    removed_controls = 0
    for index, event in enumerate(track.events):
        if event.channel_number != options.channel:
            continue
        route = (event.kind, event.data[0] if event.kind in (0xB, 0xA) else -1)
        if route not in controller_routes:
            continue
        if options.policy == "replace" and options.tick <= event.tick < stop_tick:
            remove.add(index)
            removed_controls += 1
        elif (event.tick, *route) in locations:
            raise MidiWorkstationError("Pasted controller conflicts with existing same-tick message")
    if target.midi.format != 2:
        for other_idx, other in enumerate(target.midi.tracks):
            if other_idx == options.track:
                continue
            if any(event.channel_number == options.channel
                   and (event.kind, event.data[0] if event.kind in (0xB, 0xA) else -1)
                   in controller_routes and options.tick <= event.tick < stop_tick
                   for event in other.events):
                raise MidiWorkstationError("Other track owns same controller route in paste window")
    # Note-offs precede note-ons at a repeated clip boundary. Newly inserted
    # controllers precede fresh note-ons, while untouched source events retain
    # their original relative order when timestamps are tied.
    generated = []
    for start, stop, pitch, velocity, release in placed_notes:
        generated.append((start, 3, MidiEvent.channel(start, 0x9,
                                                       options.channel, pitch, velocity)))
        generated.append((stop, 0, MidiEvent.channel(stop, 0x8,
                                                     options.channel, pitch, release)))
    generated.extend((event.tick, 2, event) for event in placed_controls)
    original = [(event.tick, 1, event) for i, event in enumerate(track.events)
                if i not in remove and not event.is_eot]
    combined = tuple(event for _, _, event in sorted(
        [*generated, *original], key=lambda row: (row[0], row[1])))
    if len(combined) + 1 > MAX_EVENTS_PER_TRACK:
        raise MidiLimitError("Pasted MIDI track exceeds absolute event count")
    new_tracks = list(target.midi.tracks)
    new_tracks[options.track] = MidiTrack.from_events(combined, end=track.end)
    midi = target.midi.with_tracks(tuple(new_tracks))
    encoded = encode_smf(midi)
    validated = parse_smf(encoded)
    if validated.midi != midi:
        raise MidiIntegrityError("Pasted MIDI changed on encode/decode roundtrip")
    receipt = MidiPasteReceipt(region.sha256, region.source_sha256,
             target.sha256, validated.sha256, len(placed_notes), len(placed_controls),
             removed_notes, removed_controls, preserved, options.track,
             options.channel, options.repeats)
    return MidiPasteResult(midi, encoded, receipt)
