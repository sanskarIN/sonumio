"""Source-pinned offline MIDI take capture and non-destructive punch import.

The input is a finite, already recorded stream of ordinary MIDI channel
messages with microsecond timestamps. This module never accesses audio/MIDI
hardware or records live performers. It maps timestamps to the source's
immutable tempo clock, validates note durations and clip ownership, and
merges one take into a new Standard MIDI File without modifying source bytes.

Only the selected track and channel may be changed. Replacement removes
complete notes wholly inside the punch window, never blindly deletes a
boundary-crossing note or alters another channel's events. Overdub rejects
same-key overlaps instead of inventing a note-off pairing. Controller-mode,
bank-select and RPN messages require a different, explicitly stateful editor.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from fractions import Fraction
from hashlib import sha256 as _sha256

from .automation_lanes import _RESERVED_CC
from .contracts import (
    MAX_TICK, MidiFormatError, MidiIntegrityError, MidiLimitError,
    MidiWorkstationError, assert_keys, canonical_json, integer, parse_json,
    sha256,
)
from .model import MidiEvent, MidiFile, MidiSnapshot, MidiTrack, TimeDivision
from .smf import encode_smf, parse_smf
from .tempo import TempoMap

PROTOCOL = "sonumio-offline-midi-punch-take-v1"
MAX_CAPTURE_EVENTS = 20_000
MAX_TAKE_JSON_BYTES = 1024 * 1024
MAX_CAPTURE_MICROSECONDS = 600_000_000
MAX_LATENCY_MICROSECONDS = 250_000
_POLICIES = frozenset(("overdub", "replace"))
_DANGLING = frozenset(("reject", "close_at_punch_end"))


@dataclass(frozen=True, slots=True)
class TakeEvent:
    microseconds: int
    status: int
    data: bytes

    def __post_init__(self):
        integer(self.microseconds, "captured event time", 0, MAX_CAPTURE_MICROSECONDS)
        if type(self.data) is not bytes:
            raise MidiFormatError("Captured MIDI event must have immutable data bytes")
        event = MidiEvent(0, self.status, self.data)
        if not event.is_channel:
            raise MidiFormatError("Offline take contains only ordinary channel MIDI messages")
        if event.kind == 0xB and event.data[0] in _RESERVED_CC:
            raise MidiFormatError("Offline take rejects stateful RPN, bank and channel-mode controllers")

    def to_json_obj(self) -> dict:
        return {"microseconds": self.microseconds,
                "status": self.status, "data_hex": self.data.hex()}


@dataclass(frozen=True, slots=True)
class MidiTake:
    source_sha256: str
    target_track: int
    target_channel: int
    punch_start_tick: int
    punch_stop_tick: int
    latency_microseconds: int
    policy: str
    dangling_policy: str
    events: tuple[TakeEvent, ...]

    def __post_init__(self):
        sha256(self.source_sha256, "offline take source SHA256")
        integer(self.target_track, "take target track", 0, 63)
        integer(self.target_channel, "take target channel", 0, 15)
        integer(self.punch_start_tick, "punch start", 0, MAX_TICK)
        integer(self.punch_stop_tick, "punch stop", 0, MAX_TICK)
        if self.punch_start_tick >= self.punch_stop_tick:
            raise MidiWorkstationError("Offline punch requires positive tick duration")
        integer(self.latency_microseconds, "take capture latency",
                -MAX_LATENCY_MICROSECONDS, MAX_LATENCY_MICROSECONDS)
        if self.policy not in _POLICIES:
            raise MidiWorkstationError("Unsupported MIDI punch import policy")
        if self.dangling_policy not in _DANGLING:
            raise MidiWorkstationError("Unsupported dangling note handling policy")
        if (type(self.events) is not tuple
                or not 1 <= len(self.events) <= MAX_CAPTURE_EVENTS
                or any(not isinstance(event, TakeEvent) for event in self.events)):
            raise MidiWorkstationError("Offline take requires bounded MIDI capture packets")
        times = tuple(event.microseconds for event in self.events)
        if times != tuple(sorted(times)):
            raise MidiFormatError("Capture events must be ordered by microsecond timestamp")
        if any(event.status & 0x0F != self.target_channel for event in self.events):
            raise MidiFormatError("Captured events must all address the selected channel")

    def to_json_obj(self) -> dict:
        return {
            "protocol": PROTOCOL, "source_sha256": self.source_sha256,
            "target_track": self.target_track,
            "target_channel": self.target_channel,
            "punch_start_tick": self.punch_start_tick,
            "punch_stop_tick": self.punch_stop_tick,
            "latency_microseconds": self.latency_microseconds,
            "policy": self.policy, "dangling_policy": self.dangling_policy,
            "events": [event.to_json_obj() for event in self.events],
        }

    @property
    def sha256(self) -> str:
        return _sha256(encode_take(self)).hexdigest()


def encode_take(take: MidiTake) -> bytes:
    if not isinstance(take, MidiTake):
        raise MidiWorkstationError("Expected MidiTake")
    return canonical_json(take.to_json_obj(), limit=MAX_TAKE_JSON_BYTES)


def decode_take(raw: bytes, *, require_canonical: bool = True) -> MidiTake:
    obj = parse_json(raw, limit=MAX_TAKE_JSON_BYTES)
    attrs = assert_keys(obj, {"protocol", "source_sha256", "target_track",
                              "target_channel", "punch_start_tick", "punch_stop_tick",
                              "latency_microseconds", "policy", "dangling_policy",
                              "events"}, context="offline take")
    if attrs["protocol"] != PROTOCOL:
        raise MidiFormatError("Unsupported offline MIDI take protocol")
    if type(attrs["events"]) is not list or len(attrs["events"]) > MAX_CAPTURE_EVENTS:
        raise MidiFormatError("Invalid offline MIDI take event list")
    packets = []
    for item in attrs["events"]:
        row = assert_keys(item, {"microseconds", "status", "data_hex"},
                          context="MIDI take capture packet")
        hex_value = row["data_hex"]
        if (type(hex_value) is not str or len(hex_value) > 4
                or len(hex_value) % 2 or any(c not in "0123456789abcdef" for c in hex_value)):
            raise MidiFormatError("Take capture data must be lowercase bounded hexadecimal")
        packets.append(TakeEvent(row["microseconds"], row["status"], bytes.fromhex(hex_value)))
    take = MidiTake(
        attrs["source_sha256"], attrs["target_track"], attrs["target_channel"],
        attrs["punch_start_tick"], attrs["punch_stop_tick"],
        attrs["latency_microseconds"], attrs["policy"], attrs["dangling_policy"],
        tuple(packets),
    )
    if type(require_canonical) is not bool:
        raise MidiWorkstationError("require_canonical must be bool")
    if require_canonical and encode_take(take) != raw:
        raise MidiFormatError("MIDI take must use canonical JSON")
    return take


class _TakeClock:
    """Cached exact rational inverse of the source tempo segments."""

    def __init__(self, midi: MidiFile, selected_track: int):
        self.division = midi.division
        tempo_track = selected_track if midi.format == 2 else None
        self.map = TempoMap.from_midi(midi, track=tempo_track)
        self.segments = self.map.segments
        self.starts = tuple(segment.start_microseconds for segment in self.segments)
        self.tick_starts = tuple(point.tick for point in self.map.points)

    def microseconds(self, tick: int) -> Fraction:
        if self.division.smpte:
            return Fraction(tick * 1_000_000, 1) / self.division.ticks_per_second
        index = bisect_right(self.tick_starts, tick) - 1
        seg = self.segments[index]
        return (seg.start_microseconds + Fraction((tick - seg.start_tick)
                   * seg.microseconds_per_quarter, self.division.ppqn))

    def tick(self, microseconds: int) -> int:
        integer(microseconds, "corrected capture timestamp", 0, MAX_CAPTURE_MICROSECONDS)
        time = Fraction(microseconds, 1)
        if self.division.smpte:
            exact = time * self.division.ticks_per_second / 1_000_000
        else:
            index = max(0, bisect_right(self.starts, time) - 1)
            seg = self.segments[index]
            exact = (seg.start_tick + (time - seg.start_microseconds)
                     * self.division.ppqn / seg.microseconds_per_quarter)
        return integer((2 * exact.numerator + exact.denominator)
                       // (2 * exact.denominator), "quantized MIDI capture tick", 0, MAX_TICK)


@dataclass(frozen=True, slots=True)
class TakeReceipt:
    source_sha256: str
    take_sha256: str
    output_sha256: str
    target_track: int
    target_channel: int
    captured_events: int
    imported_events: int
    removed_original_note_events: int
    removed_original_control_events: int
    preserved_cross_boundary_note_events: int
    generated_note_offs: int
    output_events: int
    maximum_quantization_error_us_numerator: int
    maximum_quantization_error_us_denominator: int
    policy: str
    protocol: str = "sonumio-offline-midi-take-import-v1"

    def as_dict(self) -> dict:
        return {**asdict(self), "original_source_modified": False,
                "external_hardware_accessed": False,
                "model_inference": False, "remote_publication": False}


@dataclass(frozen=True, slots=True)
class TakeResult:
    midi: MidiFile
    encoded: bytes
    receipt: TakeReceipt

    def __post_init__(self):
        if not isinstance(self.midi, MidiFile) or type(self.encoded) is not bytes:
            raise MidiWorkstationError("Invalid MIDI take render result")
        if _sha256(self.encoded).hexdigest() != self.receipt.output_sha256:
            raise MidiIntegrityError("Rendered take hash disagrees with output bytes")


def _source_note_spans(events: tuple[MidiEvent, ...], channel: int):
    """Return (on/off original event index) pairs with tick boundary data."""
    active: dict[int, deque[int]] = defaultdict(deque)
    spans = []
    for index, event in enumerate(events):
        if event.channel_number != channel:
            continue
        if event.is_note_on:
            active[event.data[0]].append(index)
        elif event.is_note_off:
            queue = active[event.data[0]]
            if queue:
                start_index = queue.popleft()
                spans.append((start_index, index,
                              events[start_index].tick, event.tick,
                              event.data[0]))
    return spans, tuple(i for queue in active.values() for i in queue)


def _capture_ticks(take: MidiTake, clock: _TakeClock):
    converted = []
    max_error = Fraction(0)
    for packet in take.events:
        time = packet.microseconds - take.latency_microseconds
        if time < 0:
            raise MidiWorkstationError("Capture latency would move event before time zero")
        tick = clock.tick(time)
        event = MidiEvent(tick, packet.status, packet.data)
        if not (take.punch_start_tick <= tick < take.punch_stop_tick or
                tick == take.punch_stop_tick and event.is_note_off):
            raise MidiWorkstationError("Capture packet is outside the punch window")
        deviation = abs(clock.microseconds(tick) - time)
        max_error = max(max_error, deviation)
        converted.append(event)
    return converted, max_error


def _validate_capture_note_pairs(events: list[MidiEvent], take: MidiTake):
    active: dict[int, MidiEvent] = {}
    complete = []
    generated = 0
    for event in events:
        if event.is_note_on:
            pitch = event.data[0]
            if pitch in active:
                raise MidiWorkstationError("Captured overlapping same-pitch notes are ambiguous")
            active[pitch] = event
        elif event.is_note_off:
            pitch = event.data[0]
            if pitch not in active:
                raise MidiWorkstationError("Captured note-off has no matching captured note-on")
            if active[pitch].tick >= event.tick:
                raise MidiWorkstationError("Captured note duration collapsed after tick quantization")
            complete.append((active.pop(pitch).tick, event.tick, pitch))
    if active:
        if take.dangling_policy == "reject":
            raise MidiWorkstationError("Captured take contains unfinished notes")
        for pitch, start in sorted(active.items()):
            if take.punch_stop_tick <= start.tick:
                raise MidiWorkstationError("Cannot close captured note at nonpositive duration")
            events.append(MidiEvent.channel(take.punch_stop_tick, 0x8,
                                            take.target_channel, pitch, 0))
            complete.append((start.tick, take.punch_stop_tick, pitch))
            generated += 1
    return complete, generated


def _intersects(one, two):
    a, b = one
    c, d = two
    return a < d and c < b


def import_take(snapshot: MidiSnapshot, take: MidiTake) -> TakeResult:
    """Atomic semantic import with fixed-time quantization and conservative overlap safety."""
    if not isinstance(snapshot, MidiSnapshot) or not isinstance(take, MidiTake):
        raise MidiWorkstationError("Expected verified source snapshot and MIDI take")
    if snapshot.sha256 != take.source_sha256:
        raise MidiIntegrityError("Offline take source SHA256 mismatch")
    source = snapshot.midi
    if take.target_track >= len(source.tracks):
        raise MidiWorkstationError("MIDI take target track does not exist")
    if take.punch_stop_tick > source.tracks[take.target_track].end:
        raise MidiWorkstationError("MIDI take punch cannot extend source track end")
    clock = _TakeClock(source, take.target_track)
    converted, error = _capture_ticks(take, clock)
    captured_spans, closed = _validate_capture_note_pairs(converted, take)
    original = source.tracks[take.target_track]
    spans, incomplete_starts = _source_note_spans(original.events, take.target_channel)
    source_pairs = tuple((start, stop, pitch) for _, _, start, stop, pitch in spans)
    if take.policy == "overdub":
        if any(a_pitch == b_pitch and _intersects((a_start, a_stop), (b_start, b_stop))
               for a_start, a_stop, a_pitch in captured_spans
               for b_start, b_stop, b_pitch in source_pairs):
            raise MidiWorkstationError("Overdub would overlap an existing same-pitch note")
        if any(original.events[index].data[0] == pitch and
               original.events[index].tick < stop
               for index in incomplete_starts
               for start, stop, pitch in captured_spans):
            raise MidiWorkstationError("Overdub conflicts with a source dangling note-on")
    remove = set()
    removed_controls = 0
    cross_boundary = 0
    if take.policy == "replace":
        for index_on, index_off, start, stop, _ in spans:
            if take.punch_start_tick <= start and stop <= take.punch_stop_tick:
                remove.update((index_on, index_off))
            elif _intersects((start, stop), (take.punch_start_tick, take.punch_stop_tick)):
                cross_boundary += 2
        if any(take.punch_start_tick <= original.events[index].tick < take.punch_stop_tick
               for index in incomplete_starts):
            raise MidiWorkstationError("Cannot replace source with unresolved note on in punch region")
        # A boundary-crossing note remains in the file. Reject new notes that
        # would overlap it on the same channel and pitch; this would otherwise
        # produce ambiguous key-on/key-off matching on playback.
        retained_spans = ((start, stop, pitch)
                          for on, off, start, stop, pitch in spans
                          if on not in remove and off not in remove)
        for original_start, original_stop, original_pitch in retained_spans:
            if any(original_pitch == pitch and
                   _intersects((original_start, original_stop), (start, stop))
                   for start, stop, pitch in captured_spans):
                raise MidiWorkstationError(
                    "Captured note overlaps a protected source boundary note"
                )

    def control_route(message: MidiEvent):
        if message.kind in (0xB, 0xA):
            return message.kind, message.data[0]
        if message.kind in (0xD, 0xE):
            return message.kind, -1
        return None

    inserted_routes = {control_route(e) for e in converted}
    inserted_routes.discard(None)
    inserted_locations = {(e.tick, control_route(e)) for e in converted
                          if control_route(e) is not None}
    if len(inserted_locations) != sum(control_route(e) is not None for e in converted):
        raise MidiWorkstationError("Ambiguous duplicate same-tick capture controllers")
    for index, event in enumerate(original.events):
        route = control_route(event)
        if (route is None or event.channel_number != take.target_channel
                or route not in inserted_routes):
            continue
        if take.policy == "replace" and take.punch_start_tick <= event.tick < take.punch_stop_tick:
            remove.add(index)
            removed_controls += 1
        elif (event.tick, route) in inserted_locations:
            raise MidiWorkstationError("Overdub controller event conflicts at same MIDI tick")
    # A format-1 file may put one channel's controls in multiple tracks.
    # We must not silently overwrite a different track's event ownership.
    if source.format != 2:
        for index, track in enumerate(source.tracks):
            if index == take.target_track:
                continue
            for event in track.events:
                route = control_route(event)
                if (route in inserted_routes and
                        event.channel_number == take.target_channel and
                        take.punch_start_tick <= event.tick < take.punch_stop_tick):
                    raise MidiWorkstationError(
                        "Another MIDI track owns this controller punch interval"
                    )
    # The take only changes its declared MIDI channel and addressed controls.
    retained = [event for index, event in enumerate(original.events)
                if index not in remove and not event.is_eot]
    tagged = [(event.tick, 1, order, event) for order, event in enumerate(retained)]
    tagged.extend((event.tick, 0, order, event) for order, event in enumerate(converted))
    tagged.sort(key=lambda row: (row[0], row[1], row[2]))
    output_events = tuple(row[-1] for row in tagged)
    target = MidiTrack.from_events(output_events, end=original.end)
    tracks = list(source.tracks)
    tracks[take.target_track] = target
    result = source.with_tracks(tuple(tracks))
    raw = encode_smf(result)
    parsed = parse_smf(raw)
    if parsed.midi != result:
        raise MidiIntegrityError("MIDI take failed canonical encode/decode roundtrip")
    receipt = TakeReceipt(
        snapshot.sha256, take.sha256, parsed.sha256,
        take.target_track, take.target_channel,
        len(take.events), len(converted), len(remove) - removed_controls,
        removed_controls, cross_boundary, closed, len(result.events),
        error.numerator, error.denominator,
        take.policy,
    )
    return TakeResult(result, raw, receipt)
