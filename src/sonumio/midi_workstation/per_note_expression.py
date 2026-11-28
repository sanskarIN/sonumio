"""Bounded per-note MIDI channel isolation for original symbolic compositions.

MIDI 1.0 channel pitch bend and pressure normally affect every note sharing a
channel. This adapter allocates one non-percussion member channel per active
note, so bends and channel pressure remain independent during overlap.

It is *not* a full MPE protocol implementation: no automatic RPN pitch-range
messages, zone negotiation, hardware connectivity, sound-bank mappings or
trained instrument models are provided. The target synthesizer must already
be configured with the intended pitch-bend range and interpret channel
messages appropriately. Overlapping note-channel capacity fails closed.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256 as _sha256
from heapq import heappop, heappush
from pathlib import Path

from .automation_lanes import AutomationPoint, interpolate_integer
from .contracts import (
    MAX_TICK, MidiFormatError, MidiIntegrityError, MidiLimitError,
    MidiWorkstationError, assert_keys, canonical_json, integer, parse_json, sha256,
)
from .model import MidiEvent, MidiFile, MidiTrack, TimeDivision, META_TRACK_NAME
from .score import Score, NOTE_ID_RE
from .smf import encode_smf, parse_smf

PROTOCOL = "sonumio-original-per-note-channel-expression-v1"
MAX_NOTE_EXPRESSIONS = 4096
MAX_EXPRESSION_POINTS_PER_NOTE = 64
MAX_NOTE_PROGRAM_EVENTS = 60000
MAX_EXPRESSION_BYTES = 512 * 1024
DEFAULT_CHANNELS = tuple(i for i in range(1, 16) if i != 9)


@dataclass(frozen=True, slots=True)
class NoteExpressionPoint:
    offset_ticks: int
    value: int

    def __post_init__(self):
        integer(self.offset_ticks, "expression offset ticks", 0, MAX_TICK)
        integer(self.value, "expression MIDI value", 0, 16383)


@dataclass(frozen=True, slots=True)
class NoteExpression:
    track_id: str
    note_id: str
    bend: tuple[NoteExpressionPoint, ...] = ()
    pressure: tuple[NoteExpressionPoint, ...] = ()

    def __post_init__(self):
        if (type(self.track_id) is not str or not NOTE_ID_RE.fullmatch(self.track_id)
                or type(self.note_id) is not str or not NOTE_ID_RE.fullmatch(self.note_id)):
            raise MidiWorkstationError("Expression requires stable score track and note identifiers")
        for name, points, maximum in (
            ("bend", self.bend, 16383), ("pressure", self.pressure, 127),
        ):
            if (type(points) is not tuple
                    or len(points) > MAX_EXPRESSION_POINTS_PER_NOTE
                    or any(not isinstance(p, NoteExpressionPoint) for p in points)):
                raise MidiWorkstationError("Expression points must be bounded typed tuples")
            if points and points[0].offset_ticks != 0:
                raise MidiFormatError("Expression envelope must begin at note onset offset zero")
            offsets = tuple(p.offset_ticks for p in points)
            if offsets != tuple(sorted(set(offsets))):
                raise MidiFormatError("Expression envelope ticks must be unique and ordered")
            if any(p.value > maximum for p in points):
                raise MidiFormatError(name + " expression value exceeds MIDI width")
        if not self.bend and not self.pressure:
            raise MidiWorkstationError("Empty note expression does not change a performance")

    @property
    def key(self):
        return self.track_id, self.note_id

    def to_json_obj(self):
        return {"track_id": self.track_id, "note_id": self.note_id,
                "bend": [asdict(x) for x in self.bend],
                "pressure": [asdict(x) for x in self.pressure]}


@dataclass(frozen=True, slots=True)
class PerNotePlan:
    score_sha256: str
    expressions: tuple[NoteExpression, ...]
    member_channels: tuple[int, ...] = DEFAULT_CHANNELS
    interpolation_step_ticks: int = 60
    skip_percussion: bool = False
    include_muted: bool = False
    maximum_generated_events: int = MAX_NOTE_PROGRAM_EVENTS

    def __post_init__(self):
        sha256(self.score_sha256, "pinned symbolic score")
        if (type(self.expressions) is not tuple
                or len(self.expressions) > MAX_NOTE_EXPRESSIONS
                or any(not isinstance(x, NoteExpression) for x in self.expressions)):
            raise MidiWorkstationError("Per-note expression list must be a bounded typed tuple")
        keys = tuple(x.key for x in self.expressions)
        if keys != tuple(sorted(set(keys))):
            raise MidiFormatError("Per-note expression note keys must be unique and canonical")
        if (type(self.member_channels) is not tuple
                or not 1 <= len(self.member_channels) <= 14
                or self.member_channels != tuple(sorted(set(self.member_channels)))):
            raise MidiWorkstationError("Per-note member channels must be a unique sorted tuple")
        if any(type(ch) is not int or ch not in DEFAULT_CHANNELS for ch in self.member_channels):
            raise MidiWorkstationError("Member channels may not use conductor or drum channel")
        integer(self.interpolation_step_ticks, "per-note expression step", 1, MAX_TICK)
        integer(self.maximum_generated_events, "per-note MIDI event cap", 1,
                MAX_NOTE_PROGRAM_EVENTS)
        if type(self.skip_percussion) is not bool or type(self.include_muted) is not bool:
            raise MidiWorkstationError("Per-note selection flags must be boolean")
        if sum(len(e.bend) + len(e.pressure) for e in self.expressions) > MAX_NOTE_PROGRAM_EVENTS:
            raise MidiLimitError("Per-note expression curve exceeds total control-point budget")

    def to_json_obj(self):
        return {"protocol": PROTOCOL, "score_sha256": self.score_sha256,
                "expressions": [item.to_json_obj() for item in self.expressions],
                "member_channels": list(self.member_channels),
                "interpolation_step_ticks": self.interpolation_step_ticks,
                "skip_percussion": self.skip_percussion,
                "include_muted": self.include_muted,
                "maximum_generated_events": self.maximum_generated_events}

    @property
    def sha256(self):
        return _sha256(encode_per_note_plan(self)).hexdigest()


def encode_per_note_plan(plan: PerNotePlan) -> bytes:
    if not isinstance(plan, PerNotePlan):
        raise MidiWorkstationError("Expected PerNotePlan")
    return canonical_json(plan.to_json_obj(), limit=MAX_EXPRESSION_BYTES)


def decode_per_note_plan(raw: bytes, *, require_canonical=True) -> PerNotePlan:
    obj = parse_json(raw, limit=MAX_EXPRESSION_BYTES)
    fields = assert_keys(obj, {"protocol", "score_sha256", "expressions",
                                "member_channels", "interpolation_step_ticks",
                                "skip_percussion", "include_muted",
                                "maximum_generated_events"}, context="per-note plan")
    if fields["protocol"] != PROTOCOL:
        raise MidiFormatError("Unsupported per-note expression plan version")
    rows = fields["expressions"]
    channels = fields["member_channels"]
    if type(rows) is not list or len(rows) > MAX_NOTE_EXPRESSIONS or type(channels) is not list:
        raise MidiFormatError("Invalid per-note expression arrays")
    expressions = []
    for row in rows:
        item = assert_keys(row, {"track_id", "note_id", "bend", "pressure"},
                           context="per-note expression")
        arrays = []
        for kind in ("bend", "pressure"):
            if type(item[kind]) is not list or len(item[kind]) > MAX_EXPRESSION_POINTS_PER_NOTE:
                raise MidiFormatError("Per-note curve requires bounded point list")
            points = []
            for value in item[kind]:
                point = assert_keys(value, {"offset_ticks", "value"},
                                    context="per-note point")
                points.append(NoteExpressionPoint(**point))
            arrays.append(tuple(points))
        expressions.append(NoteExpression(item["track_id"], item["note_id"], *arrays))
    result = PerNotePlan(fields["score_sha256"], tuple(expressions),
                         tuple(channels), fields["interpolation_step_ticks"],
                         fields["skip_percussion"], fields["include_muted"],
                         fields["maximum_generated_events"])
    if type(require_canonical) is not bool:
        raise MidiWorkstationError("require_canonical must be bool")
    if require_canonical and encode_per_note_plan(result) != raw:
        raise MidiFormatError("Per-note plan JSON must be canonical")
    return result


def _control_values(points: tuple[NoteExpressionPoint, ...],
                    note_start: int, note_duration: int, step: int,
                    maximum_events: int):
    """Exact integer interpolation with explicit anchors and bounded density."""
    if not points:
        return ()
    if points[-1].offset_ticks >= note_duration:
        raise MidiWorkstationError("Note expression cannot continue past key release")
    maximum = 1 + sum((right.offset_ticks - left.offset_ticks - 1) // step + 1
                      for left, right in zip(points, points[1:]))
    if maximum > maximum_events:
        raise MidiLimitError("Note expression curve exceeds bounded MIDI event count")
    result = [(note_start + points[0].offset_ticks, points[0].value)]
    last = points[0].value
    for left, right in zip(points, points[1:]):
        cursor = left.offset_ticks + step
        while cursor < right.offset_ticks:
            value = interpolate_integer(
                AutomationPoint(left.offset_ticks, left.value),
                AutomationPoint(right.offset_ticks, right.value), cursor,
            )
            if value != last:
                result.append((note_start + cursor, value))
                last = value
            cursor += step
        result.append((note_start + right.offset_ticks, right.value))
        last = right.value
    return tuple(result)


@dataclass(frozen=True, slots=True)
class AssignedNote:
    track_id: str
    note_id: str
    midi_channel: int
    start_tick: int
    stop_tick: int
    pitch: int

    def as_dict(self):
        return asdict(self)


@dataclass(frozen=True, slots=True)
class PerNoteReceipt:
    source_score_sha256: str
    expression_plan_sha256: str
    output_midi_sha256: str
    rendered_notes: int
    omitted_muted_notes: int
    omitted_percussion_notes: int
    maximum_polyphony: int
    assigned_member_channels: tuple[int, ...]
    generated_messages: int
    conductor_tempo_points: int
    conductor_meter_points: int
    protocol: str = "sonumio-per-note-channel-render-v1"

    def as_dict(self):
        return {**asdict(self), "trained_model_used": False,
                "external_device_configured": False,
                "mpe_standard_certified": False,
                "pitch_bend_range_negotiated": False,
                "source_score_modified": False,
                "remote_publication": False}


@dataclass(frozen=True, slots=True)
class PerNoteResult:
    midi: MidiFile
    encoded: bytes
    assignments: tuple[AssignedNote, ...]
    receipt: PerNoteReceipt

    def __post_init__(self):
        if (not isinstance(self.midi, MidiFile) or type(self.encoded) is not bytes
                or not isinstance(self.receipt, PerNoteReceipt)):
            raise MidiWorkstationError("Invalid per-note MIDI render result")
        if _sha256(self.encoded).hexdigest() != self.receipt.output_midi_sha256:
            raise MidiIntegrityError("Per-note output bytes disagree with receipt")


def _midi_channel(tick: int, channel: int, kind: int, *data: int) -> MidiEvent:
    return MidiEvent.channel(tick, kind, channel, *data)


def render_per_note_expression(score: Score, plan: PerNotePlan) -> PerNoteResult:
    if not isinstance(score, Score) or not isinstance(plan, PerNotePlan):
        raise MidiWorkstationError("Expected immutable score and expression plan")
    if score.sha256 != plan.score_sha256:
        raise MidiIntegrityError("Per-note expression plan pins another score revision")
    active = set(t.id for t in score.tracks) if plan.include_muted else set(score.active_track_ids)
    selected = [(track, note) for track in score.tracks if track.id in active
                for note in track.notes]
    ignored_muted = sum(len(t.notes) for t in score.tracks if t.id not in active)
    percussion = [(t, n) for t, n in selected if t.channel == 9]
    if percussion and not plan.skip_percussion:
        raise MidiWorkstationError("Original percussion needs explicit omission policy")
    selected = [(t, n) for t, n in selected if t.channel != 9]
    expression = {item.key: item for item in plan.expressions}
    notes = {(track.id, note.id) for track, note in selected}
    if set(expression) - notes:
        raise MidiWorkstationError("Per-note expression addresses an absent or excluded note")
    if len(selected) > MAX_NOTE_EXPRESSIONS:
        raise MidiLimitError("Per-note rendering exceeds note budget")
    order = sorted(selected, key=lambda item: (
        item[1].start, item[0].id, item[1].pitch, item[1].id,
    ))
    free = list(plan.member_channels)
    from heapq import heapify
    heapify(free)
    busy: list[tuple[int, int]] = []
    assignments = []
    peak_polyphony = 0
    messages = []
    # Event sort: 0 key-off; 1 bend reset; 2 bank/program; 3 pan;
    # 4 expression onset; 5 key-on; 6 expression continuation.
    for track, note in order:
        while busy and busy[0][0] <= note.start:
            _, channel = heappop(busy)
            heappush(free, channel)
        if not free:
            raise MidiLimitError("Per-note expression exceeded free member channels")
        channel = heappop(free)
        heappush(busy, (note.stop, channel))
        peak_polyphony = max(peak_polyphony, len(busy))
        assignments.append(AssignedNote(track.id, note.id, channel,
                                        note.start, note.stop, note.pitch))
        messages.extend([
            (note.start, 2, _midi_channel(note.start, channel, 0xB, 0, track.bank_msb)),
            (note.start, 2, _midi_channel(note.start, channel, 0xB, 32, track.bank_lsb)),
            (note.start, 2, _midi_channel(note.start, channel, 0xC, track.program)),
            (note.start, 3, _midi_channel(note.start, channel, 0xB, 10, note.pan)),
        ])
        curve = expression.get((track.id, note.id))
        bends = () if curve is None else _control_values(
            curve.bend, note.start, note.duration, plan.interpolation_step_ticks,
            plan.maximum_generated_events,
        )
        pressures = () if curve is None else _control_values(
            curve.pressure, note.start, note.duration, plan.interpolation_step_ticks,
            plan.maximum_generated_events,
        )
        # Explicit neutral bend at every note onset prevents stale bend state
        # when a member channel is reused. If an initial bend point exists,
        # that value replaces neutral at onset rather than following it.
        onset_bend = bends[0][1] if bends and bends[0][0] == note.start else 8192
        messages.append((note.start, 4, _midi_channel(note.start, channel, 0xE,
                                            onset_bend & 127, onset_bend >> 7)))
        for tick, value in bends:
            if tick != note.start:
                messages.append((tick, 6, _midi_channel(tick, channel, 0xE,
                                                value & 127, value >> 7)))
        for tick, value in pressures:
            messages.append((tick, 4 if tick == note.start else 6,
                             _midi_channel(tick, channel, 0xD, value)))
        messages.append((note.start, 5, _midi_channel(
            note.start, channel, 0x9, note.pitch, note.velocity)))
        messages.append((note.stop, 0, _midi_channel(
            note.stop, channel, 0x8, note.pitch, note.release_velocity)))
        messages.append((note.stop, 1, _midi_channel(
            note.stop, channel, 0xE, 0, 64)))
        if len(messages) > plan.maximum_generated_events:
            raise MidiLimitError("Per-note message count exceeds plan budget")
    # One dedicated conductor track preserves source meter/tempo. A separate
    # performance track emits member-channel data in global deterministic order.
    conductor = [MidiEvent.meta(0, META_TRACK_NAME, score.title.encode('utf-8'))]
    conductor.extend(score.tempo_map.to_midi_events())
    conductor.extend(score.meter_map.to_midi_events())
    sorted_msgs = [entry[-1] for entry in sorted(
        messages, key=lambda x: (x[0], x[1], x[2].channel_number, x[2].status, x[2].data))]
    midi = MidiFile(1, TimeDivision(score.ppqn), (
        MidiTrack.from_events(tuple(sorted(conductor, key=lambda e: e.tick)),
                              end=score.end),
        MidiTrack.from_events(tuple(sorted_msgs), end=score.end),
    ))
    encoded = encode_smf(midi)
    validation = parse_smf(encoded)
    if validation.midi != midi:
        raise MidiIntegrityError("Per-note MIDI export roundtrip changed event semantics")
    receipt = PerNoteReceipt(
        score.sha256, plan.sha256, validation.sha256,
        len(order), ignored_muted, len(percussion), peak_polyphony,
        tuple(sorted({note.midi_channel for note in assignments})),
        len(messages), len(score.tempo), len(score.meter),
    )
    return PerNoteResult(midi, encoded, tuple(assignments), receipt)
