"""Deterministic, fail-closed conversion of automation lanes to MIDI events.

This layer has no file I/O and never changes the source MidiSnapshot. It
refuses ambiguous shared-channel controller events on other tracks, enforces
an explicit collision policy, and emits all new automation before note-ons at
matching ticks. Existing notes, SysEx, meta events and unrelated channel data
retain their binary meanings and relative source ordering.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from hashlib import sha256 as _sha256
from itertools import groupby

from .automation_lanes import (
    AutomationLane, AutomationPlan, AutomationPoint, MAX_OUTPUT_EVENTS,
    interpolate_integer,
)
from .contracts import (
    MAX_EVENTS, MAX_EVENTS_PER_TRACK, MidiFormatError, MidiIntegrityError,
    MidiLimitError, MidiWorkstationError, integer,
)
from .model import MidiEvent, MidiFile, MidiSnapshot, MidiTrack
from .smf import encode_smf, parse_smf

PROTOCOL = "sonumio-midi-automation-application-v1"


def event_route(event: MidiEvent) -> tuple[int, str, int] | None:
    """Identify automatable channel messages without interpreting others."""
    if not isinstance(event, MidiEvent) or not event.is_channel:
        return None
    if event.kind == 0xB:
        return (event.channel_number, "cc", event.data[0])
    if event.kind == 0xE:
        return (event.channel_number, "pitch_bend", -1)
    if event.kind == 0xD:
        return (event.channel_number, "channel_pressure", -1)
    if event.kind == 0xA:
        return (event.channel_number, "poly_pressure", event.data[0])
    return None


def route_value(event: MidiEvent) -> int:
    if event_route(event) is None:
        raise MidiWorkstationError("Event is not a MIDI performance control")
    return (event.data[0] | event.data[1] << 7) if event.kind == 0xE else event.data[-1]


def lane_event(lane: AutomationLane, point: AutomationPoint) -> MidiEvent:
    if not isinstance(lane, AutomationLane) or not isinstance(point, AutomationPoint):
        raise MidiWorkstationError("Automation MIDI event requires typed lane and point")
    if lane.parameter == "cc":
        return MidiEvent.channel(point.tick, 0xB, lane.channel, lane.number, point.value)
    if lane.parameter == "pitch_bend":
        return MidiEvent.channel(point.tick, 0xE, lane.channel,
                                 point.value & 127, point.value >> 7)
    if lane.parameter == "channel_pressure":
        return MidiEvent.channel(point.tick, 0xD, lane.channel, point.value)
    return MidiEvent.channel(point.tick, 0xA, lane.channel, lane.number, point.value)


def render_lane(lane: AutomationLane) -> tuple[MidiEvent, ...]:
    """Bounded exact tick sampling. All user points are retained explicitly."""
    if not isinstance(lane, AutomationLane):
        raise MidiWorkstationError("Expected AutomationLane")
    if lane.maximum_emissions > MAX_OUTPUT_EVENTS:
        raise MidiLimitError("Automation curve exceeds absolute event budget")
    output = [lane_event(lane, lane.points[0])]
    previous_value = lane.points[0].value
    for left, right in zip(lane.points, lane.points[1:]):
        if lane.curve == "linear":
            tick = left.tick + lane.resolution
            while tick < right.tick:
                value = interpolate_integer(left, right, tick)
                if value != previous_value:
                    output.append(lane_event(lane, AutomationPoint(tick, value)))
                    previous_value = value
                tick += lane.resolution
        # Preserve the exact endpoint even if repeated: step events can be
        # semantically meaningful at transitions for some external hardware.
        output.append(lane_event(lane, right))
        previous_value = right.value
    if len(output) > MAX_OUTPUT_EVENTS:
        raise MidiLimitError("Rendered automation exceeds absolute event budget")
    return tuple(output)


@dataclass(frozen=True, slots=True)
class AutomationApplyReport:
    source_sha256: str
    plan_sha256: str
    result_sha256: str
    source_events: int
    output_events: int
    added_events: int
    removed_events: int
    touched_tracks: tuple[int, ...]
    touched_channels: tuple[int, ...]
    interpolated_messages: int
    collision_policy: str
    protocol: str = PROTOCOL

    def as_dict(self) -> dict:
        return {
            **asdict(self), "source_mutated": False,
            "other_channel_messages_preserved": True,
            "sysex_executed": False, "model_inference": False,
            "remote_publication": False,
        }


@dataclass(frozen=True, slots=True)
class AutomationApplyResult:
    midi: MidiFile
    binary: bytes
    report: AutomationApplyReport

    def __post_init__(self) -> None:
        if not isinstance(self.midi, MidiFile) or type(self.binary) is not bytes:
            raise MidiWorkstationError("Invalid MIDI automation render result")
        if not isinstance(self.report, AutomationApplyReport):
            raise MidiWorkstationError("Invalid automation render provenance")
        if _sha256(self.binary).hexdigest() != self.report.result_sha256:
            raise MidiIntegrityError("Automation result bytes do not match report digest")


def _match_lane(event: MidiEvent, lane: AutomationLane) -> bool:
    return event_route(event) == (
        lane.channel, lane.parameter, -1 if lane.number is None else lane.number,
    )


def _preflight_existing(midi: MidiFile, lane: AutomationLane, policy: str) -> int:
    if lane.track >= len(midi.tracks):
        raise MidiFormatError("Automation lane targets absent MIDI track")
    if lane.stop > midi.tracks[lane.track].end:
        raise MidiFormatError("Automation lane exceeds target track end marker")
    found = 0
    for index, track in enumerate(midi.tracks):
        # Format 2 stores independent, unsynchronized MIDI sequences: the
        # same channel route in another sequence is not shared controller
        # state. Format 0/1 tracks share the channel namespace.
        if midi.format == 2 and index != lane.track:
            continue
        for event in track.events:
            if not lane.start <= event.tick <= lane.stop or not _match_lane(event, lane):
                continue
            if index != lane.track:
                # Same-channel CCs apply across all format-1 tracks. There is
                # no unambiguous way to replace a different track's event while
                # preserving that track's documented local event ownership.
                raise MidiWorkstationError(
                    "Another MIDI track owns this channel controller interval"
                )
            if policy == "reject":
                raise MidiWorkstationError("Automation source already contains target controller events")
            found += 1
    return found


def apply_automation(snapshot: MidiSnapshot, plan: AutomationPlan) -> AutomationApplyResult:
    """Render lanes into a source-pinned MIDI snapshot, preserving other data."""
    if not isinstance(snapshot, MidiSnapshot) or not isinstance(plan, AutomationPlan):
        raise MidiWorkstationError("Expected verified MIDI snapshot and automation plan")
    if snapshot.sha256 != plan.source_sha256:
        raise MidiIntegrityError("Automation plan is stale: MIDI source SHA-256 mismatch")
    source = snapshot.midi
    if source.format == 2:
        # Parallel format-2 sequences do not share channel state. Each lane
        # is independently scoped to one track and is safe under the checks.
        pass
    source_events = sum(len(track.events) for track in source.tracks)
    generated: dict[int, list[MidiEvent]] = defaultdict(list)
    exclude: dict[int, dict[tuple[int, str, int], list[tuple[int, int]]]] = defaultdict(dict)
    removed = 0
    generated_count = 0
    interpolated_count = 0
    route_intervals: dict[tuple[int, str, int], list[tuple[int, int, int]]] = defaultdict(list)
    for lane in plan.lanes:
        route = (lane.channel, lane.parameter, -1 if lane.number is None else lane.number)
        if source.format != 2:
            for left, right, other_track in route_intervals[route]:
                if max(left, lane.start) <= min(right, lane.stop):
                    raise MidiWorkstationError(
                        "Overlapping MIDI automation intervals cannot share a channel route"
                    )
            route_intervals[route].append((lane.start, lane.stop, lane.track))
        removed += _preflight_existing(source, lane, plan.collision_policy)
        events = render_lane(lane)
        generated_count += len(events)
        interpolated_count += max(0, len(events) - len(lane.points))
        if generated_count > plan.maximum_events:
            raise MidiLimitError("Generated MIDI automation exceeds declared budget")
        generated[lane.track].extend(events)
        exclude[lane.track].setdefault(route, []).append((lane.start, lane.stop))
    if source_events + generated_count > MAX_EVENTS + removed:
        raise MidiLimitError("Automation exceeds MIDI total event budget")
    result_tracks = []
    for index, track in enumerate(source.tracks):
        if index not in generated:
            result_tracks.append(track)
            continue
        kept = []
        intervals = exclude[index]
        for event in track.events:
            route = event_route(event)
            if (route in intervals and plan.collision_policy == "replace"
                    and any(start <= event.tick <= stop for start, stop in intervals[route])):
                continue
            if not event.is_eot:
                kept.append(event)
        # Generated events at an existing tick precede note-on and program
        # changes at that instant. The old messages preserve their relative
        # order; Python stable sorting is sufficient for equal timestamps.
        emitted = sorted(generated[index], key=lambda event: event.tick)
        combined = sorted([*emitted, *kept], key=lambda event: event.tick)
        if len(combined) + 1 > MAX_EVENTS_PER_TRACK:
            raise MidiLimitError("Automation exceeds per-track MIDI event budget")
        result_tracks.append(MidiTrack.from_events(tuple(combined), end=track.end))
    output = source.with_tracks(tuple(result_tracks))
    raw = encode_smf(output)
    validated = parse_smf(raw)
    if validated.midi != output:
        raise MidiIntegrityError("Automated MIDI changed during encode/decode roundtrip")
    report = AutomationApplyReport(
        snapshot.sha256, plan.sha256, validated.sha256,
        source_events, sum(len(track.events) for track in output.tracks),
        generated_count, removed, tuple(sorted(generated)),
        tuple(sorted({lane.channel for lane in plan.lanes})),
        interpolated_count, plan.collision_policy,
    )
    return AutomationApplyResult(output, raw, report)
