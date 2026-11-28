"""Read-only extraction of automatable control messages from SMF files.

The extraction recipe is source-hash pinned and retains note/SysEx/tempo
payloads untouched. Ambiguous duplicate controller values at a single tick
are rejected rather than arbitrarily re-ordered or silently overwritten.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass

from .automation_lanes import (
    AutomationLane, AutomationPlan, AutomationPoint, MAX_LANES,
    MAX_POINTS_PER_LANE, MAX_TOTAL_POINTS, MAX_OUTPUT_EVENTS, _RESERVED_CC,
)
from .automation_render import event_route, route_value
from .contracts import MidiFormatError, MidiLimitError, MidiWorkstationError, integer
from .model import MidiSnapshot

EXTRACT_PROTOCOL = "sonumio-midi-automation-extraction-v1"


@dataclass(frozen=True, slots=True)
class AutomationExtractOptions:
    channel_filter: tuple[int, ...] | None = None
    parameter_filter: tuple[str, ...] | None = None
    controller_filter: tuple[int, ...] | None = None
    maximum_points: int = MAX_TOTAL_POINTS
    skip_reserved_cc: bool = True

    def __post_init__(self) -> None:
        from .automation_lanes import PARAMETERS
        for name, values, maximum in (
            ("channel_filter", self.channel_filter, 15),
            ("controller_filter", self.controller_filter, 127),
        ):
            if values is not None:
                if (type(values) is not tuple
                        or values != tuple(sorted(set(values)))):
                    raise MidiWorkstationError(name + " must be a canonical tuple")
                for value in values:
                    integer(value, name, 0, maximum)
        if self.parameter_filter is not None:
            if (type(self.parameter_filter) is not tuple
                    or self.parameter_filter != tuple(sorted(set(self.parameter_filter)))
                    or any(type(v) is not str or v not in PARAMETERS
                           for v in self.parameter_filter)):
                raise MidiWorkstationError("Invalid parameter_filter")
        integer(self.maximum_points, "maximum extracted control points", 1, MAX_TOTAL_POINTS)
        if type(self.skip_reserved_cc) is not bool:
            raise MidiWorkstationError("skip_reserved_cc must be boolean")


@dataclass(frozen=True, slots=True)
class AutomationExtractReport:
    source_sha256: str
    plan_sha256: str | None
    lanes: int
    extracted_points: int
    skipped_stateful_messages: int
    skipped_filtered_messages: int
    source_events_unchanged: bool
    protocol: str = EXTRACT_PROTOCOL

    def as_dict(self) -> dict:
        return {**asdict(self), "generated_audio": False,
                "model_inference": False, "remote_publication": False}


def extract_automation(snapshot: MidiSnapshot,
                       options: AutomationExtractOptions = AutomationExtractOptions()
                       ) -> tuple[AutomationPlan | None, AutomationExtractReport]:
    if not isinstance(snapshot, MidiSnapshot) or not isinstance(options, AutomationExtractOptions):
        raise MidiWorkstationError("Expected MidiSnapshot and AutomationExtractOptions")
    groups: dict[tuple[int, int, str, int], list[AutomationPoint]] = defaultdict(list)
    skipped_stateful = 0
    skipped_filter = 0
    for track_index, track in enumerate(snapshot.midi.tracks):
        for event in track.events:
            route = event_route(event)
            if route is None:
                continue
            channel, parameter, number = route
            if parameter == "cc" and number in _RESERVED_CC:
                if options.skip_reserved_cc:
                    skipped_stateful += 1
                    continue
                raise MidiWorkstationError(
                    "Stateful channel-mode or bank controllers cannot be extracted"
                )
            if ((options.channel_filter is not None and channel not in options.channel_filter)
                    or (options.parameter_filter is not None
                        and parameter not in options.parameter_filter)
                    or (parameter == "cc" and options.controller_filter is not None
                        and number not in options.controller_filter)):
                skipped_filter += 1
                continue
            target = (track_index, channel, parameter, number)
            row = groups[target]
            if row and row[-1].tick == event.tick:
                raise MidiFormatError("Ambiguous duplicate same-tick controller messages")
            if len(row) >= MAX_POINTS_PER_LANE:
                raise MidiLimitError("Extracted control lane exceeds point budget")
            row.append(AutomationPoint(event.tick, route_value(event)))
    if not groups:
        return None, AutomationExtractReport(
            snapshot.sha256, None, 0, 0, skipped_stateful, skipped_filter, True)
    if len(groups) > MAX_LANES or sum(map(len, groups.values())) > options.maximum_points:
        raise MidiLimitError("Extracted automation exceeds declared resource budget")
    lanes = tuple(AutomationLane(track, channel, parameter,
                                 None if number == -1 else number,
                                 "step", 1, tuple(points))
                  for (track, channel, parameter, number), points in sorted(groups.items()))
    plan = AutomationPlan(snapshot.sha256, lanes, "replace", MAX_OUTPUT_EVENTS)
    return plan, AutomationExtractReport(
        snapshot.sha256, plan.sha256, len(lanes), sum(len(lane.points) for lane in lanes),
        skipped_stateful, skipped_filter, True,
    )
