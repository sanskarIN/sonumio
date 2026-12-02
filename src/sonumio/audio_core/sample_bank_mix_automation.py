"""Musical-time automation for the offline sample-bank mixer.

Tick positions are mapped using the exact rational TempoMap clock. Curve
interpolation occurs in sample time between the mapped keyframes. This
is intentional: tempo changes do not implicitly insert hidden keyframes.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
import json

from .automation import AutomationCurve, Keyframe
from .sample_bank_mixer import MAX_CURVE_KEYS, MixPlan
from .sample_bank_mixer_io import mix_plan_sha256
from .sample_bank_sequence import (
    MAX_TICKS, SequenceError, SequenceLimitError, TempoMap, TempoPoint,
    bounded_tuple, identifier, integer, number,
)
from .sample_bank_sequence_io import (
    _array, _bad_constant, _check_nesting, _object, _pairs, _parse_int, _parse_float,
    canonical_bytes, validate_digest,
)

SCHEMA = "sonumio-sample-bank-tick-automation-v1"
MAX_LANES = 64
MAX_BYTES = 256 * 1024


@dataclass(frozen=True, slots=True)
class TickKey:
    tick: int
    value: float
    interpolation: str = "linear"

    def __post_init__(self):
        integer(self.tick, "automation tick", 0, MAX_TICKS)
        object.__setattr__(self, "value", number(self.value, "automation value", -1, 4))
        Keyframe(0, self.value, self.interpolation)


@dataclass(frozen=True, slots=True)
class TickLane:
    kind: str
    node_id: str
    parameter: str
    keys: tuple[TickKey, ...]
    before: str = "hold"
    after: str = "hold"

    def __post_init__(self):
        if self.kind not in ("track", "bus"):
            raise SequenceError("Expected track or bus automation target")
        identifier(self.node_id, "automation node ID")
        if self.parameter not in ("gain", "balance"):
            raise SequenceError("Unsupported automated mixer parameter")
        bounded_tuple(self.keys, TickKey, "tick keys", 1, MAX_CURVE_KEYS)
        if self.before not in ("hold", "zero") or self.after not in ("hold", "zero"):
            raise SequenceError("Invalid automation boundary mode")
        if any(a.tick >= b.tick for a, b in zip(self.keys, self.keys[1:])):
            raise SequenceError("Automation ticks must strictly increase")
        low, high = (0, 4) if self.parameter == "gain" else (-1, 1)
        for key in self.keys:
            number(key.value, self.parameter, low, high)
        for a, b in zip(self.keys, self.keys[1:]):
            if a.interpolation == "exponential" and (
                a.value == 0 or b.value == 0 or (a.value < 0) != (b.value < 0)
            ):
                raise SequenceError("Exponential segment requires same-sign nonzero endpoints")

    @property
    def target(self):
        return self.kind, self.node_id, self.parameter

    def frame_curve(self, tempo: TempoMap, sample_rate: int, frames: int) -> AutomationCurve:
        if type(tempo) is not TempoMap:
            raise SequenceError("Expected exact tempo map")
        integer(sample_rate, "automation sample rate", 8000, 192000)
        integer(frames, "automation output frames", 1, sample_rate * 120)
        keys = tuple(Keyframe(tempo.frame(key.tick, sample_rate), key.value,
                              key.interpolation) for key in self.keys)
        if keys[-1].frame >= frames:
            raise SequenceError("Automation key lies beyond mixer frame range")
        if any(a.frame >= b.frame for a, b in zip(keys, keys[1:])):
            raise SequenceError("Distinct automation ticks collide on the sample clock")
        return AutomationCurve(keys, self.before, self.after)


@dataclass(frozen=True, slots=True)
class TickAutomation:
    base_mix_sha256: str
    tempo: TempoMap
    lanes: tuple[TickLane, ...]

    def __post_init__(self):
        validate_digest(self.base_mix_sha256)
        if type(self.tempo) is not TempoMap:
            raise SequenceError("Expected exact tempo map")
        bounded_tuple(self.lanes, TickLane, "automation lanes", 1, MAX_LANES)
        targets = [lane.target for lane in self.lanes]
        if len(set(targets)) != len(targets):
            raise SequenceError("Duplicate automation target")


def automation_record(document: TickAutomation):
    if type(document) is not TickAutomation:
        raise SequenceError("Expected musical automation document")
    return {
        "schema": SCHEMA,
        "base_mix_sha256": document.base_mix_sha256,
        "tempo": {
            "ticks_per_quarter": document.tempo.ticks_per_quarter,
            "points": [{"tick": point.tick,
                        "microseconds_per_quarter": point.microseconds_per_quarter}
                       for point in document.tempo.points],
        },
        "lanes": [{
            "kind": lane.kind, "node_id": lane.node_id, "parameter": lane.parameter,
            "before": lane.before, "after": lane.after,
            "keys": [{"tick": key.tick, "value": key.value,
                      "interpolation": key.interpolation} for key in lane.keys],
        } for lane in sorted(document.lanes, key=lambda lane: lane.target)],
    }


def encode_tick_automation(document: TickAutomation) -> bytes:
    raw = canonical_bytes(automation_record(document))
    if len(raw) > MAX_BYTES:
        raise SequenceLimitError("Tick automation exceeds JSON budget")
    return raw


def automation_sha256(document: TickAutomation) -> str:
    return sha256(encode_tick_automation(document)).hexdigest()


def parse_tick_automation(raw: bytes) -> TickAutomation:
    if type(raw) is not bytes or not 1 <= len(raw) <= MAX_BYTES:
        raise SequenceLimitError("Expected bounded nonempty automation JSON")
    _check_nesting(raw)
    try:
        root = json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs,
                          parse_constant=_bad_constant, parse_int=_parse_int,
                          parse_float=_parse_float)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise SequenceError("Malformed automation JSON") from exc
    _object(root, ("schema", "base_mix_sha256", "tempo", "lanes"))
    if root["schema"] != SCHEMA:
        raise SequenceError("Unsupported automation schema")
    clock = _object(root["tempo"], ("ticks_per_quarter", "points"))
    tempo = TempoMap(clock["ticks_per_quarter"], tuple(
        TempoPoint(**_object(point, ("tick", "microseconds_per_quarter")))
        for point in _array(clock["points"], 1, 1024)
    ))
    lanes = []
    for lane in _array(root["lanes"], 1, MAX_LANES):
        fields = dict(_object(lane, ("kind", "node_id", "parameter", "keys"),
                              ("before", "after")))
        fields["keys"] = tuple(TickKey(**_object(key, ("tick", "value"), ("interpolation",)))
                               for key in _array(fields["keys"], 1, MAX_CURVE_KEYS))
        lanes.append(TickLane(**fields))
    return TickAutomation(root["base_mix_sha256"], tempo, tuple(lanes))


@dataclass(frozen=True, slots=True)
class AutomationCompilation:
    plan: MixPlan
    mappings: tuple[tuple[str, str, str, tuple[tuple[int, int], ...]], ...]
    source_sha256: str
    automation_sha256: str

    def receipt(self):
        body = {
            "schema": "sonumio-sample-bank-automation-compile-v1",
            "base_mix_sha256": self.source_sha256,
            "automation_sha256": self.automation_sha256,
            "result_mix_sha256": mix_plan_sha256(self.plan),
            "interpolation_clock": "sample-frames",
            "mappings": [{
                "kind": kind, "node_id": node, "parameter": parameter,
                "keys": [{"tick": tick, "frame": frame} for tick, frame in pairs],
            } for kind, node, parameter, pairs in self.mappings],
            "audio_rendered": False,
        }
        return dict(body, receipt_sha256=sha256(canonical_bytes(body)).hexdigest())


def compile_tick_automation(plan: MixPlan, document: TickAutomation, *,
                            overwrite_curves=False) -> AutomationCompilation:
    if type(plan) is not MixPlan or type(document) is not TickAutomation:
        raise SequenceError("Expected mixer plan and tick automation")
    if type(overwrite_curves) is not bool:
        raise SequenceError("Invalid automation replacement flag")
    base = mix_plan_sha256(plan)
    if base != document.base_mix_sha256:
        raise SequenceError("Automation base mix SHA-256 mismatch")
    tracks = {track.source_id: track for track in plan.tracks}
    buses = {bus.id: bus for bus in plan.buses}
    mappings = []
    for lane in sorted(document.lanes, key=lambda lane: lane.target):
        nodes = tracks if lane.kind == "track" else buses
        if lane.node_id not in nodes:
            raise SequenceError("Automation references unknown mixer node")
        node = nodes[lane.node_id]
        field = lane.parameter + "_curve"
        if getattr(node.control, field) is not None and not overwrite_curves:
            raise SequenceError("Automation would replace an existing curve")
        curve = lane.frame_curve(document.tempo, plan.sample_rate, plan.frames)
        nodes[lane.node_id] = replace(node, control=replace(node.control, **{field: curve}))
        mappings.append((*lane.target, tuple((tick.tick, key.frame)
                                             for tick, key in zip(lane.keys, curve.keys))))
    result = replace(plan, tracks=tuple(tracks[node.source_id] for node in plan.tracks),
                     buses=tuple(buses[node.id] for node in plan.buses))
    return AutomationCompilation(result, tuple(mappings), base, automation_sha256(document))
