"""Canonical, strict JSON interchange for the offline stem mixer."""
from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
import json

from .automation import AutomationCurve, Keyframe
from .dynamics import CompressorConfig
from .effects import DelayConfig
from .filters import FilterSpec
from .sample_bank import MAX_BANK_SOURCES
from .sample_bank_mixer import (
    FilterInsert, MixBus, MixControl, MixPlan, MixSend, MixTrack,
    MAX_BUSES, MAX_CURVE_KEYS, MAX_INSERTS, MAX_SENDS_PER_NODE,
)
from .sample_bank_project import ExportFormat
from .sample_bank_sequence import SequenceError, SequenceLimitError
from .sample_bank_sequence_io import (
    _array, _bad_constant, _check_nesting, _object, _pairs, _parse_int, _parse_float, canonical_bytes,
)

SCHEMA = "sonumio-sample-bank-mix-plan-v1"
MAX_MIX_JSON_BYTES = 512 * 1024


def _curve_record(curve):
    if curve is None:
        return None
    return {"keys": [{"frame": key.frame, "value": float(key.value),
                      "interpolation": key.interpolation} for key in curve.keys],
            "before": curve.before, "after": curve.after}


def _control_record(control):
    return {"gain": control.gain, "balance": control.balance,
            "gain_curve": _curve_record(control.gain_curve),
            "balance_curve": _curve_record(control.balance_curve), "muted": control.muted}


def _effect_record(effect):
    if type(effect) is FilterInsert:
        spec = effect.spec
        return {"kind": "filter", "passes": effect.passes,
                "spec": {"sample_rate": spec.sample_rate, "kind": spec.kind,
                         "cutoff_hz": float(spec.cutoff_hz), "q": float(spec.q),
                         "gain_db": float(spec.gain_db)}}
    if type(effect) is CompressorConfig:
        config = {key: value if type(value) is bool else float(value)
                  for key, value in asdict(effect).items()}
        return {"kind": "compressor", "config": config}
    config = asdict(effect)
    for key in ("delay_seconds", "feedback", "wet"):
        config[key] = float(config[key])
    return {"kind": "delay", "config": config}


def _node_record(node):
    return {
        "sends": [asdict(send) for send in sorted(node.sends, key=lambda item: item.bus_id)],
        "control": _control_record(node.control),
        "inserts": [_effect_record(effect) for effect in node.inserts],
    }


def mix_plan_record(plan: MixPlan):
    if type(plan) is not MixPlan:
        raise SequenceError("Expected MixPlan")
    return {
        "schema": SCHEMA,
        "sample_rate": plan.sample_rate, "frames": plan.frames, "channels": plan.channels,
        "archive_sha256": plan.archive_sha256,
        "format": plan.format.record(),
        "tracks": [{"source_id": track.source_id, "pcm_sha256": track.pcm_sha256,
                    "solo": track.solo, **_node_record(track)}
                   for track in sorted(plan.tracks, key=lambda item: item.source_id)],
        "buses": [{"id": bus.id, **_node_record(bus)}
                  for bus in sorted(plan.buses, key=lambda item: item.id)],
    }


def encode_mix_plan(plan):
    raw = canonical_bytes(mix_plan_record(plan))
    if len(raw) > MAX_MIX_JSON_BYTES:
        raise SequenceLimitError("Canonical mix plan exceeds JSON budget")
    return raw


def mix_plan_sha256(plan):
    return sha256(encode_mix_plan(plan)).hexdigest()


def _read_curve(value):
    if value is None:
        return None
    fields = _object(value, ("keys",), ("before", "after"))
    keys = tuple(Keyframe(**_object(key, ("frame", "value"), ("interpolation",)))
                 for key in _array(fields["keys"], 1, MAX_CURVE_KEYS))
    return AutomationCurve(keys, fields.get("before", "hold"), fields.get("after", "hold"))


def _read_control(value):
    fields = dict(_object(value, (), ("gain", "balance", "gain_curve", "balance_curve", "muted")))
    for key in ("gain_curve", "balance_curve"):
        if key in fields:
            fields[key] = _read_curve(fields[key])
    return MixControl(**fields)


def _read_insert(value):
    if type(value) is not dict:
        raise SequenceError("Expected DSP insert object")
    kind = value.get("kind")
    if kind == "filter":
        fields = _object(value, ("kind", "spec"), ("passes",))
        spec = FilterSpec(**_object(fields["spec"], ("sample_rate", "cutoff_hz", "kind"), ("q", "gain_db")))
        return FilterInsert(spec, fields.get("passes", 1))
    if kind == "compressor":
        fields = _object(value, ("kind", "config"))
        allowed = ("threshold_dbfs", "ratio", "attack_seconds", "release_seconds",
                   "knee_db", "makeup_db", "link_channels")
        return CompressorConfig(**_object(fields["config"], (), allowed))
    if kind == "delay":
        fields = _object(value, ("kind", "config"))
        return DelayConfig(**_object(fields["config"], (), (
            "delay_seconds", "feedback", "wet", "taps", "ping_pong")))
    raise SequenceError("Unsupported DSP insert")


def _read_node(fields):
    return {
        "sends": tuple(MixSend(**_object(item, ("bus_id",), ("gain",)))
                       for item in _array(fields.get("sends", []), 0, MAX_SENDS_PER_NODE)),
        "control": _read_control(fields.get("control", {})),
        "inserts": tuple(_read_insert(item)
                         for item in _array(fields.get("inserts", []), 0, MAX_INSERTS)),
    }


def parse_mix_plan(raw):
    if type(raw) is not bytes or not 1 <= len(raw) <= MAX_MIX_JSON_BYTES:
        raise SequenceLimitError("Expected bounded nonempty mix JSON")
    _check_nesting(raw)
    try:
        root = json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs,
                          parse_constant=_bad_constant, parse_int=_parse_int,
                          parse_float=_parse_float)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise SequenceError("Malformed mix plan JSON") from exc
    _object(root, ("schema", "sample_rate", "frames", "channels", "tracks", "buses"),
            ("archive_sha256", "format"))
    if root["schema"] != SCHEMA:
        raise SequenceError("Unsupported mix plan schema")
    tracks = []
    for item in _array(root["tracks"], 0, MAX_BANK_SOURCES):
        fields = _object(item, ("source_id", "pcm_sha256", "sends"),
                         ("control", "inserts", "solo"))
        tracks.append(MixTrack(fields["source_id"], fields["pcm_sha256"],
                               solo=fields.get("solo", False), **_read_node(fields)))
    buses = []
    for item in _array(root["buses"], 1, MAX_BUSES):
        fields = _object(item, ("id",), ("sends", "control", "inserts"))
        buses.append(MixBus(fields["id"], **_read_node(fields)))
    fmt = ExportFormat(**_object(root.get("format", {}), (), ("bits", "dither_seed")))
    return MixPlan(root["sample_rate"], root["frames"], root["channels"],
                   tuple(tracks), tuple(buses), fmt, root.get("archive_sha256"))
