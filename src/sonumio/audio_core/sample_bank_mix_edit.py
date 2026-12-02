"""Atomic declarative edits to a digest-pinned mixer plan.

All commands are applied to temporary immutable nodes. The final graph is
validated once, so an intermediate missing bus or cycle can be repaired
inside the same transaction. No PCM or filesystem access is required.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
import json

from .sample_bank_mixer import (
    MASTER_BUS, MAX_BUSES, MAX_INSERTS, MAX_SENDS_PER_NODE,
    MixBus, MixPlan, MixSend,
)
from .sample_bank_mixer_io import (
    _read_control, _read_curve, _read_insert, _read_node, mix_plan_sha256,
)
from .sample_bank_project import ExportFormat
from .sample_bank_sequence import SequenceError, SequenceLimitError, identifier, integer
from .sample_bank_sequence_io import (
    _array, _bad_constant, _check_nesting, _object, _pairs, _parse_int, _parse_float,
    canonical_bytes, validate_digest,
)

SCHEMA = "sonumio-sample-bank-mix-edit-v1"
MAX_COMMANDS = 64
MAX_BYTES = 256 * 1024

_OPERATIONS = {
    "control": (("kind", "id", "control"), ()),
    "curve": (("kind", "id", "parameter", "curve"), ()),
    "solo": (("id", "enabled"), ()),
    "sends": (("kind", "id", "sends"), ()),
    "inserts": (("kind", "id", "inserts"), ()),
    "add_bus": (("id", "sends"), ("control", "inserts")),
    "remove_bus": (("id",), ()),
    "rename_bus": (("id", "new_id"), ()),
    "format": (("format",), ()),
}


def _read_root(raw):
    if type(raw) is not bytes or not 1 <= len(raw) <= MAX_BYTES:
        raise SequenceLimitError("Expected bounded nonempty mixer edit JSON")
    _check_nesting(raw)
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs,
                          parse_constant=_bad_constant, parse_int=_parse_int,
                          parse_float=_parse_float)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise SequenceError("Malformed mixer edit JSON") from exc


def _command(value):
    if type(value) is not dict:
        raise SequenceError("Expected mixer edit command")
    op = value.get("op")
    if type(op) is not str or op not in _OPERATIONS:
        raise SequenceError("Unknown mixer edit operation")
    required, optional = _OPERATIONS[op]
    return _object(value, ("op", *required), optional)


@dataclass(frozen=True, slots=True)
class MixEdit:
    base_mix_sha256: str
    command_bytes: bytes

    def __post_init__(self):
        validate_digest(self.base_mix_sha256)
        commands = _array(_read_root(self.command_bytes), 1, MAX_COMMANDS)
        for command in commands:
            _command(command)
        if canonical_bytes(commands) != self.command_bytes:
            raise SequenceError("Mixer edit commands must use canonical JSON")

    @classmethod
    def create(cls, base_mix_sha256, commands):
        _array(commands, 1, MAX_COMMANDS)
        for command in commands:
            _command(command)
        return cls(base_mix_sha256, canonical_bytes(commands))

    @property
    def commands(self):
        return json.loads(self.command_bytes)

    def record(self):
        return {"schema": SCHEMA, "base_mix_sha256": self.base_mix_sha256,
                "commands": self.commands}


def encode_mix_edit(edit: MixEdit):
    if type(edit) is not MixEdit:
        raise SequenceError("Expected mixer edit")
    raw = canonical_bytes(edit.record())
    if len(raw) > MAX_BYTES:
        raise SequenceLimitError("Mixer edit exceeds JSON budget")
    return raw


def parse_mix_edit(raw):
    root = _object(_read_root(raw), ("schema", "base_mix_sha256", "commands"))
    if root["schema"] != SCHEMA:
        raise SequenceError("Unsupported mixer edit schema")
    return MixEdit.create(root["base_mix_sha256"], root["commands"])


def _sends(value):
    return tuple(MixSend(**_object(send, ("bus_id",), ("gain",)))
                 for send in _array(value, 0, MAX_SENDS_PER_NODE))


def _effects(value):
    return tuple(_read_insert(item) for item in _array(value, 0, MAX_INSERTS))


class _Draft:
    def __init__(self, plan):
        self.tracks = {track.source_id: track for track in plan.tracks}
        self.buses = {bus.id: bus for bus in plan.buses}
        self.format = plan.format

    def lookup(self, kind, node_id):
        if kind not in ("track", "bus"):
            raise SequenceError("Expected track or bus edit target")
        identifier(node_id, "edited node ID")
        nodes = self.tracks if kind == "track" else self.buses
        if node_id not in nodes:
            raise SequenceError("Mixer edit references unknown node")
        return nodes, nodes[node_id]

    def rename(self, old, new):
        _, node = self.lookup("bus", old)
        identifier(new, "new bus ID")
        if old == MASTER_BUS or new == MASTER_BUS or new in self.buses:
            raise SequenceError("Cannot rename master or reuse an existing bus ID")
        self.buses.pop(old)
        self.buses[new] = replace(node, id=new)
        for nodes in (self.tracks, self.buses):
            for key, item in tuple(nodes.items()):
                routes = tuple(replace(send, bus_id=new) if send.bus_id == old else send
                               for send in item.sends)
                if routes != item.sends:
                    nodes[key] = replace(item, sends=routes)

    def apply(self, fields):
        op = fields["op"]
        if op == "format":
            self.format = ExportFormat(**_object(fields["format"], (), ("bits", "dither_seed")))
            return
        if op == "add_bus":
            key = identifier(fields["id"], "new bus ID")
            if key in self.buses or len(self.buses) >= MAX_BUSES:
                raise SequenceError("Duplicate bus or bus budget exceeded")
            self.buses[key] = MixBus(key, **_read_node(fields))
            return
        if op == "remove_bus":
            key = identifier(fields["id"], "removed bus ID")
            self.lookup("bus", key)
            if key == MASTER_BUS:
                raise SequenceError("Cannot remove master bus")
            del self.buses[key]
            return
        if op == "rename_bus":
            self.rename(fields["id"], fields["new_id"])
            return
        kind = "track" if op == "solo" else fields["kind"]
        key = fields["id"]
        nodes, node = self.lookup(kind, key)
        if op == "control":
            result = replace(node, control=_read_control(fields["control"]))
        elif op == "curve":
            parameter = fields["parameter"]
            if parameter not in ("gain", "balance"):
                raise SequenceError("Unknown mixer automation parameter")
            control = replace(node.control, **{parameter + "_curve": _read_curve(fields["curve"])})
            result = replace(node, control=control)
        elif op == "solo":
            result = replace(node, solo=fields["enabled"])
        elif op == "sends":
            result = replace(node, sends=_sends(fields["sends"]))
        elif op == "inserts":
            result = replace(node, inserts=_effects(fields["inserts"]))
        else:
            raise RuntimeError("Unreachable validated mixer operation")
        nodes[key] = result

    def finish(self, plan):
        return replace(plan, tracks=tuple(self.tracks[key] for key in sorted(self.tracks)),
                       buses=tuple(self.buses[key] for key in sorted(self.buses)),
                       format=self.format)


@dataclass(frozen=True, slots=True)
class MixEditResult:
    plan: MixPlan
    base_sha256: str
    edit_sha256: str
    command_count: int

    def receipt(self):
        body = {
            "schema": "sonumio-sample-bank-mix-edit-receipt-v1",
            "base_mix_sha256": self.base_sha256,
            "edit_sha256": self.edit_sha256,
            "result_mix_sha256": mix_plan_sha256(self.plan),
            "command_count": self.command_count,
            "audio_rendered": False,
        }
        return dict(body, receipt_sha256=sha256(canonical_bytes(body)).hexdigest())


def apply_mix_edit(plan: MixPlan, edit: MixEdit, *,
                   expected_result_sha256=None) -> MixEditResult:
    if type(plan) is not MixPlan or type(edit) is not MixEdit:
        raise SequenceError("Expected mixer plan and edit")
    if expected_result_sha256 is not None:
        validate_digest(expected_result_sha256)
    base = mix_plan_sha256(plan)
    if base != edit.base_mix_sha256:
        raise SequenceError("Mixer edit base SHA-256 mismatch")
    draft = _Draft(plan)
    commands = edit.commands
    for fields in commands:
        draft.apply(_command(fields))
    result = draft.finish(plan)
    if expected_result_sha256 is not None and mix_plan_sha256(result) != expected_result_sha256:
        raise SequenceError("Edited mixer SHA-256 mismatch")
    return MixEditResult(result, base, sha256(encode_mix_edit(edit)).hexdigest(), len(commands))
