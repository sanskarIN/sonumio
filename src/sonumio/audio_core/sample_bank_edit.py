"""Transactional, immutable edits to portable sample-bank projects.

Slot indices are positional in the v1 arrangement schema. Reordering or
inserting a slice therefore MUST rewrite every step reference, including
unplaced and muted patterns. Source identifiers, step identifiers and
placement identifiers are otherwise preserved. No file is modified and
no source audio is opened during a symbolic edit.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
import json

from .sample_bank import BankSlice, MAX_BANK_SOURCES
from .sample_bank_project import (
    BankProject, ExportFormat, FileSource, encode_project,
    project_record, project_sha256,
)
from .sample_bank_sequence import (
    MAX_SLICES, SequenceError, SequenceLimitError, compile_sequence,
    identifier, integer, number,
)
from .sample_bank_sequence_edit import replace_step
from .sample_bank_sequence_io import (
    MAX_JSON_BYTES, _array, _bad_constant, _check_nesting, _object,
    _pairs, _parse_int, _parse_float, arrangement_sha256, canonical_bytes,
    schedule_sha256, validate_digest,
)
from .sample_slicer import SampleSlice

TRANSACTION_SCHEMA = "sonumio-sample-bank-edit-v1"
MAX_COMMANDS = 64
MAX_EDIT_BYTES = 512 * 1024
MAX_EDIT_WORK = 2_000_000


def _project(project):
    if type(project) is not BankProject:
        raise SequenceError("Expected BankProject")
    return project


def _index(project, index):
    _project(project)
    return integer(index, "slot index", 0, len(project.slices) - 1)


def _source(project, source_id):
    _project(project)
    identifier(source_id, "source ID")
    for item in project.sources:
        if item.id == source_id:
            return item
    raise SequenceError(f"Unknown project source: {source_id}")


def _slot(value):
    if type(value) is not BankSlice:
        raise SequenceError("Expected BankSlice")
    return value


def _remap_arrangement(arrangement, mapping, *, drop_referenced=False):
    """Rewrite every step; absent old indices may only be dropped explicitly."""
    patterns = []
    for pattern in arrangement.patterns:
        steps = []
        for step in pattern.steps:
            if step.slice_index not in mapping:
                if drop_referenced:
                    continue
                raise SequenceError(
                    f"Removed slot is referenced by {pattern.id}/{step.id}"
                )
            target = mapping[step.slice_index]
            steps.append(step if target == step.slice_index
                         else replace(step, slice_index=target))
        patterns.append(replace(pattern, steps=tuple(steps)))
    return replace(arrangement, patterns=tuple(patterns))


def reorder_slots(project: BankProject, order: tuple[int, ...]) -> BankProject:
    """Accept an exact permutation of old indices in the new slot order."""
    _project(project)
    size = len(project.slices)
    if (type(order) is not tuple or len(order) != size
            or any(type(index) is not int for index in order)
            or set(order) != set(range(size))):
        raise SequenceError("Slot order must be a complete permutation")
    mapping = {old: new for new, old in enumerate(order)}
    return replace(project, slices=tuple(project.slices[index] for index in order),
                   arrangement=_remap_arrangement(project.arrangement, mapping))


def insert_slot(project: BankProject, index: int, slot: BankSlice,
                *, source: FileSource | None = None) -> BankProject:
    """Insert a slice, optionally introducing one new fully pinned source."""
    _project(project)
    _slot(slot)
    integer(index, "insertion slot", 0, len(project.slices))
    if len(project.slices) >= MAX_SLICES:
        raise SequenceLimitError("Project slot capacity exceeded")
    sources = project.sources
    if source is not None:
        if type(source) is not FileSource or slot.source_id != source.id:
            raise SequenceError("New source must match the inserted slice")
        if any(item.id == source.id for item in sources):
            raise SequenceError("New source ID already exists")
        if len(sources) >= MAX_BANK_SOURCES:
            raise SequenceLimitError("Project source capacity exceeded")
        sources = (*sources, source)
    else:
        _source(project, slot.source_id)
    mapping = {old: old + (old >= index) for old in range(len(project.slices))}
    return replace(project, sources=sources,
                   slices=(*project.slices[:index], slot, *project.slices[index:]),
                   arrangement=_remap_arrangement(project.arrangement, mapping))


def copy_slot(project: BankProject, index: int, destination: int,
              *, label: str | None = None) -> BankProject:
    original = project.slices[_index(project, index)]
    if label is not None:
        original = replace(original, span=replace(original.span, label=label))
    return insert_slot(project, destination, original)


def remove_slots(project: BankProject, indices: tuple[int, ...], *,
                 drop_referenced: bool = False, prune_sources: bool = False) -> BankProject:
    _project(project)
    if type(drop_referenced) is not bool or type(prune_sources) is not bool:
        raise SequenceError("Removal policies must be explicit booleans")
    if (type(indices) is not tuple or not indices
            or len(indices) >= len(project.slices)):
        raise SequenceError("Remove a nonempty proper subset of project slots")
    for index in indices:
        _index(project, index)
    removed = set(indices)
    if len(removed) != len(indices):
        raise SequenceError("Duplicate slot removal index")
    kept = tuple(index for index in range(len(project.slices)) if index not in removed)
    slices = tuple(project.slices[index] for index in kept)
    used = {slot.source_id for slot in slices}
    orphaned = {source.id for source in project.sources} - used
    if orphaned and not prune_sources:
        raise SequenceError("Removal would orphan a source; explicit pruning required")
    sources = tuple(source for source in project.sources if source.id in used)
    mapping = {old: new for new, old in enumerate(kept)}
    arrangement = _remap_arrangement(project.arrangement, mapping,
                                     drop_referenced=drop_referenced)
    return replace(project, sources=sources, slices=slices, arrangement=arrangement)


def replace_slot(project: BankProject, index: int, slot: BankSlice, *,
                 prune_sources: bool = False) -> BankProject:
    _index(project, index)
    _slot(slot)
    _source(project, slot.source_id)
    if type(prune_sources) is not bool:
        raise SequenceError("Prune policy must be boolean")
    slices = tuple(slot if position == index else old
                   for position, old in enumerate(project.slices))
    used = {item.source_id for item in slices}
    orphaned = {item.id for item in project.sources} - used
    if orphaned and not prune_sources:
        raise SequenceError("Replacement would orphan a source")
    sources = tuple(item for item in project.sources if item.id in used)
    return replace(project, slices=slices, sources=sources)


def rename_source(project: BankProject, source_id: str, new_id: str) -> BankProject:
    _source(project, source_id)
    identifier(new_id, "new source ID")
    if source_id == new_id:
        return project
    if any(source.id == new_id for source in project.sources):
        raise SequenceError("New source ID already exists")
    sources = tuple(replace(source, id=new_id) if source.id == source_id else source
                    for source in project.sources)
    slices = tuple(replace(slot, source_id=new_id) if slot.source_id == source_id else slot
                   for slot in project.slices)
    return replace(project, sources=sources, slices=slices)


def replace_source(project: BankProject, source: FileSource) -> BankProject:
    if type(source) is not FileSource:
        raise SequenceError("Expected FileSource")
    _source(project, source.id)
    return replace(project, sources=tuple(source if item.id == source.id else item
                                          for item in project.sources))


def set_source_gain(project: BankProject, source_id: str, gain: float) -> BankProject:
    old = _source(project, source_id)
    return replace_source(project, replace(old, gain=number(gain, "source gain", 0, 1)))


def retarget_step(project: BankProject, pattern_id: str, step_id: str,
                  index: int) -> BankProject:
    _index(project, index)
    identifier(pattern_id, "pattern ID")
    identifier(step_id, "step ID")
    for pattern in project.arrangement.patterns:
        if pattern.id == pattern_id:
            for step in pattern.steps:
                if step.id == step_id:
                    arrangement = replace_step(project.arrangement, pattern_id,
                                               replace(step, slice_index=index))
                    return replace(project, arrangement=arrangement)
            raise SequenceError("Unknown step ID")
    raise SequenceError("Unknown pattern ID")


def set_output(project: BankProject, *, channels=None, gain=None,
               format: ExportFormat | None = None) -> BankProject:
    _project(project)
    options = {}
    if channels is not None:
        options["channels"] = integer(channels, "channels", 1, 2)
    if gain is not None:
        options["gain"] = number(gain, "master gain", 0, 1)
    if format is not None and type(format) is not ExportFormat:
        raise SequenceError("Expected export format")
    if not options and format is None:
        raise SequenceError("No output edit specified")
    return replace(project, arrangement=replace(project.arrangement, **options),
                   format=project.format if format is None else format)


_COMMAND_FIELDS = {
    "reorder": (("order",), ()),
    "insert": (("index", "slot"), ("source",)),
    "copy": (("index", "destination"), ("label",)),
    "remove": (("indices",), ("drop_referenced", "prune_sources")),
    "replace_slot": (("index", "slot"), ("prune_sources",)),
    "rename_source": (("source_id", "new_id"), ()),
    "replace_source": (("source",), ()),
    "source_gain": (("source_id", "gain"), ()),
    "retarget_step": (("pattern_id", "step_id", "index"), ()),
    "set_output": ((), ("channels", "gain", "format")),
}


def _decode(raw: bytes):
    if type(raw) is not bytes or not 1 <= len(raw) <= MAX_EDIT_BYTES:
        raise SequenceLimitError("Edit JSON exceeds byte budget or is empty")
    _check_nesting(raw)
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs,
                          parse_constant=_bad_constant, parse_int=_parse_int,
                          parse_float=_parse_float)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise SequenceError("Malformed edit JSON") from exc


def _command_fields(record):
    if type(record) is not dict or type(record.get("op")) is not str:
        raise SequenceError("Edit command requires an operation")
    kind = record["op"]
    if kind not in _COMMAND_FIELDS:
        raise SequenceError(f"Unsupported edit command: {kind}")
    required, optional = _COMMAND_FIELDS[kind]
    _object(record, ("op", *required), optional)
    return kind


@dataclass(frozen=True, slots=True)
class ProjectCommand:
    """A canonical immutable command record; no live caller-owned dict."""
    data: bytes

    def __post_init__(self):
        record = _decode(self.data)
        _command_fields(record)
        try:
            expected = canonical_bytes(record)
        except (TypeError, ValueError, OverflowError) as exc:
            raise SequenceError("Invalid command JSON values") from exc
        if expected != self.data:
            raise SequenceError("Command record must be canonical")

    @classmethod
    def create(cls, record: dict):
        _command_fields(record)
        try:
            data = canonical_bytes(record)
        except (TypeError, ValueError, OverflowError, RecursionError) as exc:
            raise SequenceError("Invalid command JSON values") from exc
        return cls(data)

    def record(self):
        return _decode(self.data)


@dataclass(frozen=True, slots=True)
class ProjectTransaction:
    base_sha256: str
    commands: tuple[ProjectCommand, ...]
    expected_result_sha256: str | None = None

    def __post_init__(self):
        validate_digest(self.base_sha256)
        if self.expected_result_sha256 is not None:
            validate_digest(self.expected_result_sha256)
        if (type(self.commands) is not tuple or not 1 <= len(self.commands) <= MAX_COMMANDS
                or any(type(item) is not ProjectCommand for item in self.commands)):
            raise SequenceError("Expected bounded immutable edit commands")
        if sum(len(item.data) for item in self.commands) > MAX_EDIT_BYTES:
            raise SequenceLimitError("Transaction commands exceed byte budget")

    def record(self):
        return {"schema": TRANSACTION_SCHEMA, "base_sha256": self.base_sha256,
                "commands": [item.record() for item in self.commands],
                "expected_result_sha256": self.expected_result_sha256}

    @property
    def digest(self):
        return sha256(encode_transaction(self)).hexdigest()


def encode_transaction(transaction: ProjectTransaction) -> bytes:
    if type(transaction) is not ProjectTransaction:
        raise SequenceError("Expected ProjectTransaction")
    result = canonical_bytes(transaction.record())
    if len(result) > MAX_EDIT_BYTES:
        raise SequenceLimitError("Canonical transaction exceeds byte budget")
    return result


def parse_transaction(raw: bytes) -> ProjectTransaction:
    root = _object(_decode(raw), ("schema", "base_sha256", "commands"),
                   ("expected_result_sha256",))
    if root["schema"] != TRANSACTION_SCHEMA:
        raise SequenceError("Unsupported edit transaction schema")
    return ProjectTransaction(root["base_sha256"],
                              tuple(ProjectCommand.create(item) for item in
                                    _array(root["commands"], 1, MAX_COMMANDS)),
                              root.get("expected_result_sha256"))


def _slot_record(record):
    fields = dict(_object(record, ("source_id", "start_frame", "stop_frame"), ("label",)))
    return BankSlice(fields.pop("source_id"), SampleSlice(**fields))


def _source_record(record):
    return FileSource(**_object(record, ("id", "wav_sha256"), ("gain", "pcm_sha256")))


def apply_command(project: BankProject, command: ProjectCommand) -> BankProject:
    _project(project)
    if type(command) is not ProjectCommand:
        raise SequenceError("Expected ProjectCommand")
    fields = command.record()
    kind = fields.pop("op")
    if kind == "reorder":
        return reorder_slots(project, tuple(_array(fields["order"], 1, MAX_SLICES)))
    if kind == "insert":
        slot = _slot_record(fields["slot"])
        source = _source_record(fields["source"]) if "source" in fields else None
        return insert_slot(project, fields["index"], slot, source=source)
    if kind == "copy":
        return copy_slot(project, **fields)
    if kind == "remove":
        fields["indices"] = tuple(_array(fields["indices"], 1, MAX_SLICES))
        return remove_slots(project, **fields)
    if kind == "replace_slot":
        fields["slot"] = _slot_record(fields["slot"])
        return replace_slot(project, **fields)
    if kind == "rename_source":
        return rename_source(project, **fields)
    if kind == "replace_source":
        return replace_source(project, _source_record(fields["source"]))
    if kind == "source_gain":
        return set_source_gain(project, **fields)
    if kind == "retarget_step":
        return retarget_step(project, **fields)
    if kind == "set_output":
        if "format" in fields:
            fields["format"] = ExportFormat(**_object(fields["format"], (), ("bits", "dither_seed")))
        if any(value is None for value in fields.values()):
            raise SequenceError("Output edit fields cannot be null")
        return set_output(project, **fields)
    raise SequenceError("Unsupported edit operation")


def _step_map(project):
    return {(pattern.id, step.id): step
            for pattern in project.arrangement.patterns for step in pattern.steps}


def _summary(before, after):
    original = _step_map(before)
    edited = _step_map(after)
    common = original.keys() & edited.keys()
    return {
        "sources_before": len(before.sources),
        "sources_after": len(after.sources),
        "slots_before": len(before.slices),
        "slots_after": len(after.slices),
        "steps_before": len(original),
        "steps_after": len(edited),
        "steps_removed": len(original.keys() - edited.keys()),
        "steps_reindexed": sum(original[key].slice_index != edited[key].slice_index for key in common),
    }


@dataclass(frozen=True, slots=True)
class TransactionResult:
    project: BankProject
    report: dict


def apply_transaction(project: BankProject, transaction: ProjectTransaction) -> TransactionResult:
    """Apply atomically in memory; no partial result on any failing command.

    The resulting declared sample clock is compiled, but source WAV
    topology, source digests and audio output are not verified here.
    """
    _project(project)
    if type(transaction) is not ProjectTransaction:
        raise SequenceError("Expected ProjectTransaction")
    base_digest = project_sha256(project)
    if base_digest != transaction.base_sha256:
        raise SequenceError("Stale project edit base SHA-256")
    edited = project
    work = 0
    for index, command in enumerate(transaction.commands):
        work += len(edited.slices) + sum(len(pattern.steps) for pattern in edited.arrangement.patterns)
        if work > MAX_EDIT_WORK:
            raise SequenceLimitError("Project transaction exceeds edit work budget")
        try:
            edited = apply_command(edited, command)
        except (ValueError, TypeError) as exc:
            raise SequenceError(f"Command {index + 1} failed: {exc}") from exc
    final_digest = project_sha256(edited)
    if (transaction.expected_result_sha256 is not None
            and final_digest != transaction.expected_result_sha256):
        raise SequenceError("Edited project SHA-256 mismatch")
    schedule = compile_sequence(
        edited.arrangement, sample_rate=edited.sample_rate, source_channels=1,
        slice_lengths=tuple(slot.span.frames for slot in edited.slices),
    )
    report = {
        "schema": "sonumio-sample-bank-edit-receipt-v1",
        "base_sha256": base_digest,
        "transaction_sha256": transaction.digest,
        "project_sha256": final_digest,
        "arrangement_sha256": arrangement_sha256(edited.arrangement),
        "declared_clock_sha256": schedule_sha256(schedule),
        "command_count": len(transaction.commands),
        "changed": final_digest != base_digest,
        "summary": _summary(project, edited),
        "source_audio_verified": False,
        "audio_rendered": False,
    }
    report["receipt_sha256"] = sha256(canonical_bytes(report)).hexdigest()
    return TransactionResult(edited, report)
