"""Semantic comparison and conservative three-way merge of sample-bank projects.

Numeric slice indices are transport coordinates, not identities. Diff and
merge resolve every step to its full source/slice descriptor before comparing
edits. Merge refuses duplicate descriptors instead of guessing which copy
was edited. No audio is opened and no filesystem changes are performed.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import heapq

from .sample_bank import MAX_BANK_OUTPUT_BYTES
from .sample_bank_project import (
    BankProject, project_record, project_sha256, parse_project,
)
from .sample_bank_sequence import SequenceError, SequenceLimitError, compile_sequence
from .sample_bank_sequence_io import canonical_bytes, schedule_sha256, validate_digest

MAX_DIFF_ENTRIES = 4096
MAX_CONFLICTS = 256
MAX_MERGE_SLOTS = 512
MISSING = object()


def _slot_key(slot):
    return (slot["source_id"], slot["start_frame"], slot["stop_frame"], slot["label"])


def _slot_record(key):
    return dict(zip(("source_id", "start_frame", "stop_frame", "label"), key))


def _semantic(project):
    if type(project) is not BankProject:
        raise SequenceError("Expected BankProject")
    raw = project_record(project)
    slots = tuple(_slot_key(slot) for slot in raw["slices"])
    arrangement = raw["arrangement"]
    patterns = {}
    for pattern in arrangement["patterns"]:
        body = dict(pattern)
        steps = {}
        for step in body.pop("steps"):
            value = dict(step)
            value["target"] = slots[value.pop("slice_index")]
            steps[value["id"]] = value
        body["steps"] = steps
        patterns[body["id"]] = body
    return {
        "sample_rate": raw["sample_rate"],
        "format": raw["format"],
        "sources": {item["id"]: item for item in raw["sources"]},
        "slots": slots,
        "arrangement": {
            key: value for key, value in arrangement.items()
            if key not in ("patterns", "placements", "tempo", "schema")
        },
        "tempo": arrangement["tempo"],
        "patterns": patterns,
        "placements": {item["id"]: item for item in arrangement["placements"]},
    }


class _Diff:
    def __init__(self):
        self.entries = []
        self.counts = Counter()
        self.total = 0

    def add(self, path, operation, fields=()):
        self.total += 1
        self.counts[operation] += 1
        if len(self.entries) < MAX_DIFF_ENTRIES:
            self.entries.append({"path": list(path), "operation": operation, "fields": list(fields)})

    def record(self, path, before, after):
        if before is MISSING:
            self.add(path, "added")
        elif after is MISSING:
            self.add(path, "removed")
        else:
            fields = tuple(key for key in sorted(before.keys() | after.keys())
                           if before.get(key, MISSING) != after.get(key, MISSING))
            if fields:
                self.add(path, "modified", fields)

    def keyed(self, path, before, after, callback=None):
        for key in sorted(before.keys() | after.keys()):
            left = before.get(key, MISSING)
            right = after.get(key, MISSING)
            current = (*path, key)
            if callback is not None and left is not MISSING and right is not MISSING:
                callback(current, left, right)
            else:
                self.record(current, left, right)


def compare_projects(before: BankProject, after: BankProject) -> dict:
    """Compare all declared semantics, not raw file formatting or PCM."""
    left_digest, right_digest = project_sha256(before), project_sha256(after)
    left, right = _semantic(before), _semantic(after)
    result = _Diff()
    result.record(("project",), {"sample_rate": left["sample_rate"]},
                  {"sample_rate": right["sample_rate"]})
    result.record(("format",), left["format"], right["format"])
    result.keyed(("sources",), left["sources"], right["sources"])
    left_count, right_count = Counter(left["slots"]), Counter(right["slots"])
    for slot in sorted(left_count.keys() | right_count.keys()):
        if left_count[slot] != right_count[slot]:
            result.add(("slots", *slot),
                       "added" if left_count[slot] == 0 else
                       "removed" if right_count[slot] == 0 else "modified",
                       ("count",))
    if left["slots"] != right["slots"]:
        result.add(("slot_order",), "modified", ("order",))
    result.record(("arrangement",), left["arrangement"], right["arrangement"])
    result.record(("tempo",), {"ticks_per_quarter": left["tempo"]["ticks_per_quarter"]},
                  {"ticks_per_quarter": right["tempo"]["ticks_per_quarter"]})
    result.keyed(("tempo", "points"),
                 {point["tick"]: point for point in left["tempo"]["points"]},
                 {point["tick"]: point for point in right["tempo"]["points"]})

    def pattern(path, a, b):
        result.record(path, {key: value for key, value in a.items() if key != "steps"},
                      {key: value for key, value in b.items() if key != "steps"})
        result.keyed((*path, "steps"), a["steps"], b["steps"])

    result.keyed(("patterns",), left["patterns"], right["patterns"], pattern)
    result.keyed(("placements",), left["placements"], right["placements"])
    report = {
        "schema": "sonumio-sample-bank-diff-v1",
        "before_sha256": left_digest,
        "after_sha256": right_digest,
        "slot_order_changed": left["slots"] != right["slots"],
        "change_count": result.total,
        "counts": {key: result.counts[key] for key in ("added", "removed", "modified")},
        "entries": result.entries,
        "truncated": result.total > len(result.entries),
        "source_audio_verified": False,
        "audio_rendered": False,
    }
    report["receipt_sha256"] = sha256(canonical_bytes(report)).hexdigest()
    return report


def _description(value):
    """Compact conflict context; never embed an entire unbounded pattern."""
    if value is MISSING:
        return {"present": False}
    if value is None or type(value) in (str, int, float, bool):
        return {"present": True, "value": value}
    # Semantic maps use integer tick keys only in transient merge helpers,
    # so the canonical representation is JSON compatible here.
    try:
        digest = sha256(canonical_bytes(value)).hexdigest()
    except (TypeError, ValueError, OverflowError):
        return {"present": True, "kind": type(value).__name__}
    return {"present": True, "sha256": digest}


class _Merge:
    def __init__(self):
        self.conflicts = []
        self.total = 0

    def conflict(self, path, reason, base=MISSING, left=MISSING, right=MISSING):
        self.total += 1
        if len(self.conflicts) < MAX_CONFLICTS:
            self.conflicts.append({
                "path": list(path), "reason": reason,
                "base": _description(base), "left": _description(left), "right": _description(right),
            })

    def value(self, path, base, left, right):
        if left == right:
            return left
        if left == base:
            return right
        if right == base:
            return left
        reason = "delete-versus-edit" if MISSING in (left, right) else "concurrent-value-change"
        if base is MISSING:
            reason = "concurrent-incompatible-addition"
        self.conflict(path, reason, base, left, right)
        # Placeholder only: materialization is forbidden if ANY conflict
        # was recorded. Keeping one value lets independent conflicts be found.
        return left if left is not MISSING else right

    def fields(self, path, base, left, right, *, groups=()):
        result = {}
        grouped = {key for group in groups for key in group}
        for group in groups:
            values = tuple(tuple(item[key] for key in group) for item in (base, left, right))
            selected = self.value((*path, "+".join(group)), *values)
            result.update(zip(group, selected))
        for key in sorted((base.keys() | left.keys() | right.keys()) - grouped):
            value = self.value((*path, key), base.get(key, MISSING),
                               left.get(key, MISSING), right.get(key, MISSING))
            if value is not MISSING:
                result[key] = value
        return result

    def keyed(self, path, base, left, right, *, callback=None):
        result = {}
        for key in sorted(base.keys() | left.keys() | right.keys()):
            a, b, c = (item.get(key, MISSING) for item in (base, left, right))
            location = (*path, key)
            if (a is not MISSING and b is not MISSING and c is not MISSING
                    and b != a and c != a and b != c and callback is not None):
                value = callback(location, a, b, c)
            else:
                value = self.value(location, a, b, c)
            if value is not MISSING:
                result[key] = value
        return result


def _pair_order(ranks, a, b):
    if a not in ranks or b not in ranks:
        return None
    return ranks[a] < ranks[b]


def _merge_slots(engine, base, left, right):
    if any(len(slots) != len(set(slots)) for slots in (base, left, right)):
        engine.conflict(("slots",), "duplicate-slot-descriptors-are-ambiguous")
        return base
    if max(map(len, (base, left, right))) > MAX_MERGE_SLOTS:
        raise SequenceLimitError("Slot order merge exceeds bounded pairwise work")
    sets = tuple(set(item) for item in (base, left, right))
    kept = []
    for key in sorted(sets[0] | sets[1] | sets[2]):
        if engine.value(("slots", *key), *(key in item for item in sets)):
            kept.append(key)
    if len(kept) > MAX_MERGE_SLOTS:
        raise SequenceLimitError("Merged slot order exceeds bounded pairwise work")
    ranks = tuple({key: index for index, key in enumerate(items)} for items in (base, left, right))
    edges = [[] for _ in kept]
    indegrees = [0] * len(kept)
    # Every pair gets a three-way precedence decision. Two independent
    # insertions with no shared precedence use a lexical stable tiebreaker.
    for i, first in enumerate(kept):
        for j in range(i + 1, len(kept)):
            second = kept[j]
            a, b, c = (_pair_order(rank, first, second) for rank in ranks)
            if b is None:
                selected = a if c is None else c
            elif c is None:
                selected = b
            elif b == c:
                selected = b
            elif a is None:
                engine.conflict(("slot_order", *first, *second), "concurrent-incompatible-order", a, b, c)
                selected = b
            else:
                selected = engine.value(("slot_order", *first, *second), a, b, c)
            if selected is None:
                continue
            earlier, later = (i, j) if selected else (j, i)
            edges[earlier].append(later)
            indegrees[later] += 1
    available = [index for index, degree in enumerate(indegrees) if degree == 0]
    heapq.heapify(available)
    order = []
    while available:
        index = heapq.heappop(available)
        order.append(kept[index])
        for following in edges[index]:
            indegrees[following] -= 1
            if indegrees[following] == 0:
                heapq.heappush(available, following)
    if len(order) != len(kept):
        engine.conflict(("slot_order",), "merged-precedence-cycle")
        return tuple(kept)
    return tuple(order)


def _merge_tempo(engine, base, left, right):
    path = ("tempo",)
    # Changing ticks-per-quarter changes the meaning of every tick. Do
    # not independently merge another branch's point edits across clocks.
    if len({item["ticks_per_quarter"] for item in (base, left, right)}) > 1:
        return engine.value(path, base, left, right)
    maps = tuple({point["tick"]: point for point in item["points"]}
                 for item in (base, left, right))
    points = engine.keyed((*path, "points"), *maps, callback=engine.fields)
    return {"ticks_per_quarter": base["ticks_per_quarter"],
            "points": [points[tick] for tick in sorted(points)]}


def _merge_semantics(engine, base, left, right):
    result = {
        "sample_rate": engine.value(("sample_rate",), *(item["sample_rate"] for item in (base, left, right))),
        "format": engine.fields(("format",), *(item["format"] for item in (base, left, right))),
        "arrangement": engine.fields(("arrangement",), *(item["arrangement"] for item in (base, left, right))),
        "tempo": _merge_tempo(engine, *(item["tempo"] for item in (base, left, right))),
        "slots": _merge_slots(engine, *(item["slots"] for item in (base, left, right))),
    }

    def source(path, a, b, c):
        return engine.fields(path, a, b, c, groups=(("wav_sha256", "pcm_sha256"),))

    result["sources"] = engine.keyed(("sources",), *(item["sources"] for item in (base, left, right)),
                                     callback=source)

    def pattern(path, a, b, c):
        fields = tuple({key: value for key, value in item.items() if key != "steps"}
                       for item in (a, b, c))
        merged = engine.fields(path, *fields, groups=(("swing_grid_ticks", "swing_ppm"),))
        merged["steps"] = engine.keyed((*path, "steps"), a["steps"], b["steps"], c["steps"],
                                       callback=engine.fields)
        return merged

    result["patterns"] = engine.keyed(("patterns",), *(item["patterns"] for item in (base, left, right)),
                                      callback=pattern)
    result["placements"] = engine.keyed(("placements",), *(item["placements"] for item in (base, left, right)),
                                        callback=engine.fields)
    return result


def _materialize(engine, merged):
    slots = merged["slots"]
    slot_indices = {slot: index for index, slot in enumerate(slots)}
    patterns = []
    for pattern_id, pattern in sorted(merged["patterns"].items()):
        record = {key: value for key, value in pattern.items() if key != "steps"}
        steps = []
        for step_id, step in sorted(pattern["steps"].items()):
            value = dict(step)
            target = value.pop("target")
            if target not in slot_indices:
                engine.conflict(("patterns", pattern_id, "steps", step_id, "target"),
                                "merged-step-references-removed-slot")
                continue
            value["slice_index"] = slot_indices[target]
            steps.append(value)
        record["steps"] = steps
        patterns.append(record)
    if engine.total:
        return None, None
    # Import the schema constant through the same serialization layer
    # used by ordinary projects, rather than a parallel dataclass parser.
    from .sample_bank_project import SCHEMA
    from .sample_bank_sequence_io import SCHEMA as ARRANGEMENT_SCHEMA
    raw = {
        "schema": SCHEMA, "sample_rate": merged["sample_rate"],
        "format": merged["format"],
        "sources": [value for _, value in sorted(merged["sources"].items())],
        "slices": [_slot_record(slot) for slot in slots],
        "arrangement": {
            "schema": ARRANGEMENT_SCHEMA,
            **merged["arrangement"],
            "tempo": merged["tempo"],
            "patterns": patterns,
            "placements": [value for _, value in sorted(merged["placements"].items())],
        },
    }
    try:
        project = parse_project(canonical_bytes(raw))
        schedule = compile_sequence(project.arrangement, sample_rate=project.sample_rate,
                                    source_channels=1, slice_lengths=tuple(slot.span.frames for slot in project.slices))
        if schedule.output_frames * schedule.channels * 4 > MAX_BANK_OUTPUT_BYTES:
            raise SequenceLimitError("Merged output exceeds bank PCM budget")
        return project, schedule_sha256(schedule)
    except ValueError as exc:
        engine.conflict(("project",), "combined-project-invalid", left=str(exc)[:500])
        return None, None


@dataclass(frozen=True, slots=True)
class MergeResult:
    project: BankProject | None
    report: dict

    @property
    def clean(self):
        return self.project is not None


def merge_projects(base: BankProject, left: BankProject, right: BankProject, *,
                   expected_base_sha256: str | None = None,
                   expected_left_sha256: str | None = None,
                   expected_right_sha256: str | None = None,
                   expected_result_sha256: str | None = None) -> MergeResult:
    """Merge disjoint edits or return explicit conflicts with no partial project."""
    digests = tuple(project_sha256(project) for project in (base, left, right))
    for name, actual, expected in zip(("Base", "Left", "Right"), digests,
                                     (expected_base_sha256, expected_left_sha256, expected_right_sha256)):
        if expected is not None and actual != validate_digest(expected):
            raise SequenceError(f"{name} project SHA-256 mismatch")
    if expected_result_sha256 is not None:
        validate_digest(expected_result_sha256)
    engine = _Merge()
    merged = _merge_semantics(engine, *(_semantic(project) for project in (base, left, right)))
    project, clock = (None, None) if engine.total else _materialize(engine, merged)
    result_digest = None if project is None else project_sha256(project)
    if expected_result_sha256 is not None and result_digest != expected_result_sha256:
        raise SequenceError("Merged project SHA-256 mismatch")
    report = {
        "schema": "sonumio-sample-bank-merge-v1",
        "base_sha256": digests[0], "left_sha256": digests[1], "right_sha256": digests[2],
        "result_sha256": result_digest, "declared_clock_sha256": clock,
        "clean": project is not None,
        "conflict_count": engine.total, "conflicts": engine.conflicts,
        "conflicts_truncated": engine.total > len(engine.conflicts),
        "source_audio_verified": False, "audio_rendered": False,
    }
    report["receipt_sha256"] = sha256(canonical_bytes(report)).hexdigest()
    return MergeResult(project, report)
