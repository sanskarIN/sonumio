"""Semantic mixer comparison and conservative three-way collaboration.

Track identities and captured input PCM are immutable during collaboration.
Bus and send identities are semantic keys, while insert-chain order is
audible and must be treated atomically. Conflicting edits never produce
a partial or implicitly repaired mixer graph.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

from .errors import AudioContractError
from .sample_bank_collaboration import _Diff, _Merge, MISSING
from .sample_bank_mixer import MixPlan, compile_mix
from .sample_bank_mixer_io import (
    SCHEMA, mix_plan_record, mix_plan_sha256, parse_mix_plan,
)
from .sample_bank_sequence import SequenceError
from .sample_bank_sequence_io import canonical_bytes, validate_digest


def _semantic(plan):
    if type(plan) is not MixPlan:
        raise SequenceError("Expected mixer plan")
    raw = mix_plan_record(plan)
    def node(value):
        item = dict(value)
        item["sends"] = {send["bus_id"]: send for send in item["sends"]}
        return item
    return {
        "geometry": {key: raw[key] for key in (
            "sample_rate", "frames", "channels", "archive_sha256",
        )},
        "format": raw["format"],
        "tracks": {item["source_id"]: node(item) for item in raw["tracks"]},
        "buses": {item["id"]: node(item) for item in raw["buses"]},
    }


def _identity(value):
    return {
        "geometry": value["geometry"],
        "track_pcm": {key: node["pcm_sha256"] for key, node in value["tracks"].items()},
    }


def _diff_curve(engine, path, before, after):
    if before is None or after is None:
        if before != after:
            engine.add(path, "added" if before is None else "removed")
        return
    engine.record(path, {key: before[key] for key in ("before", "after")},
                  {key: after[key] for key in ("before", "after")})
    engine.keyed((*path, "keys"),
                 {key["frame"]: key for key in before["keys"]},
                 {key["frame"]: key for key in after["keys"]})


def _diff_node(engine, path, before, after):
    excluded = {"control", "sends", "inserts"}
    engine.record(path, {key: value for key, value in before.items() if key not in excluded},
                  {key: value for key, value in after.items() if key not in excluded})
    a, b = before["control"], after["control"]
    curves = {"gain_curve", "balance_curve"}
    engine.record((*path, "control"), {key: value for key, value in a.items() if key not in curves},
                  {key: value for key, value in b.items() if key not in curves})
    for field in sorted(curves):
        _diff_curve(engine, (*path, "control", field), a[field], b[field])
    engine.keyed((*path, "sends"), before["sends"], after["sends"])
    if before["inserts"] != after["inserts"]:
        engine.add((*path, "inserts"), "modified", ("ordered_chain",))


def _receipt(body):
    return dict(body, receipt_sha256=sha256(canonical_bytes(body)).hexdigest())


def compare_mix_plans(before: MixPlan, after: MixPlan):
    left, right = _semantic(before), _semantic(after)
    engine = _Diff()
    engine.record(("geometry",), left["geometry"], right["geometry"])
    engine.record(("format",), left["format"], right["format"])
    for name in ("tracks", "buses"):
        engine.keyed((name,), left[name], right[name],
                     callback=lambda path, a, b: _diff_node(engine, path, a, b))
    return _receipt({
        "schema": "sonumio-sample-bank-mix-diff-v1",
        "before_sha256": mix_plan_sha256(before),
        "after_sha256": mix_plan_sha256(after),
        "input_identity_changed": _identity(left) != _identity(right),
        "change_count": engine.total,
        "counts": {key: engine.counts[key] for key in ("added", "removed", "modified")},
        "entries": engine.entries, "truncated": engine.total > len(engine.entries),
        "audio_rendered": False,
    })


def _merge_curve(engine, path, base, left, right):
    if left == right or left == base or right == base:
        return engine.value(path, base, left, right)
    if any(item is None for item in (base, left, right)):
        return engine.value(path, base, left, right)
    boundaries = engine.fields(
        path, *({key: item[key] for key in ("before", "after")}
                for item in (base, left, right)),
    )
    keys = engine.keyed(
        (*path, "keys"), *({key["frame"]: key for key in item["keys"]}
                           for item in (base, left, right)),
        callback=lambda location, a, b, c: engine.fields(location, a, b, c),
    )
    if not keys:
        engine.conflict(path, "merged-automation-has-no-keys", base, left, right)
    return dict(boundaries, keys=[keys[key] for key in sorted(keys)])


def _merge_node(engine, path, base, left, right):
    excluded = {"control", "sends", "inserts"}
    merged = engine.fields(path, *(
        {key: value for key, value in item.items() if key not in excluded}
        for item in (base, left, right)
    ))
    controls = tuple(item["control"] for item in (base, left, right))
    curves = {"gain_curve", "balance_curve"}
    control = engine.fields(
        (*path, "control"), *(
            {key: value for key, value in item.items() if key not in curves}
            for item in controls
        ),
    )
    for field in sorted(curves):
        control[field] = _merge_curve(
            engine, (*path, "control", field), *(item[field] for item in controls),
        )
    sends = engine.keyed(
        (*path, "sends"), *(item["sends"] for item in (base, left, right)),
        callback=lambda location, a, b, c: engine.fields(location, a, b, c),
    )
    # Even disjoint edits to an insert list may change processing order;
    # accept whole-chain changes only when ordinary three-way rules agree.
    inserts = engine.value((*path, "inserts"),
                           *(item["inserts"] for item in (base, left, right)))
    return dict(merged, control=control, sends=sends, inserts=inserts)


def _materialize(base, tracks, buses, fmt):
    def node(value):
        return dict(value, sends=[value["sends"][key] for key in sorted(value["sends"])])
    return parse_mix_plan(canonical_bytes({
        "schema": SCHEMA, **base["geometry"], "format": fmt,
        "tracks": [node(tracks[key]) for key in sorted(tracks)],
        "buses": [node(buses[key]) for key in sorted(buses)],
    }))


@dataclass(frozen=True, slots=True)
class MixMergeResult:
    plan: MixPlan | None
    receipt: dict


def merge_mix_plans(base: MixPlan, left: MixPlan, right: MixPlan, *,
                    expected_base_sha256=None, expected_left_sha256=None,
                    expected_right_sha256=None, expected_result_sha256=None):
    plans = (base, left, right)
    digests = tuple(mix_plan_sha256(plan) for plan in plans)
    for label, actual, expected in zip(
        ("Base", "Left", "Right"), digests,
        (expected_base_sha256, expected_left_sha256, expected_right_sha256),
    ):
        if expected is not None and actual != validate_digest(expected):
            raise SequenceError(f"{label} mixer SHA-256 mismatch")
    if expected_result_sha256 is not None:
        validate_digest(expected_result_sha256)
    a, b, c = map(_semantic, plans)
    engine = _Merge()
    result = None
    if _identity(a) != _identity(b) or _identity(a) != _identity(c):
        engine.conflict(("input_identity",), "captured-input-or-clock-changed",
                        _identity(a), _identity(b), _identity(c))
    else:
        fmt = engine.fields(("format",), a["format"], b["format"], c["format"])
        def node(path, before, first, second):
            return _merge_node(engine, path, before, first, second)
        tracks = engine.keyed(("tracks",), a["tracks"], b["tracks"], c["tracks"], callback=node)
        buses = engine.keyed(("buses",), a["buses"], b["buses"], c["buses"], callback=node)
        if not engine.total:
            try:
                result = _materialize(a, tracks, buses, fmt)
            except (SequenceError, AudioContractError) as exc:
                engine.conflict(("graph",), "merged-graph-invalid", left=str(exc))
    digest = None if result is None else mix_plan_sha256(result)
    if expected_result_sha256 is not None and digest != expected_result_sha256:
        raise SequenceError("Merged mixer SHA-256 mismatch")
    receipt = _receipt({
        "schema": "sonumio-sample-bank-mix-merge-v1",
        "base_sha256": digests[0], "left_sha256": digests[1], "right_sha256": digests[2],
        "result_sha256": digest, "merged": result is not None,
        "conflict_count": engine.total, "conflicts": engine.conflicts,
        "truncated": engine.total > len(engine.conflicts),
        "compiled": None if result is None else compile_mix(result).record(),
        "audio_rendered": False,
    })
    return MixMergeResult(result, receipt)
