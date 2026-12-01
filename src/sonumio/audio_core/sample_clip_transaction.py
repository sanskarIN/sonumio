"""Checksum-guarded all-or-nothing edits of portable frame-domain sessions."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path

from .errors import AudioIntegrityError, AudioLimitError
from .sample_asset_identity import _decode, _json, _sha
from .sample_sequence import SequenceError, _integer, _label
from .sample_sequence_io import _object, _array
from .sample_clip_model import ClipRegion, ClipSession
from .sample_clip_io import (VerifiedClipBundle, parse_clip, parse_track, session_sha256,
    publish_clip_bundle)
from .sample_clip_edit import (move_clip, slip_clip, trim_clip, split_clip, duplicate_clip,
    delete_clip, insert_silence, ripple_delete, extract_region, crossfade_clips)

FORMAT = "sonumio-frame-clip-edits-v1"
MAX_TRANSACTION_BYTES = 1024 * 1024
MAX_OPERATIONS = 128


@dataclass(frozen=True, slots=True)
class EditReceipt:
    index: int
    operation: str
    before: str
    after: str


@dataclass(frozen=True, slots=True)
class ClipEditResult:
    session: ClipSession
    initial_sha256: str
    final_sha256: str
    operations: tuple[EditReceipt, ...]

    def as_dict(self):
        return {"protocol": FORMAT, "initial_sha256": self.initial_sha256, "final_sha256": self.final_sha256,
                "operations": [asdict(row) for row in self.operations], "source_pcm_modified": False}


def _find(items, name, kind):
    _label(name, kind)
    for item in items:
        if item.name == name:
            return item
    raise SequenceError("unknown " + kind)


def _named_replace(items, name, value):
    return tuple(value if x.name == name else x for x in items)


def _apply(session: ClipSession, raw: object) -> tuple[str, ClipSession]:
    if type(raw) is not dict or type(raw.get("op")) is not str:
        raise SequenceError("clip operation requires an op identifier")
    op = raw["op"]
    def fields(required=(), optional=()):
        return _object(raw, {"op", *required}, set(optional), "clip edit " + op)
    if op == "add-clip":
        row = fields(("clip",))
        return op, replace(session, clips=(*session.clips, parse_clip(row["clip"])))
    if op == "replace-clip":
        row = fields(("clip",)); clip = parse_clip(row["clip"])
        _find(session.clips, clip.name, "clip")
        return op, replace(session, clips=_named_replace(session.clips, clip.name, clip))
    if op == "delete-clip":
        row = fields(("name",))
        return op, delete_clip(session, row["name"])
    if op == "split-clip":
        row = fields(("name", "frame", "right_name"))
        return op, split_clip(session, row["name"], row["frame"], row["right_name"])
    if op == "move-clip":
        row = fields(("name", "start"), ("track",))
        return op, move_clip(session, row["name"], row["start"], row.get("track"))
    if op == "slip-clip":
        row = fields(("name", "source_start"))
        return op, slip_clip(session, row["name"], row["source_start"])
    if op == "trim-clip":
        row = fields(("name", "start", "stop"))
        return op, trim_clip(session, row["name"], ClipRegion(row["start"], row["stop"]))
    if op == "duplicate-clip":
        row = fields(("name", "destination", "start"), ("track",))
        return op, duplicate_clip(session, row["name"], row["destination"], row["start"], row.get("track"))
    if op == "crossfade":
        row = fields(("left", "right", "frames"), ("shape",))
        return op, crossfade_clips(session, row["left"], row["right"], row["frames"], shape=row.get("shape", "equal-power"))
    if op == "ripple-delete":
        row = fields(("start", "stop"))
        return op, ripple_delete(session, ClipRegion(row["start"], row["stop"]))
    if op == "extract-region":
        row = fields(("start", "stop"))
        return op, extract_region(session, ClipRegion(row["start"], row["stop"]))
    if op == "insert-silence":
        row = fields(("frame", "count"))
        return op, insert_silence(session, row["frame"], row["count"])
    if op in ("add-track", "replace-track"):
        row = fields(("track",)); track = parse_track(row["track"])
        if op == "add-track":
            tracks = (*session.tracks, track)
        else:
            _find(session.tracks, track.name, "track")
            tracks = _named_replace(session.tracks, track.name, track)
        return op, replace(session, tracks=tracks)
    if op == "remove-track":
        row = fields(("name",), ("remove_clips",)); name = row["name"]
        _find(session.tracks, name, "track")
        policy = row.get("remove_clips", False)
        if type(policy) is not bool:
            raise SequenceError("remove_clips must be Boolean")
        if not policy and any(c.track == name for c in session.clips):
            raise SequenceError("track has clips; explicit removal permission required")
        return op, replace(session, tracks=tuple(t for t in session.tracks if t.name != name),
                           clips=tuple(c for c in session.clips if c.track != name))
    if op == "rename-track":
        row = fields(("name", "destination")); track = _find(session.tracks, row["name"], "track")
        tracks = _named_replace(session.tracks, track.name, replace(track, name=row["destination"]))
        clips = tuple(replace(c, track=row["destination"]) if c.track == track.name else c for c in session.clips)
        return op, replace(session, tracks=tracks, clips=clips)
    if op == "master-gain":
        row = fields(("gain",))
        return op, replace(session, master_gain=row["gain"])
    from .sample_clip_extended_edits import apply_extended_operation
    extended = apply_extended_operation(session, raw)
    if extended is not None:
        return op, extended
    raise SequenceError("unsupported clip operation: " + op)


def encode_edit_plan(expected_session_sha256: str, operations: list[dict]) -> bytes:
    _sha(expected_session_sha256)
    data = _json({"format": FORMAT, "expected_session_sha256": expected_session_sha256, "operations": operations})
    if len(data) > MAX_TRANSACTION_BYTES:
        raise AudioLimitError("clip edit plan exceeds byte limit")
    return data


def apply_clip_edits(session: ClipSession, data: bytes) -> ClipEditResult:
    if type(session) is not ClipSession:
        raise SequenceError("expected clip session")
    if type(data) is not bytes or not 1 <= len(data) <= MAX_TRANSACTION_BYTES:
        raise AudioLimitError("invalid clip transaction byte count")
    obj = _object(_decode(data), {"format", "expected_session_sha256", "operations"}, set(), "clip transaction")
    if obj["format"] != FORMAT:
        raise SequenceError("unsupported clip transaction format")
    _sha(obj["expected_session_sha256"])
    initial = session_sha256(session)
    if initial != obj["expected_session_sha256"]:
        raise AudioIntegrityError("clip session revision changed")
    rows = _array(obj["operations"], MAX_OPERATIONS, "clip operations")
    if not rows:
        raise SequenceError("clip transaction cannot be empty")
    working = session
    last = initial
    receipts = []
    for index, row in enumerate(rows):
        op, working = _apply(working, row)
        current = session_sha256(working)
        receipts.append(EditReceipt(index, op, last, current))
        last = current
    return ClipEditResult(working, initial, last, tuple(receipts))


def publish_clip_edits(path: str | Path, bundle: VerifiedClipBundle, data: bytes, *,
                       expected_archive_sha256: str, expected_output_sha256: str | None = None,
                       overwrite: bool = False) -> tuple[ClipEditResult, VerifiedClipBundle]:
    if type(bundle) is not VerifiedClipBundle:
        raise SequenceError("expected verified clip bundle")
    _sha(expected_archive_sha256)
    if bundle.archive_sha256 != expected_archive_sha256:
        raise AudioIntegrityError("clip archive revision changed")
    result = apply_clip_edits(bundle.session, data)
    verified = publish_clip_bundle(path, result.session, bundle.sources, overwrite=overwrite,
                                   expected_sha256=expected_output_sha256)
    return result, verified
