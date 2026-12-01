"""Checksum-guarded, non-destructive edits to portable instrument projects.

An edit document contains bounded, explicitly typed operations. A private
transaction draft permits related bank/score changes without exposing a
partially valid project. The final model and voice compiler must accept the
whole transaction before publication. Source PCM identities never change.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path

from .errors import AudioIntegrityError, AudioLimitError
from .sample_instrument_bundle import VerifiedInstrumentBundle, publish_instrument_bundle
from .sample_instrument_expression import MAX_SCORE_CURVE_POINTS
from .sample_instrument_io import (InstrumentProject, parse_lane, parse_note, parse_options,
                                  parse_part, parse_program, parse_zone)
from .sample_instrument_model import (MAX_CONTROL_LANES, MAX_CONTROL_POINTS, MAX_INSTRUMENT_NOTES,
    MAX_INSTRUMENT_ZONES, MAX_INSTRUMENTS, MAX_TOTAL_ZONES, InstrumentBank, InstrumentScore,
    PerformanceLane, PerformancePoint)
from .sample_instrument_note_edit import (HumanizeNotes, QuantizeNotes, ScaleNoteTiming, arpeggiate_chord,
    duplicate_notes, humanize_notes, legato_notes, quantize_notes, scale_note_timing, scale_note_velocity,
    shift_notes, transpose_notes)
from .sample_instrument_timeline import convert_instrument_ppq, delete_score_ticks, extract_score_ticks, insert_score_ticks
from .sample_sequence import MAX_FRAMES, MAX_TICKS, SequenceError, _integer, _label
from .sample_sequence_io import _array, _object, _parse_tempo
from .sample_sequence_project import _decode, _json, _sha

FORMAT = "sonumio-instrument-edits-v1"
MAX_EDIT_BYTES = 512 * 1024
MAX_OPERATIONS = 512
MAX_TRANSACTION_WORK = 2_000_000

NOTE_CHANGES = {"part", "start_tick", "stop_tick", "key", "velocity", "gain", "pan", "chance_per_mille", "curves"}
PART_CHANGES = {"program", "gain", "pan", "transpose", "muted"}
PROGRAM_CHANGES = {"gain", "velocity_exponent", "bend_range_cents", "key_tuning_cents"}
ZONE_CHANGES = {"source", "start", "stop", "root_note", "key_low", "key_high", "velocity_low", "velocity_high",
                "tuning_cents", "gain", "pan", "envelope", "loop", "alternate_group", "reverse", "interpolation", "trigger", "choke_group", "choke_fade"}


@dataclass(frozen=True, slots=True)
class InstrumentEditResult:
    project: InstrumentProject
    previous_sha256: str
    operations: int
    operation_types: tuple[str, ...]
    timeline_reports: tuple[dict, ...]

    @property
    def changed(self) -> bool:
        return self.project.sha256 != self.previous_sha256

    def as_dict(self) -> dict:
        return {"protocol": "sonumio-instrument-edit-result-v1", "previous_sha256": self.previous_sha256,
                "project_sha256": self.project.sha256, "changed": self.changed, "operations": self.operations,
                "operation_types": list(self.operation_types), "timeline_edits": list(self.timeline_reports),
                "source_identities_unchanged": True, "source_pcm_mutated": False, "pcm_rendered": False,
                "note_identity_changes_can_change_probability": True}


def _fields(raw: object, allowed: set[str], label: str) -> dict:
    fields = _object(raw, set(), allowed, label)
    if not fields:
        raise SequenceError(f"{label} must not be empty")
    return fields


def _name_list(raw: object, label: str = "note names") -> tuple[str, ...]:
    names = tuple(_array(raw, MAX_INSTRUMENT_NOTES, label))
    if not names or any(type(name) is not str for name in names) or len(set(names)) != len(names):
        raise SequenceError(f"{label} must be unique and nonempty")
    for name in names:
        _label(name, label)
    return names


def _find(mapping: dict, name: str, label: str):
    _label(name, label)
    if name not in mapping:
        raise SequenceError(f"unknown {label}: {name}")
    return mapping[name]


def _add(mapping: dict, name, value, label: str) -> None:
    if name in mapping:
        raise SequenceError(f"duplicate {label}")
    mapping[name] = value


def _rename(mapping: dict, old: str, new: str, label: str):
    value = _find(mapping, old, label)
    _label(new, f"new {label}")
    if new in mapping:
        raise SequenceError(f"new {label} already exists")
    # Preserve authored table ordering; names, not dictionary insertion
    # changes, control stable round-robin/note ordering in the compiler.
    return {new if key == old else key: replace(value, name=new) if key == old else item
            for key, item in mapping.items()}


class _Draft:
    def __init__(self, project: InstrumentProject) -> None:
        self.assets = project.bank.assets
        self.programs = {program.name: program for program in project.bank.programs}
        self.parts = {part.name: part for part in project.score.parts}
        self.notes = {note.name: note for note in project.score.notes}
        self.controls = {(lane.part, lane.control): lane for lane in project.score.controls}
        self.tempo = project.score.tempo
        self.length_ticks = project.score.length_ticks
        self.tail_frames = project.score.tail_frames
        self.seed = project.score.seed
        self.options = project.options
        self.reports: list[dict] = []
        self.work = 0

    def score(self) -> InstrumentScore:
        return InstrumentScore(self.tempo, self.length_ticks, tuple(self.parts.values()), tuple(self.notes.values()),
                               tuple(self.controls.values()), self.tail_frames, self.seed)

    def set_score(self, score: InstrumentScore) -> None:
        self.parts = {part.name: part for part in score.parts}
        self.notes = {note.name: note for note in score.notes}
        self.controls = {(lane.part, lane.control): lane for lane in score.controls}
        self.tempo, self.length_ticks, self.tail_frames, self.seed = score.tempo, score.length_ticks, score.tail_frames, score.seed

    def project(self) -> InstrumentProject:
        return InstrumentProject(InstrumentBank(self.assets, tuple(self.programs.values())), self.score(), self.options)

    def check_budget(self) -> None:
        zone_count = sum(len(program.zones) for program in self.programs.values())
        control_count = sum(len(lane.points) for lane in self.controls.values())
        curve_count = sum(len(curve.points) for note in self.notes.values() for curve in note.curves)
        if (len(self.programs) > MAX_INSTRUMENTS or len(self.parts) > MAX_INSTRUMENTS
                or len(self.notes) > MAX_INSTRUMENT_NOTES or len(self.controls) > MAX_CONTROL_LANES
                or zone_count > MAX_TOTAL_ZONES or control_count > MAX_CONTROL_POINTS
                or curve_count > MAX_SCORE_CURVE_POINTS):
            raise AudioLimitError("instrument transaction exceeds draft table limits")
        self.work += 1 + len(self.notes) + control_count + zone_count + curve_count
        if self.work > MAX_TRANSACTION_WORK:
            raise AudioLimitError("instrument transaction exceeds aggregate edit work")

    def note_op(self, kind: str, obj: dict) -> None:
        if kind == "add-note":
            row = _object(obj, {"op", "note"}, set(), kind)
            note = parse_note(row["note"])
            _add(self.notes, note.name, note, "note")
        elif kind == "update-note":
            row = _object(obj, {"op", "name", "changes"}, set(), kind)
            note = _find(self.notes, row["name"], "note")
            self.notes[note.name] = parse_note({**_decode(_json(asdict(note))), **_fields(row["changes"], NOTE_CHANGES, "note changes")})
        elif kind == "rename-note":
            row = _object(obj, {"op", "name", "new_name"}, set(), kind)
            self.notes = _rename(self.notes, row["name"], row["new_name"], "note")
        elif kind == "remove-notes":
            row = _object(obj, {"op", "names"}, set(), kind)
            for name in _name_list(row["names"]):
                _find(self.notes, name, "note")
                del self.notes[name]
        else:
            raise SequenceError("unsupported note edit")

    def part_op(self, kind: str, obj: dict) -> None:
        if kind == "add-part":
            row = _object(obj, {"op", "part"}, set(), kind)
            part = parse_part(row["part"])
            _add(self.parts, part.name, part, "part")
        elif kind == "update-part":
            row = _object(obj, {"op", "name", "changes"}, set(), kind)
            part = _find(self.parts, row["name"], "part")
            self.parts[part.name] = replace(part, **_fields(row["changes"], PART_CHANGES, "part changes"))
        elif kind == "rename-part":
            row = _object(obj, {"op", "name", "new_name"}, set(), kind)
            old, new = row["name"], row["new_name"]
            self.parts = _rename(self.parts, old, new, "part")
            self.notes = {name: replace(note, part=new) if note.part == old else note for name, note in self.notes.items()}
            self.controls = {(new if part == old else part, control): replace(lane, part=new) if part == old else lane
                             for (part, control), lane in self.controls.items()}
        elif kind == "remove-part":
            row = _object(obj, {"op", "name"}, {"cascade"}, kind)
            part = _find(self.parts, row["name"], "part")
            cascade = row.get("cascade", False)
            if type(cascade) is not bool:
                raise SequenceError("cascade must be boolean")
            notes = tuple(name for name, note in self.notes.items() if note.part == part.name)
            lanes = tuple(key for key in self.controls if key[0] == part.name)
            if (notes or lanes) and not cascade:
                raise SequenceError("part still contains notes or controls; cascade must be explicit")
            for name in notes:
                del self.notes[name]
            for key in lanes:
                del self.controls[key]
            del self.parts[part.name]
        else:
            raise SequenceError("unsupported part edit")

    def program_op(self, kind: str, obj: dict) -> None:
        if kind == "add-program":
            row = _object(obj, {"op", "program"}, set(), kind)
            program = parse_program(row["program"])
            _add(self.programs, program.name, program, "program")
        elif kind == "update-program":
            row = _object(obj, {"op", "name", "changes"}, set(), kind)
            program = _find(self.programs, row["name"], "program")
            changes = _fields(row["changes"], PROGRAM_CHANGES, "program changes")
            if "key_tuning_cents" in changes:
                changes = {**changes, "key_tuning_cents": tuple(_array(changes["key_tuning_cents"], 128, "key tuning offsets"))}
            self.programs[program.name] = replace(program, **changes)
        elif kind == "rename-program":
            row = _object(obj, {"op", "name", "new_name"}, set(), kind)
            old, new = row["name"], row["new_name"]
            self.programs = _rename(self.programs, old, new, "program")
            self.parts = {name: replace(part, program=new) if part.program == old else part for name, part in self.parts.items()}
        elif kind == "remove-program":
            row = _object(obj, {"op", "name"}, set(), kind)
            program = _find(self.programs, row["name"], "program")
            if any(part.program == program.name for part in self.parts.values()):
                raise SequenceError("program is still assigned to a part")
            del self.programs[program.name]
        else:
            raise SequenceError("unsupported program edit")

    def zone_op(self, kind: str, obj: dict) -> None:
        required = {"op", "program"}
        if kind == "add-zone":
            row = _object(obj, required | {"zone"}, set(), kind)
        elif kind == "update-zone":
            row = _object(obj, required | {"name", "changes"}, set(), kind)
        elif kind == "rename-zone":
            row = _object(obj, required | {"name", "new_name"}, set(), kind)
        else:
            row = _object(obj, required | {"name"}, set(), kind)
        program = _find(self.programs, row["program"], "program")
        zones = {zone.name: zone for zone in program.zones}
        if kind == "add-zone":
            zone = parse_zone(row["zone"])
            _add(zones, zone.name, zone, "zone")
        elif kind == "update-zone":
            zone = _find(zones, row["name"], "zone")
            fields = _fields(row["changes"], ZONE_CHANGES, "zone changes")
            zones[zone.name] = parse_zone({**asdict(zone), **fields})
        elif kind == "rename-zone":
            zones = _rename(zones, row["name"], row["new_name"], "zone")
        elif kind == "remove-zone":
            zone = _find(zones, row["name"], "zone")
            del zones[zone.name]
        else:
            raise SequenceError("unsupported zone edit")
        # A program remains locally valid; to replace its final zone, add
        # the replacement before removing the original in the transaction.
        self.programs[program.name] = replace(program, zones=tuple(zones.values()))

    def control_op(self, kind: str, obj: dict) -> None:
        if kind == "put-control":
            row = _object(obj, {"op", "lane"}, set(), kind)
            lane = parse_lane(row["lane"])
            self.controls[(lane.part, lane.control)] = lane
            return
        required = {"op", "part", "control"}
        if kind == "remove-control":
            row = _object(obj, required, set(), kind)
        elif kind == "set-control-point":
            row = _object(obj, required | {"tick", "value"}, set(), kind)
        else:
            row = _object(obj, required | {"tick"}, set(), kind)
        _label(row["part"], "control part")
        _label(row["control"], "control kind")
        key = (row["part"], row["control"])
        lane = self.controls.get(key)
        if kind == "remove-control":
            if lane is None:
                raise SequenceError("unknown control lane")
            del self.controls[key]
            return
        _integer(row["tick"], "control tick", 0, MAX_TICKS)
        points = {} if lane is None else {point.tick: point for point in lane.points}
        if kind == "set-control-point":
            point = PerformancePoint(row["tick"], row["value"])
            points[point.tick] = point
        elif kind == "remove-control-point":
            if row["tick"] not in points:
                raise SequenceError("unknown control point")
            del points[row["tick"]]
        else:
            raise SequenceError("unsupported control edit")
        if points:
            self.controls[key] = PerformanceLane(key[0], key[1], tuple(points[tick] for tick in sorted(points)))
        else:
            del self.controls[key]

    def transform_op(self, kind: str, obj: dict) -> None:
        score = self.score()
        required = {"op", "names"}
        if kind == "quantize-notes":
            row = _object(obj, required | {"settings"}, set(), kind)
            cfg = QuantizeNotes(**_object(row["settings"], {"grid_ticks"}, {"origin_tick", "strength_per_mille", "mode", "boundary"}, "quantize settings"))
            result = quantize_notes(score, _name_list(row["names"]), cfg)
        elif kind == "shift-notes":
            row = _object(obj, required | {"offset_ticks"}, {"boundary"}, kind)
            result = shift_notes(score, _name_list(row["names"]), row["offset_ticks"], boundary=row.get("boundary", "reject"))
        elif kind == "transpose-notes":
            row = _object(obj, required | {"semitones"}, {"boundary"}, kind)
            result = transpose_notes(score, _name_list(row["names"]), row["semitones"], boundary=row.get("boundary", "reject"))
        elif kind == "scale-timing":
            row = _object(obj, required | {"settings"}, set(), kind)
            cfg = ScaleNoteTiming(**_object(row["settings"], {"numerator", "denominator"}, {"origin_tick", "mode", "boundary"}, "timing scale settings"))
            result = scale_note_timing(score, _name_list(row["names"]), cfg)
        elif kind == "scale-velocity":
            row = _object(obj, required, {"numerator", "denominator", "offset", "boundary"}, kind)
            result = scale_note_velocity(score, _name_list(row["names"]), **{key: value for key, value in row.items() if key not in required})
        elif kind == "humanize-notes":
            row = _object(obj, required | {"settings"}, set(), kind)
            cfg = HumanizeNotes(**_object(row["settings"], {"seed"}, {"max_shift_ticks", "max_duration_ticks", "max_velocity", "boundary"}, "humanize settings"))
            result = humanize_notes(score, _name_list(row["names"]), cfg)
        elif kind == "duplicate-notes":
            row = _object(obj, required | {"prefix", "offset_ticks"}, {"part", "repeats"}, kind)
            result = duplicate_notes(score, _name_list(row["names"]), row["prefix"], row["offset_ticks"], part=row.get("part"), repeats=row.get("repeats", 1))
        elif kind == "legato-notes":
            row = _object(obj, required, {"gap_ticks", "include_unselected_boundaries"}, kind)
            result = legato_notes(score, _name_list(row["names"]), **{key: value for key, value in row.items() if key not in required})
        elif kind == "arpeggiate-chord":
            row = _object(obj, required | {"step_ticks", "gate_ticks"}, {"direction", "start_tick"}, kind)
            result = arpeggiate_chord(score, _name_list(row["names"]), **{key: value for key, value in row.items() if key not in required})
        else:
            raise SequenceError("unsupported note transformation")
        self.set_score(result)

    def timeline_op(self, kind: str, obj: dict) -> None:
        score = self.score()
        if kind == "insert-ticks":
            row = _object(obj, {"op", "at", "ticks"}, {"crossing"}, kind)
            result = insert_score_ticks(score, row["at"], row["ticks"], crossing=row.get("crossing", "reject"))
        elif kind == "delete-ticks":
            row = _object(obj, {"op", "start", "stop"}, {"crossing"}, kind)
            result = delete_score_ticks(score, row["start"], row["stop"], crossing=row.get("crossing", "reject"))
        elif kind == "extract-ticks":
            row = _object(obj, {"op", "start", "stop"}, {"crossing", "tail_frames"}, kind)
            result = extract_score_ticks(score, row["start"], row["stop"], crossing=row.get("crossing", "reject"), tail_frames=row.get("tail_frames", 0))
        else:
            row = _object(obj, {"op", "ppq"}, {"allow_rounding"}, kind)
            result = convert_instrument_ppq(score, row["ppq"], allow_rounding=row.get("allow_rounding", False))
        self.set_score(result.score)
        self.reports.append(result.as_dict())

    def apply(self, raw: object) -> str:
        if type(raw) is not dict or type(raw.get("op")) is not str:
            raise SequenceError("expected typed instrument edit operation")
        kind = raw["op"]
        if kind in ("add-note", "update-note", "rename-note", "remove-notes"):
            self.note_op(kind, raw)
        elif kind in ("add-part", "update-part", "rename-part", "remove-part"):
            self.part_op(kind, raw)
        elif kind in ("add-program", "update-program", "rename-program", "remove-program"):
            self.program_op(kind, raw)
        elif kind in ("add-zone", "update-zone", "rename-zone", "remove-zone"):
            self.zone_op(kind, raw)
        elif kind in ("put-control", "remove-control", "set-control-point", "remove-control-point"):
            self.control_op(kind, raw)
        elif kind in ("quantize-notes", "shift-notes", "transpose-notes", "scale-timing", "scale-velocity",
                      "humanize-notes", "duplicate-notes", "legato-notes", "arpeggiate-chord"):
            self.transform_op(kind, raw)
        elif kind in ("insert-ticks", "delete-ticks", "extract-ticks", "convert-ppq"):
            self.timeline_op(kind, raw)
        elif kind == "set-tempo":
            row = _object(raw, {"op", "tempo"}, set(), kind)
            self.tempo = _parse_tempo(row["tempo"])
        elif kind == "set-score":
            row = _object(raw, {"op", "changes"}, set(), kind)
            fields = _fields(row["changes"], {"length_ticks", "tail_frames", "seed"}, "score changes")
            bounds = {"length_ticks": (1, MAX_TICKS), "tail_frames": (0, MAX_FRAMES), "seed": (0, 2**64 - 1)}
            for name, value in fields.items():
                _integer(value, name, *bounds[name])
                setattr(self, name, value)
        elif kind == "set-options":
            row = _object(raw, {"op", "changes"}, set(), kind)
            fields = _fields(row["changes"], {"sample_rate", "channels", "master_gain", "allow_unmapped"}, "option changes")
            self.options = parse_options({**asdict(self.options), **fields})
        else:
            raise SequenceError(f"unknown instrument edit operation: {kind}")
        self.check_budget()
        return kind


def apply_instrument_edits(project: InstrumentProject, data: bytes) -> InstrumentEditResult:
    if type(project) is not InstrumentProject:
        raise SequenceError("expected InstrumentProject")
    if type(data) is not bytes or not 1 <= len(data) <= MAX_EDIT_BYTES:
        raise AudioLimitError("instrument edit document exceeds byte bounds")
    obj = _object(_decode(data), {"format", "expected_sha256", "operations"}, set(), "instrument edits")
    if obj["format"] != FORMAT:
        raise SequenceError("unsupported instrument edit format")
    _sha(obj["expected_sha256"])
    previous = project.sha256
    if previous != obj["expected_sha256"]:
        raise AudioIntegrityError("instrument edit base project digest mismatch")
    operations = _array(obj["operations"], MAX_OPERATIONS, "instrument edit operations")
    if not operations:
        raise SequenceError("instrument edit transaction cannot be empty")
    draft = _Draft(project)
    kinds = tuple(draft.apply(operation) for operation in operations)
    updated = draft.project()
    if updated.bank.assets != project.bank.assets:
        raise AudioIntegrityError("metadata edit unexpectedly changed source identities")
    return InstrumentEditResult(updated, previous, len(kinds), kinds, tuple(draft.reports))


def publish_instrument_edits(path: str | Path, bundle: VerifiedInstrumentBundle, data: bytes, *,
                             expected_sha256: str | None = None, overwrite: bool = False) -> tuple[InstrumentEditResult, VerifiedInstrumentBundle]:
    if type(bundle) is not VerifiedInstrumentBundle:
        raise SequenceError("expected verified instrument bundle")
    result = apply_instrument_edits(bundle.project, data)
    verified = publish_instrument_bundle(path, result.project, bundle.sources,
                                         expected_sha256=expected_sha256, overwrite=overwrite)
    return result, verified
