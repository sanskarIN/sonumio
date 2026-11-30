"""Semantic and numerical comparison of two verified sample projects.

Manifest differences, scheduled-event differences and PCM differences are
separate evidence. An unchanged schedule is not proof of identical audio:
source PCM, topology, gain or sample-slice geometry can change its waveform.
Conversely, a manifest-only rename need not change the rendered samples.
No files are changed and no perceptual or legal conclusions are inferred.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import math
from typing import Any, Iterable

import numpy as np

from .errors import AudioLimitError
from .sample_project_edit import project_digest
from .sample_sequence import SequenceError
from .sample_sequence_bundle import VerifiedSampleBundle
from .sample_sequence_preview import FrameRegion, PreviewOptions, preview_project
from .sample_sequence_project import SampleProject, _json
from .sample_sequence_tracks import _preflight

MAX_PCM_COMPARISON_SAMPLES = 2_000_000
MAX_DETAILS = 4096


@dataclass(frozen=True, slots=True)
class FieldChange:
    field: str
    before: Any
    after: Any


@dataclass(frozen=True, slots=True)
class EntityChange:
    kind: str
    name: str
    status: str
    fields: tuple[FieldChange, ...]


def _field_changes(before: dict, after: dict, *, excluded: frozenset[str] = frozenset()) -> tuple[FieldChange, ...]:
    return tuple(FieldChange(key, before.get(key), after.get(key))
                 for key in sorted((set(before) | set(after)) - excluded)
                 if before.get(key) != after.get(key))


def _entities(kind: str, before: Iterable, after: Iterable) -> tuple[EntityChange, ...]:
    def index(values):
        return {value.name: asdict(value) for value in values}
    a, b = index(before), index(after)
    result = []
    for name in sorted(set(a) | set(b)):
        if name not in a:
            result.append(EntityChange(kind, name, "added", _field_changes({}, b[name], excluded=frozenset({"name"}))))
        elif name not in b:
            result.append(EntityChange(kind, name, "removed", _field_changes(a[name], {}, excluded=frozenset({"name"}))))
        else:
            fields = _field_changes(a[name], b[name], excluded=frozenset({"name"}))
            if fields:
                result.append(EntityChange(kind, name, "modified", fields))
    return tuple(result)


@dataclass(frozen=True, slots=True)
class ManifestDiff:
    before_sha256: str
    after_sha256: str
    settings: tuple[FieldChange, ...]
    entities: tuple[EntityChange, ...]
    order_changes: tuple[FieldChange, ...]

    @property
    def changed(self) -> bool:
        return self.before_sha256 != self.after_sha256

    def summary(self, *, details: bool = False) -> dict:
        counts = {}
        for entity in self.entities:
            kind = counts.setdefault(entity.kind, {"added": 0, "removed": 0, "modified": 0})
            kind[entity.status] += 1
        result = {"before_sha256": self.before_sha256, "after_sha256": self.after_sha256,
                  "changed": self.changed, "settings_changed": [c.field for c in self.settings],
                  "entity_counts": counts, "table_order_changed": [c.field for c in self.order_changes]}
        if details:
            result["settings"] = [asdict(c) for c in self.settings]
            result["entities"] = [asdict(c) for c in self.entities]
            result["order_changes"] = [asdict(c) for c in self.order_changes]
        return result


def compare_manifests(before: SampleProject, after: SampleProject) -> ManifestDiff:
    if type(before) is not SampleProject or type(after) is not SampleProject:
        raise SequenceError("expected two SampleProject manifests")
    def settings(project):
        return {"sample_rate": project.sample_rate, "channels": project.channels,
                "gain": project.gain, "tail_frames": project.tail_frames,
                "length_ticks": project.sequence.length_ticks, "seed": project.sequence.seed,
                "tempo": asdict(project.sequence.tempo)}
    tables = (("source", before.sources, after.sources), ("track", before.tracks, after.tracks),
              ("pattern", before.sequence.patterns, after.sequence.patterns),
              ("placement", before.sequence.placements, after.sequence.placements))
    entities = tuple(change for kind, a, b in tables for change in _entities(kind, a, b))
    route_before = {r.placement: r.track for r in before.routes}
    route_after = {r.placement: r.track for r in after.routes}
    routes = tuple(EntityChange("route", name,
                                "added" if name not in route_before else "removed" if name not in route_after else "modified",
                                (FieldChange("track", route_before.get(name), route_after.get(name)),))
                   for name in sorted(set(route_before) | set(route_after))
                   if route_before.get(name) != route_after.get(name))
    order_changes = []
    for kind, a, b in tables:
        # Only report relative order of surviving names, not insertions/deletions.
        shared = {v.name for v in a} & {v.name for v in b}
        old = tuple(v.name for v in a if v.name in shared)
        new = tuple(v.name for v in b if v.name in shared)
        if old != new:
            order_changes.append(FieldChange(kind, old, new))
    shared = set(route_before) & set(route_after)
    a = tuple(r.placement for r in before.routes if r.placement in shared)
    b = tuple(r.placement for r in after.routes if r.placement in shared)
    if a != b:
        order_changes.append(FieldChange("route", a, b))
    return ManifestDiff(project_digest(before), project_digest(after), _field_changes(settings(before), settings(after)),
                        (*entities, *routes), tuple(order_changes))


@dataclass(frozen=True, slots=True, order=True)
class EventKey:
    placement: str
    repeat_index: int
    step_index: int


@dataclass(frozen=True, slots=True)
class ScheduledVoice:
    key: EventKey
    tick: int
    start_frame: int
    stop_frame: int
    track: str
    source_sha256: str
    source_channels: int
    source_start: int
    source_stop: int
    velocity: float
    rate: float
    reverse: bool
    pan: float
    fade_frames: int
    track_gain: float

    def effective_fields(self) -> dict:
        # Track identity is intentionally included: changing the route can
        # change the intermediate float32 summation boundary. Pattern and
        # source names are not used to claim a waveform change.
        return {k: v for k, v in asdict(self).items() if k != "key"}


@dataclass(frozen=True, slots=True)
class ScheduleSnapshot:
    sample_rate: int
    channels: int
    frames: int
    master_gain: float
    candidate_count: int
    skipped_count: int
    voices: tuple[ScheduledVoice, ...]
    sha256: str


def schedule_snapshot(bundle: VerifiedSampleBundle) -> ScheduleSnapshot:
    if type(bundle) is not VerifiedSampleBundle:
        raise SequenceError("expected verified project bundle")
    project = bundle.project
    tracks = project.bind(bundle.sources)
    compiled, grouped, _ = _preflight(project.sequence, tracks, project.routes, project.channels, project.tail_frames)
    identity_by_name = {s.name: s for s in project.sources}
    source_by_track = {t.name: identity_by_name[t.source] for t in project.tracks}
    events = []
    for track in sorted(tracks, key=lambda item: item.name):
        source = source_by_track[track.name]
        for event in grouped[track.name]:
            step = event.step
            span = track.slices[step.slice_index]
            events.append(ScheduledVoice(EventKey(event.placement, event.repeat_index, event.step_index),
                event.tick, event.frame, event.frame + math.ceil(span.frames / step.rate), track.name,
                source.sha256, source.channels, span.start_frame, span.stop_frame, float(event.velocity),
                float(step.rate), step.reverse, float(step.pan), step.fade_frames, float(track.gain)))
    # Preserve actual per-track summation order in the fingerprint; comparison
    # itself matches by stable authored event identity, not by array order.
    material = {"protocol": "sonumio-schedule-fingerprint-v1", "sample_rate": project.sample_rate,
                "channels": project.channels, "frames": compiled.frames, "master_gain": float(project.gain),
                "voices": [asdict(e) for e in events]}
    digest = sha256(_json(material)).hexdigest()
    return ScheduleSnapshot(project.sample_rate, project.channels, compiled.frames, project.gain,
                            compiled.candidate_count, compiled.skipped_count, tuple(events), digest)


@dataclass(frozen=True, slots=True)
class VoiceChange:
    key: EventKey
    status: str
    fields: tuple[FieldChange, ...]


@dataclass(frozen=True, slots=True)
class ScheduleDiff:
    before_sha256: str
    after_sha256: str
    settings: tuple[FieldChange, ...]
    before_count: int
    after_count: int
    added_count: int
    removed_count: int
    modified_count: int
    unchanged_count: int
    changed_fields: tuple[tuple[str, int], ...]
    order_changed: bool
    changes: tuple[VoiceChange, ...]

    def summary(self, *, details: bool = False) -> dict:
        result = {"before_sha256": self.before_sha256, "after_sha256": self.after_sha256,
                  "fingerprint_changed": self.before_sha256 != self.after_sha256,
                  "settings": [asdict(c) for c in self.settings], "before_count": self.before_count,
                  "after_count": self.after_count, "added_count": self.added_count,
                  "removed_count": self.removed_count, "modified_count": self.modified_count,
                  "unchanged_count": self.unchanged_count, "changed_fields": dict(self.changed_fields),
                  "shared_event_order_changed": self.order_changed,
                  "pcm_equivalence_proven": False}
        if details:
            result["changes"] = [asdict(change) for change in self.changes]
        return result


def compare_schedules(before: ScheduleSnapshot, after: ScheduleSnapshot) -> ScheduleDiff:
    if type(before) is not ScheduleSnapshot or type(after) is not ScheduleSnapshot:
        raise SequenceError("expected schedule snapshots")
    a = {v.key: v for v in before.voices}
    b = {v.key: v for v in after.voices}
    if len(a) != len(before.voices) or len(b) != len(after.voices):
        raise SequenceError("duplicate event identities in schedule")
    if len(set(a) | set(b)) > MAX_DETAILS:
        raise AudioLimitError("schedule comparison exceeds event budget")
    common = set(a) & set(b)
    changes = []
    field_counts: dict[str, int] = {}
    unchanged = 0
    for key in sorted(set(a) | set(b)):
        if key not in a:
            changes.append(VoiceChange(key, "added", _field_changes({}, b[key].effective_fields())))
        elif key not in b:
            changes.append(VoiceChange(key, "removed", _field_changes(a[key].effective_fields(), {})))
        else:
            fields = _field_changes(a[key].effective_fields(), b[key].effective_fields())
            if not fields:
                unchanged += 1
                continue
            changes.append(VoiceChange(key, "modified", fields))
            for field in fields:
                field_counts[field.field] = field_counts.get(field.field, 0) + 1
    def settings(snapshot):
        return {k: getattr(snapshot, k) for k in ("sample_rate", "channels", "frames", "master_gain", "candidate_count", "skipped_count")}
    old_order = tuple(v.key for v in before.voices if v.key in common)
    new_order = tuple(v.key for v in after.voices if v.key in common)
    return ScheduleDiff(before.sha256, after.sha256, _field_changes(settings(before), settings(after)),
                        len(a), len(b), len(set(b) - set(a)), len(set(a) - set(b)), len(common) - unchanged,
                        unchanged, tuple(sorted(field_counts.items())), old_order != new_order, tuple(changes))


@dataclass(frozen=True, slots=True)
class ChannelDifference:
    channel: int
    differing_samples: int
    bitwise_differing_samples: int
    peak_absolute_error: float
    rms_error: float
    reference_rms: float
    candidate_rms: float
    signal_to_error_db: float | None


@dataclass(frozen=True, slots=True)
class PcmDiff:
    sample_rate: int
    region: FrameRegion
    channels: tuple[ChannelDifference, ...]
    differing_frames: int
    bitwise_differing_frames: int
    first_differing_frame: int | None
    last_differing_frame: int | None
    first_bitwise_differing_frame: int | None
    last_bitwise_differing_frame: int | None
    before_pcm_sha256: str
    after_pcm_sha256: str
    full_output_compared: bool

    def as_dict(self) -> dict:
        return {**asdict(self), "sample_values_equal": self.differing_frames == 0,
                "sample_bits_equal": self.bitwise_differing_frames == 0,
                "perceptual_equivalence_proven": False}


def _compare_pcm(before: VerifiedSampleBundle, after: VerifiedSampleBundle, region: FrameRegion,
                 a: ScheduleSnapshot, b: ScheduleSnapshot) -> PcmDiff:
    if type(region) is not FrameRegion:
        raise SequenceError("expected comparison frame region")
    if a.sample_rate != b.sample_rate or a.channels != b.channels:
        raise SequenceError("PCM comparison requires equal sample rate and channel topology")
    if region.stop > min(a.frames, b.frames):
        raise SequenceError("PCM comparison region must lie inside both outputs")
    if region.frames * a.channels > MAX_PCM_COMPARISON_SAMPLES:
        raise AudioLimitError("PCM comparison exceeds sample budget; choose a smaller region")
    left = preview_project(before.project, before.sources, PreviewOptions(region)).audio.samples
    right = preview_project(after.project, after.sources, PreviewOptions(region)).audio.samples
    different = left != right
    bitwise = left.view(np.uint32) != right.view(np.uint32)
    errors = left.astype(np.float64) - right.astype(np.float64)
    channels = []
    for i in range(a.channels):
        rms = float(np.sqrt(np.mean(errors[i] ** 2)))
        reference = float(np.sqrt(np.mean(left[i].astype(np.float64) ** 2)))
        candidate = float(np.sqrt(np.mean(right[i].astype(np.float64) ** 2)))
        ratio = 20 * math.log10(reference / rms) if reference > 0 and rms > 0 else None
        channels.append(ChannelDifference(i, int(np.count_nonzero(different[i])), int(np.count_nonzero(bitwise[i])),
                                          float(np.max(np.abs(errors[i]))), rms, reference, candidate, ratio))
    def bounds(mask):
        positions = np.flatnonzero(np.any(mask, axis=0))
        return (len(positions), int(positions[0]) + region.start if len(positions) else None,
                int(positions[-1]) + region.start if len(positions) else None)
    count, first, last = bounds(different)
    bits, first_bit, last_bit = bounds(bitwise)
    return PcmDiff(a.sample_rate, region, tuple(channels), count, bits, first, last, first_bit, last_bit,
                   sha256(left.astype("<f4", copy=False).tobytes()).hexdigest(),
                   sha256(right.astype("<f4", copy=False).tobytes()).hexdigest(),
                   region.start == 0 and region.stop == a.frames == b.frames)


def compare_pcm(before: VerifiedSampleBundle, after: VerifiedSampleBundle, region: FrameRegion) -> PcmDiff:
    return _compare_pcm(before, after, region, schedule_snapshot(before), schedule_snapshot(after))


@dataclass(frozen=True, slots=True)
class ProjectComparison:
    before_bundle_sha256: str
    after_bundle_sha256: str
    manifest: ManifestDiff
    schedule: ScheduleDiff
    pcm: PcmDiff | None

    def as_dict(self, *, details: bool = False) -> dict:
        if type(details) is not bool:
            raise SequenceError("details must be boolean")
        return {"protocol": "sonumio-project-comparison-v1", "before_bundle_sha256": self.before_bundle_sha256,
                "after_bundle_sha256": self.after_bundle_sha256, "manifest": self.manifest.summary(details=details),
                "schedule": self.schedule.summary(details=details), "pcm": self.pcm.as_dict() if self.pcm else None,
                "pcm_compared": self.pcm is not None, "model_inference": False}


def compare_projects(before: VerifiedSampleBundle, after: VerifiedSampleBundle, *, region: FrameRegion | None = None) -> ProjectComparison:
    a, b = schedule_snapshot(before), schedule_snapshot(after)
    manifests = compare_manifests(before.project, after.project)
    schedules = compare_schedules(a, b)
    pcm = _compare_pcm(before, after, region, a, b) if region is not None else None
    return ProjectComparison(before.archive_sha256, after.archive_sha256, manifests, schedules, pcm)
