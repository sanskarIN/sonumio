"""Explicit migration of a mixer recipe between verified arrangement revisions.

DSP parameters measured in samples retain their physical meaning only at
an unchanged sample rate. This operation deliberately rejects rate/layout
changes and requires explicit acknowledgement of changed musical clocks
when retaining absolute-frame automation. It never silently relinks a track
by a similar name, rewrites a source, or promises unchanged audio.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from hashlib import sha256

from .errors import AudioIntegrityError, AudioLimitError
from .sample_mix_graph import MixGraph
from .sample_mix_io import MixRecipe
from .sample_mix_render import inspect_mix
from .sample_sequence import SequenceError, _label, compile_sequence
from .sample_sequence_bundle import VerifiedSampleBundle
from .sample_sequence_io import _array, _object
from .sample_sequence_preview import FrameRegion, GainCurve, GainPoint
from .sample_sequence_project import _decode, _sha, encode_project
from .sample_sequence_tracks import MAX_TRACKS

FORMAT = "sonumio-mix-rebind-v1"
MAX_REBIND_BYTES = 128 * 1024


@dataclass(frozen=True, slots=True)
class TrackBinding:
    before: str
    after: str

    def __post_init__(self):
        _label(self.before, "previous track")
        _label(self.after, "replacement track")


@dataclass(frozen=True, slots=True)
class RebindPlan:
    expected_recipe_sha256: str
    expected_bundle_sha256: str
    bindings: tuple[TrackBinding, ...]
    region_policy: str = "preserve"
    region: FrameRegion | None = None
    automation_policy: str = "reject-clock-change"
    allow_asset_change: bool = False
    expected_result_sha256: str | None = None

    def __post_init__(self):
        _sha(self.expected_recipe_sha256)
        _sha(self.expected_bundle_sha256)
        if self.expected_result_sha256 is not None:
            _sha(self.expected_result_sha256)
        if (type(self.bindings) is not tuple or not 1 <= len(self.bindings) <= MAX_TRACKS
                or any(type(binding) is not TrackBinding for binding in self.bindings)):
            raise SequenceError("expected complete track migration table")
        if (len({b.before for b in self.bindings}) != len(self.bindings)
                or len({b.after for b in self.bindings}) != len(self.bindings)):
            raise SequenceError("track migration must be one-to-one")
        if self.region_policy not in ("preserve", "full", "explicit"):
            raise SequenceError("unknown render region migration policy")
        if self.region_policy == "explicit":
            if type(self.region) is not FrameRegion:
                raise SequenceError("explicit migration requires a frame region")
        elif self.region is not None:
            raise SequenceError("unexpected migration region")
        if self.automation_policy not in ("reject-clock-change", "keep-frames", "drop", "trim"):
            raise SequenceError("unknown automation migration policy")
        if type(self.allow_asset_change) is not bool:
            raise SequenceError("asset change permission must be boolean")


def parse_rebind(data: bytes) -> RebindPlan:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_REBIND_BYTES:
        raise AudioLimitError("mixer migration plan exceeds byte budget")
    obj = _object(_decode(data), {"format", "expected_recipe_sha256", "expected_bundle_sha256", "bindings"},
                  {"region_policy", "region", "automation_policy", "allow_asset_change", "expected_result_sha256"},
                  "mixer migration plan")
    if obj["format"] != FORMAT:
        raise SequenceError("unsupported mixer migration format")
    bindings = tuple(TrackBinding(**_object(raw, {"before", "after"}, set(), "track migration"))
                     for raw in _array(obj["bindings"], MAX_TRACKS, "track migrations"))
    region = None if obj.get("region") is None else FrameRegion(**_object(obj["region"], {"start", "stop"}, set(), "migration region"))
    return RebindPlan(obj["expected_recipe_sha256"], obj["expected_bundle_sha256"], bindings,
                      obj.get("region_policy", "preserve"), region,
                      obj.get("automation_policy", "reject-clock-change"),
                      obj.get("allow_asset_change", False), obj.get("expected_result_sha256"))


@dataclass(frozen=True, slots=True)
class TrackMigration:
    node: str
    before: str
    after: str
    before_source_sha256: str
    after_source_sha256: str
    slices_changed: bool
    source_gain_changed: bool

    @property
    def asset_changed(self) -> bool:
        return self.before_source_sha256 != self.after_source_sha256 or self.slices_changed


@dataclass(frozen=True, slots=True)
class CurveMigration:
    node: str
    target: str
    old_points: int
    new_points: int
    action: str


@dataclass(frozen=True, slots=True)
class RebindResult:
    recipe: MixRecipe
    previous_recipe_sha256: str
    previous_bundle_sha256: str
    previous_project_sha256: str
    next_project_sha256: str
    old_frames: int
    new_frames: int
    tempo_changed: bool
    tracks: tuple[TrackMigration, ...]
    curves: tuple[CurveMigration, ...]

    def as_dict(self):
        return {"protocol": "sonumio-mix-rebind-result-v1", "recipe_sha256": self.recipe.sha256,
                "previous_recipe_sha256": self.previous_recipe_sha256,
                "bundle_sha256": self.recipe.bundle_sha256, "previous_bundle_sha256": self.previous_bundle_sha256,
                "previous_project_sha256": self.previous_project_sha256, "project_sha256": self.next_project_sha256,
                "old_frames": self.old_frames, "new_frames": self.new_frames, "tempo_changed": self.tempo_changed,
                "tracks": [{**asdict(track), "asset_changed": track.asset_changed} for track in self.tracks],
                "curves": [asdict(curve) for curve in self.curves], "region": asdict(self.recipe.options.region),
                "audio_equivalence_verified": False, "source_mutated": False}


def _trim_curve(curve: GainCurve, frames: int) -> GainCurve:
    """Retain the original curve's values on the surviving integer clock.

    An endpoint at the last surviving frame preserves a truncated linear
    ramp. For hold curves the last retained value already extends naturally.
    If the first knot is outside the new project the whole surviving range
    was held at that first value.
    """
    retained = [point for point in curve.points if point.frame < frames]
    if not retained:
        return GainCurve((GainPoint(0, curve.points[0].gain),), curve.mode)
    if (len(retained) < len(curve.points) and curve.mode == "linear"
            and retained[-1].frame < frames - 1):
        end = float(curve.values(FrameRegion(frames - 1, frames))[0])
        retained.append(GainPoint(frames - 1, end))
    return GainCurve(tuple(retained), curve.mode)


def migrate_recipe(before: VerifiedSampleBundle, after: VerifiedSampleBundle,
                   recipe: MixRecipe, plan: RebindPlan) -> RebindResult:
    if (type(before) is not VerifiedSampleBundle or type(after) is not VerifiedSampleBundle
            or type(recipe) is not MixRecipe or type(plan) is not RebindPlan):
        raise SequenceError("expected verified bundles, mixer recipe and migration plan")
    if (recipe.bundle_sha256 != before.archive_sha256 or plan.expected_recipe_sha256 != recipe.sha256
            or plan.expected_bundle_sha256 != after.archive_sha256):
        raise AudioIntegrityError("mixer migration digest mismatch")
    a, b = before.project, after.project
    before.project.inspect(before.sources)
    after.project.inspect(after.sources)
    inspect_mix(a, recipe.graph, recipe.options)
    if (a.sample_rate, a.channels) != (b.sample_rate, b.channels):
        raise SequenceError("mixer migration cannot implicitly convert source clock or topology")
    old_frames = compile_sequence(a.sequence, a.sample_rate, tail_frames=a.tail_frames).frames
    new_frames = compile_sequence(b.sequence, b.sample_rate, tail_frames=b.tail_frames).frames
    clock_changed = a.sequence.tempo != b.sequence.tempo
    if plan.region_policy == "full":
        region = FrameRegion(0, new_frames)
    elif plan.region_policy == "explicit":
        region = plan.region
    else:
        region = recipe.options.region
    if region.stop > new_frames:
        raise SequenceError("migrated region exceeds destination project")
    old_tracks = {t.name: t for t in a.tracks}
    new_tracks = {t.name: t for t in b.tracks}
    old_sources = {s.name: s for s in a.sources}
    new_sources = {s.name: s for s in b.sources}
    mapping = {binding.before: binding.after for binding in plan.bindings}
    if set(mapping) != set(old_tracks) or set(mapping.values()) != set(new_tracks):
        raise SequenceError("migration must explicitly bind every old and new project track")
    tracks = []
    curves = []

    def migrate_curve(curve, node, target):
        if curve is None:
            return None
        if plan.automation_policy == "drop":
            result, action = None, "dropped"
        elif plan.automation_policy == "reject-clock-change" and clock_changed:
            raise SequenceError("tempo changed; choose an explicit absolute-frame automation policy")
        elif curve.points[-1].frame >= new_frames:
            if plan.automation_policy != "trim":
                raise SequenceError("automation extends beyond destination project")
            result, action = _trim_curve(curve, new_frames), "trimmed"
        else:
            result, action = curve, "kept"
        curves.append(CurveMigration(node, target, len(curve.points),
                                     len(result.points) if result else 0, action))
        return result

    nodes = []
    for node in recipe.graph.nodes:
        track = node.track
        if track is not None:
            previous = old_tracks[track]
            new_name = mapping[track]
            subsequent = new_tracks[new_name]
            report = TrackMigration(node.name, track, new_name, old_sources[previous.source].sha256,
                                    new_sources[subsequent.source].sha256, previous.slices != subsequent.slices,
                                    previous.gain != subsequent.gain)
            if report.asset_changed and not plan.allow_asset_change:
                raise AudioIntegrityError(f"track source or slice geometry changed: {track}")
            tracks.append(report)
            track = new_name
        inserts = tuple(replace(insert, curve=migrate_curve(insert.curve, node.name, f"insert:{i}"))
                        if getattr(insert, "curve", None) is not None else insert
                        for i, insert in enumerate(node.inserts))
        nodes.append(replace(node, track=track, inserts=inserts,
                             curve=migrate_curve(node.curve, node.name, "fader")))
    edges = tuple(replace(edge, curve=migrate_curve(edge.curve, edge.source, f"send:{edge.target}:{edge.tap}"))
                  for edge in recipe.graph.edges)
    result = MixRecipe(after.archive_sha256, MixGraph(tuple(nodes), edges, recipe.graph.master),
                       replace(recipe.options, region=region))
    inspect_mix(b, result.graph, result.options)
    result.encode()
    if plan.expected_result_sha256 is not None and plan.expected_result_sha256 != result.sha256:
        raise AudioIntegrityError("mixer migration result digest mismatch")
    return RebindResult(result, recipe.sha256, before.archive_sha256, sha256(encode_project(a)).hexdigest(),
                        sha256(encode_project(b)).hexdigest(), old_frames, new_frames, clock_changed,
                        tuple(tracks), tuple(curves))
