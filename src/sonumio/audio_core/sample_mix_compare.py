"""Semantic and streaming numerical comparison of two source-bound mixes.

Manifest changes are independent evidence from PCM differences. Exact sample
matches do not establish perceptual equivalence outside the observed region.
Both recipes must address the same verified project bundle for PCM comparison;
no automatic alignment, sample-rate conversion or level matching is performed.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from itertools import zip_longest
import math

import numpy as np

from .errors import AudioIntegrityError, AudioLimitError
from .sample_mix_graph import MAX_GRAPH_WORK
from .sample_mix_io import MixRecipe, graph_object
from .sample_mix_render import PreparedMix, inspect_mix
from .sample_project_compare import EntityChange, FieldChange, _field_changes
from .sample_sequence import SequenceError, _integer
from .sample_sequence_bundle import VerifiedSampleBundle
from .sample_sequence_preview import FrameRegion

ANALYSIS_FRAMES = 4096
MAX_COMPARE_WORK = MAX_GRAPH_WORK
MAX_COMPARE_NODES = 16


@dataclass(frozen=True, slots=True)
class MixManifestDiff:
    before_sha256: str
    after_sha256: str
    settings: tuple[FieldChange, ...]
    entities: tuple[EntityChange, ...]
    order_changes: tuple[FieldChange, ...]

    def as_dict(self, *, details: bool = False) -> dict:
        counts: dict[str, dict[str, int]] = {}
        for entity in self.entities:
            group = counts.setdefault(entity.kind, {"added": 0, "removed": 0, "modified": 0})
            group[entity.status] += 1
        result = {"before_sha256": self.before_sha256, "after_sha256": self.after_sha256,
                  "changed": self.before_sha256 != self.after_sha256,
                  "settings_changed": [item.field for item in self.settings],
                  "entity_counts": counts, "order_changed": [item.field for item in self.order_changes]}
        if details:
            result.update(settings=[asdict(item) for item in self.settings],
                          entities=[asdict(item) for item in self.entities],
                          order_changes=[asdict(item) for item in self.order_changes])
        return result


def _compare_table(kind: str, before: list[dict], after: list[dict], key_fields: tuple[str, ...]):
    def key(record):
        return tuple(record[field] for field in key_fields)
    a, b = {key(record): record for record in before}, {key(record): record for record in after}
    entities = []
    for name in sorted(set(a) | set(b)):
        fields = _field_changes(a.get(name, {}), b.get(name, {}), excluded=frozenset(key_fields))
        if name not in a:
            status = "added"
        elif name not in b:
            status = "removed"
        elif fields:
            status = "modified"
        else:
            continue
        entities.append(EntityChange(kind, ":".join(name), status, fields))
    shared = set(a) & set(b)
    left = tuple(key(record) for record in before if key(record) in shared)
    right = tuple(key(record) for record in after if key(record) in shared)
    return entities, FieldChange(kind, left, right) if left != right else None


def compare_mix_manifests(before: MixRecipe, after: MixRecipe) -> MixManifestDiff:
    if type(before) is not MixRecipe or type(after) is not MixRecipe:
        raise SequenceError("expected two mixer recipes")
    def settings(recipe):
        return {"bundle_sha256": recipe.bundle_sha256, "master": recipe.graph.master, **asdict(recipe.options)}
    a, b = graph_object(before.graph), graph_object(after.graph)
    nodes, node_order = _compare_table("node", a["nodes"], b["nodes"], ("name",))
    edges, edge_order = _compare_table("send", a["edges"], b["edges"], ("source", "target", "tap"))
    return MixManifestDiff(before.sha256, after.sha256, _field_changes(settings(before), settings(after)),
                           tuple((*nodes, *edges)), tuple(item for item in (node_order, edge_order) if item is not None))


@dataclass(frozen=True, slots=True)
class DeltaChannel:
    channel: int
    frames: int
    equal_frames: int
    differing_frames: int
    peak_delta: float
    peak_delta_frame: int
    before_rms: float
    after_rms: float
    delta_rms: float
    delta_dc_mean: float
    relative_delta_db: float | None
    cosine_similarity: float | None


@dataclass(frozen=True, slots=True)
class DeltaStream:
    node: str | None
    channels: tuple[DeltaChannel, ...]

    @property
    def samples_equal(self) -> bool:
        return all(channel.differing_frames == 0 for channel in self.channels)

    def as_dict(self) -> dict:
        return {**asdict(self), "samples_equal": self.samples_equal}


class _DeltaAccumulator:
    """Compare float32 PCM with fixed float64 summation packets.

    Different renderer partitions cannot change the reduction order. The
    accumulator stores only one packet pair plus small scalar summaries.
    Equality is numerical (positive/negative zero compare equal).
    """
    def __init__(self, node: str | None, region: FrameRegion, channels: int) -> None:
        self.node, self.region, self.channels = node, region, channels
        self.position = region.start
        self._a = np.empty((channels, ANALYSIS_FRAMES), dtype=np.float32)
        self._b = np.empty_like(self._a)
        self._filled = 0
        self._count = 0
        self._equal = np.zeros(channels, dtype=np.int64)
        self._peak = np.full(channels, -1.)
        self._peak_frame = np.full(channels, region.start, dtype=np.int64)
        self._sums = [[[] for _ in range(5)] for _ in range(channels)]

    def push(self, position: int, a: np.ndarray, b: np.ndarray) -> None:
        if (position != self.position or a.shape != b.shape or a.ndim != 2
                or a.shape[0] != self.channels or a.dtype != np.float32 or b.dtype != np.float32
                or a.shape[1] < 1 or position + a.shape[1] > self.region.stop
                or not np.isfinite(a).all() or not np.isfinite(b).all()):
            raise AudioIntegrityError("mix comparison packet geometry mismatch")
        offset = 0
        while offset < a.shape[1]:
            count = min(a.shape[1] - offset, ANALYSIS_FRAMES - self._filled)
            self._a[:, self._filled:self._filled + count] = a[:, offset:offset + count]
            self._b[:, self._filled:self._filled + count] = b[:, offset:offset + count]
            self._filled += count
            offset += count
            self.position += count
            if self._filled == ANALYSIS_FRAMES or self.position == self.region.stop:
                self._flush()

    def _flush(self) -> None:
        a = self._a[:, :self._filled].astype(np.float64)
        b = self._b[:, :self._filled].astype(np.float64)
        delta = b - a
        magnitude = np.abs(delta)
        self._equal += np.count_nonzero(delta == 0, axis=1)
        start = self.region.start + self._count
        for channel in range(self.channels):
            peak_index = int(np.argmax(magnitude[channel]))
            peak = float(magnitude[channel, peak_index])
            if peak > self._peak[channel]:
                self._peak[channel] = peak
                self._peak_frame[channel] = start + peak_index
            x, y, d = a[channel], b[channel], delta[channel]
            summaries = (np.sum(x*x), np.sum(y*y), np.sum(d*d), np.sum(d), np.sum(x*y))
            for values, summary in zip(self._sums[channel], summaries):
                values.append(float(summary))
        self._count += self._filled
        self._filled = 0

    def finish(self) -> DeltaStream:
        if self.position != self.region.stop or self._count != self.region.frames or self._filled:
            raise AudioIntegrityError("incomplete mixer comparison")
        reports = []
        for channel in range(self.channels):
            a2, b2, d2, dc, cross = (math.fsum(values) for values in self._sums[channel])
            a, b, delta = (math.sqrt(value / self._count) for value in (a2, b2, d2))
            relative = 20 * math.log10(delta / a) if a > 0 and delta > 0 else None
            cosine = max(-1., min(1., cross / math.sqrt(a2*b2))) if a2 > 0 and b2 > 0 else None
            equal = int(self._equal[channel])
            reports.append(DeltaChannel(channel, self._count, equal, self._count - equal,
                                        float(self._peak[channel]), int(self._peak_frame[channel]), a, b,
                                        delta, dc / self._count, relative, cosine))
        return DeltaStream(self.node, tuple(reports))


@dataclass(frozen=True, slots=True)
class MixComparison:
    manifest: MixManifestDiff
    bundle_sha256: str
    sample_rate: int
    region: FrameRegion
    master: DeltaStream
    nodes: tuple[DeltaStream, ...]
    render_block_frames: int

    def as_dict(self, *, details: bool = False) -> dict:
        return {"protocol": "sonumio-mix-comparison-v1", "manifest": self.manifest.as_dict(details=details),
                "bundle_sha256": self.bundle_sha256, "sample_rate": self.sample_rate, "region": asdict(self.region),
                "master": self.master.as_dict(), "nodes": [node.as_dict() for node in self.nodes],
                "render_block_frames": self.render_block_frames,
                "sample_alignment": "absolute project frames", "source_mutated": False,
                "perceptual_equivalence_measured": False, "normalization_applied": False}


def compare_mix_audio(bundle: VerifiedSampleBundle, before: MixRecipe, after: MixRecipe, *,
                      region: FrameRegion | None = None, nodes: tuple[str, ...] = (),
                      block_frames: int = 4096) -> MixComparison:
    manifest = compare_mix_manifests(before, after)
    if type(bundle) is not VerifiedSampleBundle or before.bundle_sha256 != bundle.archive_sha256 or after.bundle_sha256 != bundle.archive_sha256:
        raise AudioIntegrityError("mix comparison requires identical verified source bundle")
    if (type(nodes) is not tuple or len(nodes) > MAX_COMPARE_NODES or any(type(node) is not str for node in nodes)
            or len(set(nodes)) != len(nodes)):
        raise SequenceError("expected bounded unique comparison nodes")
    _integer(block_frames, "comparison block frames", 1, 65536)
    if region is None:
        if before.options.region != after.options.region:
            raise SequenceError("different mix regions require an explicit shared region")
        region = before.options.region
    if type(region) is not FrameRegion:
        raise SequenceError("expected comparison region")
    project = bundle.project
    for recipe in (before, after):
        if not recipe.options.region.start <= region.start < region.stop <= recipe.options.region.stop:
            raise SequenceError("comparison region lies outside authored render region")
        if set(nodes) - set(recipe.options.retain_nodes):
            raise SequenceError("comparison nodes must be retained in both recipes")
        inspect_mix(project, recipe.graph, recipe.options)
    opts_a = replace(before.options, region=region, retain_nodes=nodes, block_frames=block_frames)
    opts_b = replace(after.options, region=region, retain_nodes=nodes, block_frames=block_frames)
    estimates = [inspect_mix(project, recipe.graph, options)["budget"]["work_units"]
                 for recipe, options in ((before,opts_a),(after,opts_b))]
    if sum(estimates) > MAX_COMPARE_WORK:
        raise AudioLimitError("paired mix comparison exceeds total work budget")
    prepared_a = PreparedMix(project, bundle.sources, before.graph, opts_a)
    prepared_b = PreparedMix(project, bundle.sources, after.graph, opts_b)
    master = _DeltaAccumulator(None, region, project.channels)
    accumulators = {node: _DeltaAccumulator(node, region, project.channels) for node in nodes}
    for left, right in zip_longest(prepared_a.blocks(), prepared_b.blocks()):
        if left is None or right is None or left.region != right.region:
            raise AudioIntegrityError("paired mixer streams lost alignment")
        master.push(left.region.start, left.audio.samples, right.audio.samples)
        for (name,a), (other,b) in zip(left.nodes,right.nodes,strict=True):
            if name != other:
                raise AudioIntegrityError("paired mixer node names differ")
            accumulators[name].push(left.region.start, a.samples, b.samples)
    return MixComparison(manifest, bundle.archive_sha256, project.sample_rate, region,
                         master.finish(), tuple(accumulators[name].finish() for name in nodes), block_frames)
