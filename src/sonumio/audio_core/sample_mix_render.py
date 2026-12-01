"""Offline graph rendering with verified project sources and prefix warmup.

Graph inputs are the original project renderer's immutable, post-track gain
stems. The graph's master fader replaces the project's scalar master gain.
Causal inserts always start at frame zero, including when rendering a region.
No samples outside the compiled project (including its declared tail) are
silently generated. Outputs are not normalized or clipped.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from typing import Iterator, Mapping

import numpy as np

from .contracts import AudioBuffer, make_buffer
from .errors import AudioLimitError
from .sample_mix_graph import GraphProcessor, MixBudget, MixGraph, estimate_mix
from .sample_sequence import SequenceError, _integer, compile_sequence
from .sample_sequence_preview import FrameRegion, PreviewOptions, prepare_project_preview, signal_stats, SignalStats
from .sample_sequence_project import SampleProject, encode_project

MAX_MIX_OUTPUT_BYTES = 24 * 1024 * 1024
MAX_MIX_BLOCKS = 8192


@dataclass(frozen=True, slots=True)
class MixRenderOptions:
    region: FrameRegion
    block_frames: int = 4096
    retain_nodes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if type(self.region) is not FrameRegion:
            raise SequenceError("expected mix output region")
        _integer(self.block_frames, "mix block frames", 1, 65536)
        if (type(self.retain_nodes) is not tuple or len(self.retain_nodes) > 16
                or any(type(name) is not str for name in self.retain_nodes)
                or len(set(self.retain_nodes)) != len(self.retain_nodes)):
            raise SequenceError("expected unique bounded retained node names")


@dataclass(frozen=True, slots=True)
class RenderedMixBlock:
    region: FrameRegion
    audio: AudioBuffer
    nodes: tuple[tuple[str, AudioBuffer], ...]


@dataclass(frozen=True, slots=True)
class MixRenderReport:
    project_sha256: str
    sample_rate: int
    channels: int
    region: FrameRegion
    full_frames: int
    warmed_frames: int
    processed_frames: int
    budget: MixBudget
    master: SignalStats
    nodes: tuple[tuple[str, SignalStats], ...]

    def as_dict(self) -> dict:
        return {**asdict(self), "protocol": "sonumio-causal-mix-v1",
                "project_master_gain_replaced": True,
                "clipping_applied": False, "normalization_applied": False,
                "true_peak_measured": False, "source_mutated": False,
                "model_inference": False}


@dataclass(frozen=True, slots=True)
class MixRenderResult:
    audio: AudioBuffer
    nodes: tuple[tuple[str, AudioBuffer], ...]
    report: MixRenderReport


def _validate(project: SampleProject, graph: MixGraph, options: MixRenderOptions) -> tuple[int, MixBudget]:
    if type(project) is not SampleProject or type(graph) is not MixGraph or type(options) is not MixRenderOptions:
        raise SequenceError("expected project, graph and mix render options")
    if graph.track_names != tuple(sorted(track.name for track in project.tracks)):
        raise SequenceError("graph must bind every project track exactly once")
    names = {node.name for node in graph.nodes}
    if set(options.retain_nodes) - names or graph.master in options.retain_nodes:
        raise SequenceError("retained nodes must be known nonmaster nodes")
    compiled = compile_sequence(project.sequence, project.sample_rate, tail_frames=project.tail_frames)
    if options.region.stop > compiled.frames:
        raise SequenceError("mix region exceeds project")
    for node in graph.nodes:
        for curve in (node.curve, *(getattr(insert, "curve", None) for insert in node.inserts)):
            if curve is not None and curve.points[-1].frame >= compiled.frames:
                raise SequenceError("mixer automation outside project")
    if any(edge.curve is not None and edge.curve.points[-1].frame >= compiled.frames for edge in graph.edges):
        raise SequenceError("send automation outside project")
    if (options.region.stop + options.block_frames - 1) // options.block_frames > MAX_MIX_BLOCKS:
        raise AudioLimitError("mix block count exceeds budget")
    return compiled.frames, estimate_mix(graph, project.channels, project.sample_rate,
                                         options.region.stop, options.block_frames)


def inspect_mix(project: SampleProject, graph: MixGraph, options: MixRenderOptions) -> dict:
    """Metadata-only preflight; not proof that source PCM or rendering is valid."""
    full, budget = _validate(project, graph, options)
    return {"protocol": "sonumio-causal-mix-preflight-v1", "full_frames": full,
            "region": asdict(options.region), "warmed_frames": options.region.start,
            "budget": asdict(budget), "order": graph.topological_order(),
            "track_names": graph.track_names, "source_verified": False}


class PreparedMix:
    """A reusable render recipe; each iteration creates fresh effect state."""
    def __init__(self, project: SampleProject, sources: Mapping[str, AudioBuffer],
                 graph: MixGraph, options: MixRenderOptions) -> None:
        self.full_frames, self.budget = _validate(project, graph, options)
        self.project = project
        self.graph = graph
        self.options = options
        self.project_sha256 = sha256(encode_project(project)).hexdigest()
        self._preview = prepare_project_preview(
            project, sources, PreviewOptions(FrameRegion(0, options.region.stop), retain_stems=True))

    def blocks(self) -> Iterator[RenderedMixBlock]:
        opts = self.options
        processor = GraphProcessor(self.graph, self.project.channels, self.project.sample_rate,
                                   opts.region.stop, opts.block_frames, retain_nodes=opts.retain_nodes)
        for start in range(0, opts.region.stop, opts.block_frames):
            stop = min(opts.region.stop, start + opts.block_frames)
            preview = self._preview.render(FrameRegion(start, stop))
            mixed = processor.process({stem.name: stem.audio.samples.astype(np.float64)
                                       for stem in preview.stems}, start)
            begin = max(start, opts.region.start)
            if begin >= stop:
                continue
            def convert(samples: np.ndarray) -> AudioBuffer:
                return make_buffer(samples[:, begin - start:].astype(np.float32),
                                   self.project.sample_rate, source_note="causal graph mix")
            yield RenderedMixBlock(FrameRegion(begin, stop), convert(mixed.samples),
                                   tuple((name, convert(mixed.nodes[name])) for name in opts.retain_nodes))

    def render(self) -> MixRenderResult:
        opts = self.options
        bytes_needed = opts.region.frames * self.project.channels * 4 * (1 + len(opts.retain_nodes))
        if bytes_needed > MAX_MIX_OUTPUT_BYTES:
            raise AudioLimitError("materialized mix exceeds output budget; use bounded blocks")
        names = (self.graph.master, *opts.retain_nodes)
        arrays = {name: np.empty((self.project.channels, opts.region.frames), dtype=np.float32)
                  for name in names}
        position = opts.region.start
        for block in self.blocks():
            if block.region.start != position:
                raise SequenceError("noncontiguous mix output")
            target = slice(position - opts.region.start, block.region.stop - opts.region.start)
            arrays[self.graph.master][:, target] = block.audio.samples
            for name, audio in block.nodes:
                arrays[name][:, target] = audio.samples
            position = block.region.stop
        if position != opts.region.stop:
            raise SequenceError("incomplete mix output")
        audio = make_buffer(arrays.pop(self.graph.master), self.project.sample_rate, source_note="causal mix master")
        nodes = tuple((name, make_buffer(arrays.pop(name), self.project.sample_rate,
                                         source_note="causal mix node")) for name in opts.retain_nodes)
        report = MixRenderReport(self.project_sha256, self.project.sample_rate, self.project.channels,
                                 opts.region, self.full_frames, opts.region.start, opts.region.stop,
                                 self.budget, signal_stats(audio),
                                 tuple((name, signal_stats(node)) for name, node in nodes))
        return MixRenderResult(audio, nodes, report)


def render_mix(project: SampleProject, sources: Mapping[str, AudioBuffer], graph: MixGraph,
               options: MixRenderOptions) -> MixRenderResult:
    return PreparedMix(project, sources, graph, options).render()
