"""Explicit latency alignment across mixer audio paths.

Only declared processing delays (lookahead limiter, latency-delay insert,
explicit send delay) enter the computation. Musical delays, phase response,
reverb and convolution onset are never interpreted as algorithmic latency.
This first version rejects keyed graphs: a detector would also require an
explicit independent alignment policy. No output shifting or padding occurs.
"""
from __future__ import annotations

from dataclasses import asdict,dataclass,replace

from .errors import AudioIntegrityError, AudioLimitError
from .sample_mix_effects import KEYED_TYPES
from .sample_mix_graph import MixGraph
from .sample_mix_io import MixRecipe
from .sample_mix_latency import MAX_LATENCY_FRAMES,declared_latency
from .sample_mix_render import inspect_mix
from .sample_mix_stream import _bound
from .sample_sequence import SequenceError
from .sample_sequence_bundle import VerifiedSampleBundle
from .sample_sequence_project import _sha


@dataclass(frozen=True,slots=True)
class SendAlignment:
    source: str
    target: str
    tap: str
    original_delay_frames: int
    additional_delay_frames: int
    compensated_delay_frames: int
    original_arrival_frames: int
    aligned_arrival_frames: int


@dataclass(frozen=True,slots=True)
class NodeLatency:
    node: str
    input_latency_frames: int
    insert_latency_frames: int
    output_latency_frames: int
    incoming_arrival_spread_frames: int


@dataclass(frozen=True,slots=True)
class AlignmentReport:
    graph: MixGraph
    nodes: tuple[NodeLatency,...]
    sends: tuple[SendAlignment,...]
    master_latency_frames: int
    added_delay_frames: int

    def as_dict(self):
        return {"protocol":"sonumio-declared-latency-alignment-v1","nodes":[asdict(n) for n in self.nodes],
                "sends":[asdict(s) for s in self.sends],"master_latency_frames":self.master_latency_frames,
                "added_delay_frames":self.added_delay_frames,"output_shifted":False,"output_extended":False,
                "automation_retimed":False,"musical_delays_compensated":False,"keyed_graph_supported":False}


def align_graph(graph: MixGraph) -> AlignmentReport:
    if type(graph) is not MixGraph:
        raise SequenceError("expected MixGraph for latency alignment")
    if any(type(insert) in KEYED_TYPES for node in graph.nodes for insert in node.inserts):
        raise SequenceError("latency alignment does not support detector key paths")
    by_name={node.name:node for node in graph.nodes}
    outputs={}; nodes=[]; sends={}
    for name in graph.topological_order():
        node=by_name[name]
        incoming=[edge for edge in graph.edges if edge.target==name]
        arrivals=[outputs[edge.source]+edge.delay_frames for edge in incoming]
        latest=max(arrivals,default=0)
        spread=latest-min(arrivals,default=0)
        for edge,arrival in zip(incoming,arrivals):
            correction=latest-arrival; delay=edge.delay_frames+correction
            if delay>MAX_LATENCY_FRAMES:
                raise AudioLimitError("aligned send delay exceeds bounded latency")
            sends[(edge.source,edge.target,edge.tap)]=SendAlignment(edge.source,edge.target,edge.tap,
                          edge.delay_frames,correction,delay,arrival,latest)
        processing=sum(declared_latency(insert) for insert in node.inserts)
        output=latest+processing
        outputs[name]=output
        nodes.append(NodeLatency(name,latest,processing,output,spread))
    ordered=tuple(sends[(e.source,e.target,e.tap)] for e in graph.edges)
    aligned=replace(graph,edges=tuple(replace(edge,delay_frames=entry.compensated_delay_frames)
                                      for edge,entry in zip(graph.edges,ordered)))
    return AlignmentReport(aligned,tuple(nodes),ordered,outputs[graph.master],sum(s.additional_delay_frames for s in ordered))


@dataclass(frozen=True,slots=True)
class AlignedRecipe:
    recipe: MixRecipe
    original_sha256: str
    report: AlignmentReport

    def as_dict(self):
        return {**self.report.as_dict(),"recipe_sha256":self.recipe.sha256,"previous_sha256":self.original_sha256,
                "bundle_sha256":self.recipe.bundle_sha256,"changed":self.original_sha256!=self.recipe.sha256,
                "audio_rendered":False,"source_mutated":False}


def align_recipe(bundle: VerifiedSampleBundle,recipe: MixRecipe,*,expected_recipe_sha256: str,
                 expected_result_sha256: str | None=None) -> AlignedRecipe:
    _bound(bundle,recipe)
    _sha(expected_recipe_sha256)
    if recipe.sha256!=expected_recipe_sha256:
        raise AudioIntegrityError("latency alignment recipe digest mismatch")
    inspect_mix(bundle.project,recipe.graph,recipe.options)
    report=align_graph(recipe.graph)
    result=replace(recipe,graph=report.graph)
    inspect_mix(bundle.project,result.graph,result.options)
    result.encode()
    if expected_result_sha256 is not None:
        _sha(expected_result_sha256)
        if result.sha256!=expected_result_sha256:
            raise AudioIntegrityError("latency alignment result digest mismatch")
    return AlignedRecipe(result,recipe.sha256,report)
