"""Declarative causal track/bus routing for portable sample projects.

The master is a terminal bus. Every nonmaster node must have an explicit
path to it; no implicit sends, feedback routing or hidden channel adapters.
Track faders follow their insert chain. A pre-fader send is post-insert.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from .contracts import check_rate
from .errors import AudioLimitError
from .sample_sequence import SequenceError, _integer, _label, _number, _tuple
from .sample_sequence_preview import FrameRegion, GainCurve
from .sample_mix_effects import (
    INSERT_TYPES, KEYED_TYPES, MAX_EFFECTS, MAX_EFFECT_BLOCK, Insert, InsertProcessor,
    check_signal, insert_cost, validate_insert,
)

from .sample_mix_latency import DelayState, MAX_LATENCY_FRAMES

MAX_NODES = 48
MAX_EDGES = 128
MAX_GRAPH_INSERTS = 64
MAX_GRAPH_STATE_BYTES = 24 * 1024 * 1024
MAX_GRAPH_BLOCK_BYTES = 96 * 1024 * 1024
MAX_GRAPH_WORK = 450_000_000


@dataclass(frozen=True, slots=True)
class MixNode:
    name: str
    track: str | None = None
    inserts: tuple[Insert, ...] = ()
    gain: float = 1.
    curve: GainCurve | None = None
    mute: bool = False

    def __post_init__(self) -> None:
        _label(self.name, "mix node")
        if self.track is not None:
            _label(self.track, "mix source track")
        if (type(self.inserts) is not tuple or len(self.inserts) > MAX_EFFECTS
                or any(type(insert) not in INSERT_TYPES for insert in self.inserts)):
            raise SequenceError("expected bounded mix insert chain")
        _number(self.gain, "node fader gain", 0, 4)
        if self.curve is not None and type(self.curve) is not GainCurve:
            raise SequenceError("expected fader gain curve")
        if type(self.mute) is not bool:
            raise SequenceError("node mute must be boolean")


@dataclass(frozen=True, slots=True)
class MixEdge:
    source: str
    target: str
    gain: float = 1.
    tap: str = "post"
    curve: GainCurve | None = None
    delay_frames: int = 0

    def __post_init__(self) -> None:
        _label(self.source, "send source")
        _label(self.target, "send target")
        if self.source == self.target:
            raise SequenceError("self-send is not permitted")
        _number(self.gain, "send gain", 0, 2)
        if self.tap not in ("pre", "post"):
            raise SequenceError("send tap must be pre or post")
        if self.curve is not None and type(self.curve) is not GainCurve:
            raise SequenceError("expected send gain curve")
        _integer(self.delay_frames, "send delay frames", 0, MAX_LATENCY_FRAMES)


@dataclass(frozen=True, slots=True)
class MixGraph:
    nodes: tuple[MixNode, ...]
    edges: tuple[MixEdge, ...]
    master: str

    def __post_init__(self) -> None:
        _tuple(self.nodes, MixNode, "mix nodes", 2, MAX_NODES)
        _tuple(self.edges, MixEdge, "mix edges", 1, MAX_EDGES)
        _label(self.master, "master node")
        nodes = {node.name: node for node in self.nodes}
        if len(nodes) != len(self.nodes) or self.master not in nodes:
            raise SequenceError("duplicate mix node or missing master")
        if nodes[self.master].track is not None:
            raise SequenceError("master must be a bus")
        tracks = [node.track for node in self.nodes if node.track is not None]
        if not tracks or len(set(tracks)) != len(tracks):
            raise SequenceError("mix requires unique input tracks")
        if sum(len(node.inserts) for node in self.nodes) > MAX_GRAPH_INSERTS:
            raise AudioLimitError("graph insert count exceeds budget")
        if len({(edge.source, edge.target, edge.tap) for edge in self.edges}) != len(self.edges):
            raise SequenceError("duplicate mixer send")
        for edge in self.edges:
            if edge.source not in nodes or edge.target not in nodes:
                raise SequenceError("send refers to nonexistent node")
            if edge.source == self.master or nodes[edge.target].track is not None:
                raise SequenceError("master is terminal and track nodes cannot receive sends")
        for node in self.nodes:
            for insert in node.inserts:
                if type(insert) in KEYED_TYPES and (insert.key_node not in nodes or insert.key_node in (node.name, self.master)):
                    raise SequenceError("key must refer to a different nonmaster graph node")
        order = self.topological_order()
        reachable = {self.master}
        for name in reversed(order):
            if any(edge.source == name and edge.target in reachable for edge in self.edges):
                reachable.add(name)
        if reachable != set(nodes):
            raise SequenceError("every mixer node must route to master")
        live = {node.name for node in self.nodes if node.track is not None}
        for name in order:
            if name in live:
                live.update(edge.target for edge in self.edges if edge.source == name)
        if live != set(nodes):
            raise SequenceError("every mixer bus must be reachable from an input")

    @property
    def track_names(self) -> tuple[str, ...]:
        return tuple(sorted(node.track for node in self.nodes if node.track is not None))

    def dependencies(self) -> tuple[tuple[str, str], ...]:
        """Audio and detector dependencies, without duplicate ordering edges."""
        pairs = {(edge.source, edge.target) for edge in self.edges}
        pairs.update((insert.key_node, node.name) for node in self.nodes
                     for insert in node.inserts if type(insert) in KEYED_TYPES)
        return tuple(sorted(pairs))

    def topological_order(self) -> tuple[str, ...]:
        incoming = {node.name: 0 for node in self.nodes}
        pairs = self.dependencies()
        for source, target in pairs:
            if source not in incoming or target not in incoming:
                raise SequenceError("unknown graph dependency")
            incoming[target] += 1
        ready = sorted(name for name, count in incoming.items() if count == 0)
        order = []
        while ready:
            name = ready.pop(0)
            order.append(name)
            for source, target in pairs:
                if source == name:
                    incoming[target] -= 1
                    if incoming[target] == 0:
                        ready.append(target)
            ready.sort()
        if len(order) != len(self.nodes):
            raise SequenceError("feedback cycle in mixer graph or key dependencies")
        return tuple(order)

    @classmethod
    def direct(cls, tracks: tuple[str, ...], *, gain: float = .5) -> MixGraph:
        if type(tracks) is not tuple or not tracks:
            raise SequenceError("expected direct mixer track names")
        # Prefixing names avoids collision with a track named master. IDs
        # are independent from the project names and have bounded length.
        nodes = tuple(MixNode(f"track-{index:02d}", track) for index, track in enumerate(sorted(tracks)))
        return cls((*nodes, MixNode("master", gain=gain)),
                   tuple(MixEdge(node.name, "master") for node in nodes), "master")


@dataclass(frozen=True, slots=True)
class MixBudget:
    state_bytes: int
    block_bytes: int
    work_units: int
    processing_frames: int
    block_frames: int


def estimate_mix(graph: MixGraph, channels: int, rate: int, frames: int,
                 block_frames: int) -> MixBudget:
    if type(graph) is not MixGraph:
        raise SequenceError("expected MixGraph")
    _integer(channels, "mix channels", 1, 2)
    check_rate(rate)
    _integer(frames, "mix frames", 1, 120 * rate)
    _integer(block_frames, "mix block frames", 1, MAX_EFFECT_BLOCK)
    state = 0
    # Estimate graph sums, fader multiplication, meter and intermediate
    # validation separately from insert arithmetic. Not a timing guarantee.
    work_per_frame = channels * (8 * len(graph.nodes) + 4 * len(graph.edges))
    for node in graph.nodes:
        curves = [node.curve]
        for insert in node.inserts:
            validate_insert(insert, channels, rate)
            memory, work = insert_cost(insert, channels)
            state += memory
            work_per_frame += work
            curves.append(getattr(insert, "curve", None))
        # Automation may extend beyond a *preview* processing region; the
        # full project geometry is checked by the project adapter instead.
        if any(curve is not None and curve.points[-1].frame >= 120 * rate for curve in curves):
            raise SequenceError("automation exceeds offline clock")
    for edge in graph.edges:
        if edge.delay_frames:
            state += edge.delay_frames * channels * 8
            work_per_frame += channels * 4
        if edge.curve is not None:
            if edge.curve.points[-1].frame >= 120 * rate:
                raise SequenceError("send automation exceeds offline clock")
            work_per_frame += channels * 4
    block = min(frames, block_frames) * channels * 8 * (4 * len(graph.nodes) + 16)
    work = work_per_frame * frames
    if state > MAX_GRAPH_STATE_BYTES or block > MAX_GRAPH_BLOCK_BYTES or work > MAX_GRAPH_WORK:
        raise AudioLimitError("mix graph exceeds state, block or work budget")
    return MixBudget(state, block, work, frames, block_frames)


@dataclass(frozen=True, slots=True)
class MixedBlock:
    start: int
    samples: np.ndarray
    nodes: Mapping[str, np.ndarray]


class GraphProcessor:
    """Single-use graph processor; fixed ordered sums and causal insert state.

    A muted node suppresses both pre/post sends but still advances inserts.
    A pre send bypasses fader gain/curve, not inserts or mute. Multiple
    sends are deliberately additive. No implicit stereo panning occurs.
    """
    def __init__(self, graph: MixGraph, channels: int, rate: int, frames: int,
                 block_frames: int = 4096, *, retain_nodes: tuple[str, ...] = ()) -> None:
        self.budget = estimate_mix(graph, channels, rate, frames, block_frames)
        self.graph = graph
        self.channels = channels
        self.rate = rate
        self.frames = frames
        self.position = 0
        self._failed = False
        self._nodes = {node.name: node for node in graph.nodes}
        self._order = graph.topological_order()
        self._incoming = {name: tuple(sorted((edge for edge in graph.edges if edge.target == name),
                                            key=lambda edge: (edge.source, edge.tap)))
                          for name in self._order}
        self._delays = {(edge.source, edge.target, edge.tap): DelayState(edge.delay_frames, channels)
                        for edge in graph.edges if edge.delay_frames}
        self._processors = {node.name: tuple(InsertProcessor(insert, channels, rate) for insert in node.inserts)
                            for node in graph.nodes}
        if (type(retain_nodes) is not tuple or any(type(n) is not str for n in retain_nodes)
                or len(set(retain_nodes)) != len(retain_nodes) or set(retain_nodes) - set(self._nodes)):
            raise SequenceError("unknown or duplicate retained mix node")
        self._retain = retain_nodes

    def process(self, inputs: Mapping[str, np.ndarray], start: int) -> MixedBlock:
        if self._failed:
            raise SequenceError("graph invalid after failed processing")
        if type(start) is not int or start != self.position:
            raise SequenceError("graph requires contiguous blocks starting at zero")
        if not isinstance(inputs, Mapping) or set(inputs) != set(self.graph.track_names):
            raise SequenceError("graph needs exact input track bindings")
        for samples in inputs.values():
            check_signal(samples, self.channels)
        sizes = {samples.shape[1] for samples in inputs.values()}
        if len(sizes) != 1:
            raise SequenceError("graph inputs must have identical frame counts")
        frames = sizes.pop()
        if frames > self.budget.block_frames or start + frames > self.frames:
            raise AudioLimitError("graph block exceeds prepared bounds")
        region = FrameRegion(start, start + frames)
        stages = {}
        try:
            for name in self._order:
                node = self._nodes[name]
                if node.track is not None:
                    values = inputs[node.track].copy()
                else:
                    values = np.zeros((self.channels, frames), dtype=np.float64)
                    for edge in self._incoming[name]:
                        contribution = stages[edge.source][0 if edge.tap == "pre" else 1] * edge.gain
                        if edge.curve is not None:
                            contribution *= edge.curve.values(region)[None, :]
                        if edge.delay_frames:
                            contribution = self._delays[(edge.source, edge.target, edge.tap)].process(contribution)
                        values += contribution
                check_signal(values, self.channels)
                for processor in self._processors[name]:
                    insert = processor.insert
                    detector = (stages[insert.key_node][0 if insert.key_tap == "pre" else 1]
                                if type(insert) in KEYED_TYPES else None)
                    values = processor.process(values, start, detector=detector)
                pre = np.zeros_like(values) if node.mute else values
                post = pre * node.gain
                if node.curve is not None:
                    post *= node.curve.values(region)[None, :]
                check_signal(post, self.channels)
                stages[name] = (pre, post)
        except Exception:
            self._failed = True
            raise
        self.position += frames
        return MixedBlock(start, stages[self.graph.master][1],
                          {name: stages[name][1] for name in self._retain})
