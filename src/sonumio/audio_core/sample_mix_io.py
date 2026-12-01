"""Strict bounded JSON interchange for mixer graph and render options."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256

from .errors import AudioLimitError
from .sample_mix_biquad import BiquadInsert
from .sample_mix_dynamics import NoiseGate, SoftSaturation, StereoWidth
from .sample_mix_effects import (
    ChannelMatrix, DelayInsert, FIRInsert, GainInsert, MAX_EFFECTS, MAX_FIR_TAPS,
    OnePoleFilter, PeakCompressor, StereoBalance, KeyedCompressor, KeyedGate,
)
from .sample_mix_modulation import ModulatedDelayInsert, RingModInsert, TremoloInsert
from .sample_mix_room import RoomInsert
from .sample_mix_convolution import ConvolutionInsert, MAX_IR_TAPS
from .sample_mix_latency import LatencyDelayInsert, LookaheadLimiterInsert
from .sample_mix_graph import MAX_EDGES, MAX_NODES, MixEdge, MixGraph, MixNode
from .sample_mix_render import MixRenderOptions
from .sample_preview_io import parse_curve
from .sample_sequence import SequenceError
from .sample_sequence_io import _array, _object
from .sample_sequence_preview import FrameRegion
from .sample_sequence_project import _decode, _json, _sha

FORMAT = "sonumio-mix-recipe-v1"
MAX_MIX_JSON = 1024 * 1024

INSERT_NAMES = {
    LatencyDelayInsert: "latency-delay", LookaheadLimiterInsert: "lookahead-limiter",
    ConvolutionInsert: "convolution",
    RoomInsert: "room",
    TremoloInsert: "tremolo", RingModInsert: "ring-mod", ModulatedDelayInsert: "mod-delay",
    GainInsert: "gain", StereoBalance: "balance", ChannelMatrix: "matrix",
    FIRInsert: "fir", DelayInsert: "delay", PeakCompressor: "compressor", OnePoleFilter: "one-pole",
    BiquadInsert: "biquad", NoiseGate: "gate", SoftSaturation: "saturation", StereoWidth: "width", KeyedCompressor: "keyed-compressor", KeyedGate: "keyed-gate",
}


def insert_object(insert) -> dict:
    if type(insert) not in INSERT_NAMES:
        raise SequenceError("unsupported insert")
    return {"kind": INSERT_NAMES[type(insert)], **asdict(insert)}


def parse_insert(raw: object):
    if type(raw) is not dict or type(raw.get("kind")) is not str:
        raise SequenceError("insert must declare kind")
    kind = raw["kind"]
    if kind == "latency-delay":
        obj = _object(raw, {"kind", "frames"}, set(), "latency delay insert")
        return LatencyDelayInsert(obj["frames"])
    if kind == "lookahead-limiter":
        obj = _object(raw, {"kind"}, {"ceiling", "lookahead_frames", "release_ms"}, "lookahead limiter insert")
        return LookaheadLimiterInsert(**{key: value for key, value in obj.items() if key != "kind"})
    if kind == "convolution":
        obj = _object(raw, {"kind", "taps"}, {"partition_frames", "dry", "wet"}, "convolution insert")
        return ConvolutionInsert(tuple(_array(obj["taps"], MAX_IR_TAPS, "convolution taps")),
                                 **{key: value for key, value in obj.items() if key not in ("kind", "taps")})
    if kind == "room":
        obj = _object(raw, {"kind", "delays"}, {"feedback", "damping", "dry", "wet", "stereo_offset_frames", "wet_width"}, "room insert")
        return RoomInsert(tuple(_array(obj["delays"], 4, "room delays")), **{key: value for key, value in obj.items() if key not in ("kind", "delays")})
    if kind in ("tremolo", "ring-mod", "mod-delay"):
        constructors = {
            "tremolo": (TremoloInsert, set(), {"frequency_hz", "depth", "phase", "stereo_phase", "waveform"}),
            "ring-mod": (RingModInsert, set(), {"frequency_hz", "mix", "phase", "stereo_phase"}),
            "mod-delay": (ModulatedDelayInsert, {"center_frames"}, {"depth_frames", "frequency_hz", "dry", "wet", "feedback", "phase", "stereo_phase", "waveform", "feedback_mode"}),
        }
        constructor, required, optional = constructors[kind]
        obj = _object(raw, required | {"kind"}, optional, "modulation insert")
        return constructor(**{key: value for key, value in obj.items() if key != "kind"})
    if kind == "gain":
        obj = _object(raw, {"kind"}, {"gain", "curve"}, "gain insert")
        return GainInsert(obj.get("gain", 1.), parse_curve(obj.get("curve")))
    if kind == "balance":
        obj = _object(raw, {"kind"}, {"balance"}, "balance insert")
        return StereoBalance(obj.get("balance", 0.))
    if kind == "matrix":
        obj = _object(raw, {"kind", "rows"}, set(), "matrix insert")
        return ChannelMatrix(tuple(tuple(_array(row, 2, "matrix row"))
                                   for row in _array(obj["rows"], 2, "matrix rows")))
    if kind == "fir":
        obj = _object(raw, {"kind", "taps"}, set(), "FIR insert")
        return FIRInsert(tuple(_array(obj["taps"], MAX_FIR_TAPS, "FIR taps")))
    if kind == "delay":
        obj = _object(raw, {"kind", "frames"}, {"dry", "wet", "feedback"}, "delay insert")
        return DelayInsert(**{key: value for key, value in obj.items() if key != "kind"})
    if kind == "compressor":
        obj = _object(raw, {"kind"}, {"threshold", "ratio", "attack_ms", "release_ms", "makeup"}, "compressor insert")
        return PeakCompressor(**{key: value for key, value in obj.items() if key != "kind"})
    if kind == "one-pole":
        obj = _object(raw, {"kind", "cutoff_hz"}, {"mode"}, "filter insert")
        return OnePoleFilter(**{key: value for key, value in obj.items() if key != "kind"})
    if kind == "biquad":
        obj = _object(raw, {"kind", "mode", "frequency_hz"}, {"q", "gain_db", "shelf_slope"}, "biquad insert")
        return BiquadInsert(**{key: value for key, value in obj.items() if key != "kind"})
    if kind == "gate":
        obj = _object(raw, {"kind"}, {"open_threshold", "close_threshold", "attack_ms", "release_ms", "hold_ms", "floor"}, "gate insert")
        return NoiseGate(**{key: value for key, value in obj.items() if key != "kind"})
    if kind == "saturation":
        obj = _object(raw, {"kind"}, {"drive", "mix"}, "saturation insert")
        return SoftSaturation(**{key: value for key, value in obj.items() if key != "kind"})
    if kind == "width":
        obj = _object(raw, {"kind"}, {"width"}, "width insert")
        return StereoWidth(**{key: value for key, value in obj.items() if key != "kind"})
    if kind in ("keyed-compressor", "keyed-gate"):
        obj = _object(raw, {"kind", "key_node"}, {"config", "key_tap"}, "keyed insert")
        if kind == "keyed-compressor":
            config = parse_insert({**_object(obj.get("config", {}), set(), {"threshold", "ratio", "attack_ms", "release_ms", "makeup"}, "keyed compressor settings"), "kind": "compressor"})
            return KeyedCompressor(obj["key_node"], config, obj.get("key_tap", "post"))
        config = parse_insert({**_object(obj.get("config", {}), set(), {"open_threshold", "close_threshold", "attack_ms", "release_ms", "hold_ms", "floor"}, "keyed gate settings"), "kind": "gate"})
        return KeyedGate(obj["key_node"], config, obj.get("key_tap", "post"))
    raise SequenceError("unknown insert kind")


def graph_object(graph: MixGraph) -> dict:
    if type(graph) is not MixGraph:
        raise SequenceError("expected mix graph")
    nodes = [{**asdict(node), "inserts": [insert_object(insert) for insert in node.inserts]}
             for node in graph.nodes]
    return {"nodes": nodes, "edges": [{key: value for key, value in asdict(edge).items() if key != "delay_frames" or value} for edge in graph.edges], "master": graph.master}


def parse_node(raw: object) -> MixNode:
    node = _object(raw, {"name"}, {"track", "inserts", "gain", "curve", "mute"}, "mix node")
    return MixNode(**{**node, "curve": parse_curve(node.get("curve")),
                      "inserts": tuple(parse_insert(insert) for insert in
                                       _array(node.get("inserts", []), MAX_EFFECTS, "inserts"))})


def parse_edge(raw: object) -> MixEdge:
    edge = _object(raw, {"source", "target"}, {"gain", "tap", "curve", "delay_frames"}, "mix edge")
    return MixEdge(**{**edge, "curve": parse_curve(edge.get("curve"))})


def parse_graph(raw: object) -> MixGraph:
    obj = _object(raw, {"nodes", "edges", "master"}, set(), "mix graph")
    nodes = tuple(parse_node(value) for value in _array(obj["nodes"], MAX_NODES, "mix nodes"))
    edges = tuple(parse_edge(edge) for edge in _array(obj["edges"], MAX_EDGES, "mix edges"))
    return MixGraph(nodes, edges, obj["master"])


def parse_options(raw: object) -> MixRenderOptions:
    obj = _object(raw, {"region"}, {"block_frames", "retain_nodes"}, "mix options")
    region = FrameRegion(**_object(obj["region"], {"start", "stop"}, set(), "mix region"))
    return MixRenderOptions(region, obj.get("block_frames", 4096),
                            tuple(_array(obj.get("retain_nodes", []), 16, "retained nodes")))




@dataclass(frozen=True, slots=True)
class MixRecipe:
    bundle_sha256: str
    graph: MixGraph
    options: MixRenderOptions

    def __post_init__(self) -> None:
        _sha(self.bundle_sha256)
        if type(self.graph) is not MixGraph or type(self.options) is not MixRenderOptions:
            raise SequenceError("expected mix graph and render options")

    def as_object(self) -> dict:
        return {"format": FORMAT, "bundle_sha256": self.bundle_sha256,
                "graph": graph_object(self.graph), "options": asdict(self.options)}

    def encode(self) -> bytes:
        data = _json(self.as_object())
        if len(data) > MAX_MIX_JSON:
            raise AudioLimitError("mix recipe exceeds byte budget")
        return data

    @property
    def sha256(self) -> str:
        return sha256(self.encode()).hexdigest()


def parse_recipe(data: bytes) -> MixRecipe:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_MIX_JSON:
        raise SequenceError("mix recipe exceeds byte budget or is empty")
    obj = _object(_decode(data), {"format", "bundle_sha256", "graph", "options"}, set(), "mix recipe")
    if obj["format"] != FORMAT:
        raise SequenceError("unsupported mix recipe format")
    return MixRecipe(obj["bundle_sha256"], parse_graph(obj["graph"]), parse_options(obj["options"]))
