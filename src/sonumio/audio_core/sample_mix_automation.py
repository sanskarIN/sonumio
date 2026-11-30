"""Musical-clock automation compiler for sample mixer faders and sends.

Authored integer ticks (or explicit meter addresses) are converted by the
project's exact tempo clock. Tick-linear ramps are split at tempo changes
before converting to absolute frame gain points. This preserves their intended
musical slope between rounded knots; it is not an unrounded continuous-time
control signal. Quantization collisions are explicit and reported.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from fractions import Fraction

from .errors import AudioIntegrityError, AudioLimitError
from .sample_mix_effects import GainInsert
from .sample_mix_graph import MixGraph
from .sample_mix_io import MixRecipe
from .sample_mix_render import inspect_mix
from .sample_musical_grid import MeterChange, MeterMap, MusicalPosition, MAX_METER_CHANGES
from .sample_sequence import SequenceError, TempoMap, MAX_TICKS, _integer, _label, _number, compile_sequence
from .sample_sequence_bundle import VerifiedSampleBundle
from .sample_sequence_io import _array, _object
from .sample_sequence_preview import GainCurve, GainPoint, MAX_GAIN_POINTS
from .sample_sequence_project import _decode, _sha

FORMAT = "sonumio-musical-automation-v1"
MAX_AUTOMATION_BYTES = 2 * 1024 * 1024
MAX_LANES = 128
MAX_AUTHORED_POINTS = 16_384


@dataclass(frozen=True, slots=True)
class TickGainPoint:
    tick: int
    gain: float

    def __post_init__(self) -> None:
        _integer(self.tick, "automation tick", 0, MAX_TICKS)
        _number(self.gain, "automation gain", 0, 2)


@dataclass(frozen=True, slots=True)
class TickGainCurve:
    points: tuple[TickGainPoint, ...]
    mode: str = "linear"
    domain: str = "tick"

    def __post_init__(self) -> None:
        if (type(self.points) is not tuple or not 1 <= len(self.points) <= MAX_GAIN_POINTS
                or any(type(point) is not TickGainPoint for point in self.points)):
            raise SequenceError("expected bounded musical automation points")
        if any(a.tick >= b.tick for a,b in zip(self.points,self.points[1:])):
            raise SequenceError("automation ticks must strictly increase")
        if self.mode not in ("linear", "hold") or self.domain not in ("tick", "frame"):
            raise SequenceError("invalid automation interpolation mode or domain")


@dataclass(frozen=True, slots=True)
class AutomationCompilation:
    curve: GainCurve
    authored_points: int
    tempo_knots_added: int
    collapsed_points: int
    first_frame: int
    last_frame: int


def compile_gain_curve(curve: TickGainCurve, tempo: TempoMap, rate: int, *, length_ticks: int,
                       tail_frames: int = 0, collision: str = "reject") -> AutomationCompilation:
    if type(curve) is not TickGainCurve or type(tempo) is not TempoMap:
        raise SequenceError("expected musical curve and tempo map")
    _integer(length_ticks, "automation project ticks", 1, MAX_TICKS)
    _integer(tail_frames, "automation tail frames", 0, 120 * 192000)
    if collision not in ("reject", "last"):
        raise SequenceError("automation collision must be reject or last")
    clock = tempo.clock(rate)
    full_frames = clock.frame(length_ticks) + tail_frames
    if not 1 <= full_frames <= 120 * rate:
        raise AudioLimitError("automation project duration exceeds offline clock")
    if curve.points[-1].tick > length_ticks:
        raise SequenceError("automation tick exceeds project length")
    expanded = []
    boundaries = tuple(point.tick for point in tempo.points[1:])
    for index, point in enumerate(curve.points):
        if index and curve.mode == "linear" and curve.domain == "tick":
            previous = curve.points[index - 1]
            for tick in boundaries:
                if previous.tick < tick < point.tick:
                    fraction = Fraction(tick - previous.tick, point.tick - previous.tick)
                    gain = float(previous.gain) + (float(point.gain) - float(previous.gain)) * float(fraction)
                    expanded.append(TickGainPoint(tick, min(2., max(0., gain))))
        expanded.append(point)
    added = len(expanded) - len(curve.points)
    frame_points: list[GainPoint] = []
    collapsed = 0
    for point in expanded:
        frame = clock.frame(point.tick)
        if frame >= full_frames:
            raise SequenceError("automation point rounds outside project frames; declare a tail or move the point")
        converted = GainPoint(frame, point.gain)
        if frame_points and frame_points[-1].frame == frame:
            if frame_points[-1].gain != converted.gain and collision == "reject":
                raise SequenceError("distinct automation values quantize to the same sample frame")
            frame_points[-1] = converted
            collapsed += 1
        else:
            frame_points.append(converted)
        if len(frame_points) > MAX_GAIN_POINTS:
            raise AudioLimitError("compiled tempo-aware automation exceeds point budget")
    result = GainCurve(tuple(frame_points), curve.mode)
    return AutomationCompilation(result, len(curve.points), added, collapsed,
                                 result.points[0].frame, result.points[-1].frame)


@dataclass(frozen=True, slots=True, order=True)
class AutomationTarget:
    kind: str
    node: str
    insert_index: int | None = None
    target: str | None = None
    tap: str | None = None

    def __post_init__(self) -> None:
        _label(self.node, "automation node")
        if self.kind == "fader":
            if self.insert_index is not None or self.target is not None or self.tap is not None:
                raise SequenceError("fader automation has no send or insert fields")
        elif self.kind == "insert-gain":
            _integer(self.insert_index, "automation insert index", 0, 7)
            if self.target is not None or self.tap is not None:
                raise SequenceError("insert automation has no send fields")
        elif self.kind == "send":
            _label(self.target, "automation send target")
            if self.tap not in ("pre", "post") or self.insert_index is not None:
                raise SequenceError("send automation requires an explicit tap")
        else:
            raise SequenceError("unknown gain automation target")


@dataclass(frozen=True, slots=True)
class AutomationLane:
    target: AutomationTarget
    curve: TickGainCurve | None

    def __post_init__(self) -> None:
        if type(self.target) is not AutomationTarget or (self.curve is not None and type(self.curve) is not TickGainCurve):
            raise SequenceError("invalid musical automation lane")


@dataclass(frozen=True, slots=True)
class AutomationScore:
    expected_recipe_sha256: str
    lanes: tuple[AutomationLane, ...]
    collision: str = "reject"
    expected_result_sha256: str | None = None

    def __post_init__(self) -> None:
        _sha(self.expected_recipe_sha256)
        if self.expected_result_sha256 is not None:
            _sha(self.expected_result_sha256)
        if (type(self.lanes) is not tuple or not 1 <= len(self.lanes) <= MAX_LANES
                or any(type(lane) is not AutomationLane for lane in self.lanes)):
            raise SequenceError("expected bounded musical automation lanes")
        if len({lane.target for lane in self.lanes}) != len(self.lanes):
            raise SequenceError("duplicate musical automation target")
        if sum(len(lane.curve.points) for lane in self.lanes if lane.curve is not None) > MAX_AUTHORED_POINTS:
            raise AudioLimitError("musical automation total point budget exceeded")
        if self.collision not in ("reject", "last"):
            raise SequenceError("unknown musical automation collision policy")


def parse_automation(data: bytes, *, ppq: int) -> AutomationScore:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_AUTOMATION_BYTES:
        raise AudioLimitError("automation score exceeds byte budget")
    _integer(ppq, "automation PPQ", 1, 9600)
    obj = _object(_decode(data), {"format", "expected_recipe_sha256", "lanes"},
                  {"collision", "expected_result_sha256", "meter"}, "musical automation score")
    if obj["format"] != FORMAT:
        raise SequenceError("unsupported musical automation score format")
    meter = None
    if "meter" in obj:
        changes = tuple(MeterChange(**_object(change, {"bar", "numerator", "denominator"}, set(), "automation meter"))
                        for change in _array(obj["meter"], MAX_METER_CHANGES, "automation meter changes"))
        meter = MeterMap(ppq, changes).clock()
    lanes = []
    for raw in _array(obj["lanes"], MAX_LANES, "automation lanes"):
        lane = _object(raw, {"target", "curve"}, set(), "automation lane")
        target = AutomationTarget(**_object(lane["target"], {"kind", "node"}, {"insert_index", "target", "tap"}, "automation target"))
        if lane["curve"] is None:
            lanes.append(AutomationLane(target, None))
            continue
        curve = _object(lane["curve"], {"points"}, {"mode", "domain"}, "musical gain curve")
        points = []
        for item in _array(curve["points"], MAX_GAIN_POINTS, "musical gain points"):
            point = _object(item, {"gain"}, {"tick", "position"}, "musical gain point")
            if ("tick" in point) == ("position" in point):
                raise SequenceError("automation point requires exactly one tick or meter position")
            if "tick" in point:
                tick = point["tick"]
            else:
                if meter is None:
                    raise SequenceError("meter-addressed automation requires an explicit meter map")
                position = MusicalPosition(**_object(point["position"], {"bar"}, {"beat", "tick"}, "automation musical position"))
                tick = meter.tick_at(position)
            points.append(TickGainPoint(tick, point["gain"]))
        lanes.append(AutomationLane(target, TickGainCurve(tuple(points), curve.get("mode", "linear"), curve.get("domain", "tick"))))
    return AutomationScore(obj["expected_recipe_sha256"], tuple(lanes), obj.get("collision", "reject"), obj.get("expected_result_sha256"))


@dataclass(frozen=True, slots=True)
class AutomationLaneResult:
    target: AutomationTarget
    compilation: AutomationCompilation | None


@dataclass(frozen=True, slots=True)
class AutomationResult:
    recipe: MixRecipe
    previous_sha256: str
    lanes: tuple[AutomationLaneResult, ...]

    def as_dict(self) -> dict:
        return {"protocol": "sonumio-musical-automation-result-v1", "previous_sha256": self.previous_sha256,
                "recipe_sha256": self.recipe.sha256, "bundle_sha256": self.recipe.bundle_sha256,
                "changed": self.previous_sha256 != self.recipe.sha256,
                "lanes": [asdict(lane) for lane in self.lanes], "source_mutated": False,
                "compiled_frame_automation": True, "audio_rendered": False}


def apply_automation(bundle: VerifiedSampleBundle, recipe: MixRecipe, score: AutomationScore) -> AutomationResult:
    if type(bundle) is not VerifiedSampleBundle or type(recipe) is not MixRecipe or type(score) is not AutomationScore:
        raise SequenceError("expected verified project, recipe and automation score")
    if bundle.archive_sha256 != recipe.bundle_sha256 or score.expected_recipe_sha256 != recipe.sha256:
        raise AudioIntegrityError("automation project or recipe digest mismatch")
    project = bundle.project
    inspect_mix(project, recipe.graph, recipe.options)
    nodes = {node.name: node for node in recipe.graph.nodes}
    edges = {(edge.source,edge.target,edge.tap):edge for edge in recipe.graph.edges}
    reports = []
    total = 0
    for lane in score.lanes:
        target = lane.target
        if target.node not in nodes:
            raise SequenceError("automation target node is missing")
        compiled = (compile_gain_curve(lane.curve, project.sequence.tempo, project.sample_rate,
                                       length_ticks=project.sequence.length_ticks, tail_frames=project.tail_frames,
                                       collision=score.collision) if lane.curve is not None else None)
        frame_curve = compiled.curve if compiled is not None else None
        total += len(frame_curve.points) if frame_curve is not None else 0
        if total > MAX_AUTHORED_POINTS:
            raise AudioLimitError("compiled automation total point budget exceeded")
        node = nodes[target.node]
        if target.kind == "fader":
            nodes[target.node] = replace(node, curve=frame_curve)
        elif target.kind == "insert-gain":
            index = target.insert_index
            if index >= len(node.inserts) or type(node.inserts[index]) is not GainInsert:
                raise SequenceError("automation insert target must be an existing gain insert")
            chain = list(node.inserts)
            chain[index] = replace(chain[index], curve=frame_curve)
            nodes[target.node] = replace(node, inserts=tuple(chain))
        else:
            key = (target.node,target.target,target.tap)
            if key not in edges:
                raise SequenceError("automation send target is missing")
            edges[key] = replace(edges[key], curve=frame_curve)
        reports.append(AutomationLaneResult(target, compiled))
    graph = MixGraph(tuple(nodes.values()), tuple(edges.values()), recipe.graph.master)
    result = replace(recipe, graph=graph)
    result.encode()
    inspect_mix(project, graph, result.options)
    if score.expected_result_sha256 is not None and score.expected_result_sha256 != result.sha256:
        raise AudioIntegrityError("compiled automation result digest mismatch")
    return AutomationResult(result, recipe.sha256, tuple(reports))
