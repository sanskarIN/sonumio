"""Transactional, non-destructive editing of source-bound mix recipes.

Intermediate routing states may be disconnected while an edit transaction
is assembled. Only the final valid graph becomes a new recipe, optionally
subject to verified project preflight. No write or render is implicit.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from .errors import AudioIntegrityError, AudioLimitError
from .sample_mix_effects import MAX_EFFECTS, KEYED_TYPES
from .sample_mix_graph import MAX_EDGES, MAX_NODES, MixGraph, MixNode, MixEdge
from .sample_mix_io import MixRecipe, parse_edge, parse_insert, parse_node, parse_options
from .sample_mix_render import MixRenderOptions, inspect_mix
from .sample_preview_io import parse_curve
from .sample_sequence import SequenceError, _integer, _label
from .sample_sequence_bundle import VerifiedSampleBundle
from .sample_sequence_io import _array, _object
from .sample_sequence_project import _decode, _sha

FORMAT = "sonumio-mix-edit-v1"
MAX_EDIT_BYTES = 1024 * 1024
MAX_OPERATIONS = 256


@dataclass(frozen=True, slots=True)
class MixEditResult:
    recipe: MixRecipe
    previous_sha256: str
    operation_count: int
    project_checked: bool

    @property
    def changed(self) -> bool:
        return self.previous_sha256 != self.recipe.sha256

    def summary(self) -> dict:
        return {"protocol": "sonumio-mix-edit-result-v1", "previous_sha256": self.previous_sha256,
                "recipe_sha256": self.recipe.sha256, "bundle_sha256": self.recipe.bundle_sha256,
                "changed": self.changed, "operation_count": self.operation_count,
                "project_preflight_verified": self.project_checked,
                "audio_rendered": False, "source_mutated": False}


class _Draft:
    def __init__(self, recipe: MixRecipe) -> None:
        self.nodes = {node.name: node for node in recipe.graph.nodes}
        self.edges = list(recipe.graph.edges)
        self.master = recipe.graph.master
        self.options = recipe.options

    def node(self, name: object) -> MixNode:
        _label(name, "edit node")
        if name not in self.nodes:
            raise SequenceError(f"unknown mix edit node: {name}")
        return self.nodes[name]

    def edge_index(self, source: object, target: object, tap: object) -> int:
        _label(source, "edit send source")
        _label(target, "edit send target")
        if tap not in ("pre", "post"):
            raise SequenceError("unknown edit send tap")
        for index, edge in enumerate(self.edges):
            if (edge.source, edge.target, edge.tap) == (source, target, tap):
                return index
        raise SequenceError("unknown mix edit send")

    def add_node(self, raw: object) -> None:
        node = parse_node(raw)
        if node.name in self.nodes:
            raise SequenceError("mix edit adds duplicate node")
        if len(self.nodes) >= MAX_NODES:
            raise AudioLimitError("mix edit node budget exceeded")
        self.nodes[node.name] = node

    def remove_node(self, name: object) -> None:
        node = self.node(name)
        if any(node.name in (edge.source, edge.target) for edge in self.edges):
            raise SequenceError("disconnect node sends before removal")
        if any(type(insert) in KEYED_TYPES and insert.key_node == node.name
               for other in self.nodes.values() for insert in other.inserts):
            raise SequenceError("disconnect detector key references before removal")
        if node.name == self.master or node.name in self.options.retain_nodes:
            raise SequenceError("change master or retained nodes before removal")
        del self.nodes[node.name]

    def rename_node(self, old: object, new: object) -> None:
        node = self.node(old)
        _label(new, "new mix node name")
        if old == new:
            return
        if new in self.nodes:
            raise SequenceError("mix edit rename collides with node")
        # Preserve authored node ordering and update both endpoint references.
        self.nodes = {new if name == old else name: replace(value, name=new) if name == old else value
                      for name, value in self.nodes.items()}
        self.edges = [replace(edge, source=new if edge.source == old else edge.source,
                              target=new if edge.target == old else edge.target) for edge in self.edges]
        self.nodes = {name: replace(value, inserts=tuple(
            replace(insert, key_node=new) if type(insert) in KEYED_TYPES and insert.key_node == old else insert
            for insert in value.inserts)) for name, value in self.nodes.items()}
        if self.master == old:
            self.master = new
        self.options = replace(self.options, retain_nodes=tuple(new if name == old else name
                                                                 for name in self.options.retain_nodes))

    def add_edge(self, raw: object) -> None:
        edge = parse_edge(raw)
        self.node(edge.source)
        self.node(edge.target)
        if any((other.source, other.target, other.tap) == (edge.source, edge.target, edge.tap) for other in self.edges):
            raise SequenceError("mix edit adds duplicate send")
        if len(self.edges) >= MAX_EDGES:
            raise AudioLimitError("mix edit send budget exceeded")
        self.edges.append(edge)

    def change_node(self, raw: dict) -> None:
        obj = _object(raw, {"op", "name"}, {"gain", "curve", "mute", "track"}, "set node")
        node = self.node(obj["name"])
        changes = {key: value for key, value in obj.items() if key not in ("op", "name")}
        if not changes:
            raise SequenceError("set node requires a change field")
        if "curve" in changes:
            changes["curve"] = parse_curve(changes["curve"])
        self.nodes[node.name] = replace(node, **changes)

    def change_insert(self, raw: dict) -> None:
        op = raw["op"]
        required = {"op", "node", "index"}
        if op in ("insert-add", "insert-replace"):
            required.add("insert")
        if op == "insert-move":
            required.add("destination")
        obj = _object(raw, required, set(), "insert edit")
        node = self.node(obj["node"])
        chain = list(node.inserts)
        index = _integer(obj["index"], "insert index", 0, len(chain) if op == "insert-add" else len(chain) - 1)
        if op == "insert-add":
            if len(chain) >= MAX_EFFECTS:
                raise AudioLimitError("mix edit insert chain budget exceeded")
            chain.insert(index, parse_insert(obj["insert"]))
        elif op == "insert-remove":
            del chain[index]
        elif op == "insert-replace":
            chain[index] = parse_insert(obj["insert"])
        else:
            destination = _integer(obj["destination"], "insert destination", 0, len(chain) - 1)
            chain.insert(destination, chain.pop(index))
        self.nodes[node.name] = replace(node, inserts=tuple(chain))

    def change_edge(self, raw: dict) -> None:
        op = raw["op"]
        required = {"op", "source", "target", "tap"}
        optional = {"gain", "curve", "delay_frames"} if op == "send-set" else set()
        obj = _object(raw, required, optional, "send edit")
        index = self.edge_index(obj["source"], obj["target"], obj["tap"])
        if op == "send-remove":
            del self.edges[index]
        else:
            changes = {key: obj[key] for key in ("gain", "curve", "delay_frames") if key in obj}
            if not changes:
                raise SequenceError("send-set requires a change field")
            if "curve" in changes:
                changes["curve"] = parse_curve(changes["curve"])
            self.edges[index] = replace(self.edges[index], **changes)

    def apply(self, raw: object) -> None:
        if type(raw) is not dict or type(raw.get("op")) is not str:
            raise SequenceError("mix edit operation must declare op")
        op = raw["op"]
        if op == "node-add":
            self.add_node(_object(raw, {"op", "node"}, set(), op)["node"])
        elif op == "node-remove":
            self.remove_node(_object(raw, {"op", "name"}, set(), op)["name"])
        elif op == "node-rename":
            obj = _object(raw, {"op", "name", "new_name"}, set(), op)
            self.rename_node(obj["name"], obj["new_name"])
        elif op == "node-set":
            self.change_node(raw)
        elif op in ("insert-add", "insert-remove", "insert-replace", "insert-move"):
            self.change_insert(raw)
        elif op == "send-add":
            self.add_edge(_object(raw, {"op", "edge"}, set(), op)["edge"])
        elif op in ("send-remove", "send-set"):
            self.change_edge(raw)
        elif op == "master-set":
            self.master = self.node(_object(raw, {"op", "name"}, set(), op)["name"]).name
        elif op == "options-set":
            self.options = parse_options(_object(raw, {"op", "options"}, set(), op)["options"])
        else:
            raise SequenceError(f"unknown mix edit operation: {op}")

    def finish(self, original: MixRecipe) -> MixRecipe:
        graph = MixGraph(tuple(self.nodes.values()), tuple(self.edges), self.master)
        # Even without an attached bundle, a retained output must exist.
        if set(self.options.retain_nodes) - set(self.nodes) or graph.master in self.options.retain_nodes:
            raise SequenceError("mix edit retains nonexistent or master node")
        return MixRecipe(original.bundle_sha256, graph, self.options)


def apply_mix_edits(recipe: MixRecipe, data: bytes, *, bundle: VerifiedSampleBundle | None = None) -> MixEditResult:
    if type(recipe) is not MixRecipe:
        raise SequenceError("expected original mix recipe")
    if type(data) is not bytes or not 1 <= len(data) <= MAX_EDIT_BYTES:
        raise AudioLimitError("mix edit transaction exceeds byte budget")
    obj = _object(_decode(data), {"format", "expected_recipe_sha256", "operations"},
                  {"expected_result_sha256"}, "mix edit transaction")
    if obj["format"] != FORMAT:
        raise SequenceError("unsupported mix edit format")
    _sha(obj["expected_recipe_sha256"])
    previous = recipe.sha256
    if previous != obj["expected_recipe_sha256"]:
        raise AudioIntegrityError("mix edit original recipe digest mismatch")
    if "expected_result_sha256" in obj:
        _sha(obj["expected_result_sha256"])
    operations = _array(obj["operations"], MAX_OPERATIONS, "mix edit operations")
    if not operations:
        raise SequenceError("mix edit requires at least one operation")
    if bundle is not None:
        if type(bundle) is not VerifiedSampleBundle or bundle.archive_sha256 != recipe.bundle_sha256:
            raise AudioIntegrityError("mix edit project bundle digest mismatch")
    draft = _Draft(recipe)
    for index, operation in enumerate(operations):
        try:
            draft.apply(operation)
        except SequenceError as exc:
            raise SequenceError(f"mix edit operation {index}: {exc}") from exc
    result = draft.finish(recipe)
    result.encode()
    if "expected_result_sha256" in obj and result.sha256 != obj["expected_result_sha256"]:
        raise AudioIntegrityError("mix edit result digest mismatch")
    if bundle is not None:
        inspect_mix(bundle.project, result.graph, result.options)
    return MixEditResult(result, previous, len(operations), bundle is not None)
