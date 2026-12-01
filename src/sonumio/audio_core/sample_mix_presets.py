"""Source-neutral, clock-bound mixer insert presets and atomic applications.

Frame delays, FIR coefficients and filters have physical clock semantics.
Presets deliberately bind the sample rate and channel count. Applying a
preset never silently resamples its impulse responses or transfers automation
or sidechain references from an unrelated project.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from hashlib import sha256

from .contracts import check_rate
from .errors import AudioIntegrityError, AudioLimitError
from .sample_mix_effects import INSERT_TYPES, KEYED_TYPES, MAX_EFFECTS, Insert, validate_insert
from .sample_mix_graph import MAX_NODES, MixGraph, MixNode
from .sample_mix_io import MixRecipe, insert_object, parse_insert
from .sample_mix_render import inspect_mix
from .sample_sequence import SequenceError, _integer, _label, _number
from .sample_sequence_bundle import VerifiedSampleBundle
from .sample_sequence_io import _array, _object
from .sample_sequence_project import _decode, _json, _sha

FORMAT = "sonumio-mix-preset-v1"
BANK_FORMAT = "sonumio-mix-preset-bank-v1"
APPLICATION_FORMAT = "sonumio-mix-preset-application-v1"
MAX_PRESET_BYTES = 512 * 1024
MAX_BANK_BYTES = 2 * 1024 * 1024
MAX_PRESETS = 64


@dataclass(frozen=True, slots=True)
class MixPreset:
    name: str
    sample_rate: int
    channels: int
    inserts: tuple[Insert, ...]
    fader_gain: float | None = None
    description: str = ""

    def __post_init__(self) -> None:
        _label(self.name, "preset name")
        check_rate(self.sample_rate)
        _integer(self.channels, "preset channels", 1, 2)
        if (type(self.inserts) is not tuple or len(self.inserts) > MAX_EFFECTS
                or any(type(insert) not in INSERT_TYPES for insert in self.inserts)):
            raise SequenceError("expected bounded preset insert chain")
        if self.fader_gain is not None:
            _number(self.fader_gain, "preset fader gain", 0, 4)
        if (type(self.description) is not str or len(self.description) > 512
                or any(ord(c) < 32 and c not in "\n\t" for c in self.description)):
            raise SequenceError("invalid preset description")
        for insert in self.inserts:
            if type(insert) in KEYED_TYPES or getattr(insert, "curve", None) is not None:
                raise SequenceError("presets cannot contain project-bound detector or automation references")
            validate_insert(insert, self.channels, self.sample_rate)

    def as_object(self) -> dict:
        return {"format": FORMAT, "name": self.name, "sample_rate": self.sample_rate,
                "channels": self.channels, "inserts": [insert_object(item) for item in self.inserts],
                "fader_gain": self.fader_gain, "description": self.description}

    def encode(self) -> bytes:
        raw = _json(self.as_object())
        if len(raw) > MAX_PRESET_BYTES:
            raise AudioLimitError("mix preset exceeds byte budget")
        return raw

    @property
    def sha256(self) -> str:
        return sha256(self.encode()).hexdigest()


def parse_preset(data: bytes) -> MixPreset:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_PRESET_BYTES:
        raise SequenceError("invalid preset byte size")
    obj = _object(_decode(data), {"format", "name", "sample_rate", "channels", "inserts"},
                  {"fader_gain", "description"}, "mix preset")
    if obj["format"] != FORMAT:
        raise SequenceError("unsupported mix preset format")
    inserts = tuple(parse_insert(raw) for raw in _array(obj["inserts"], MAX_EFFECTS, "preset inserts"))
    return MixPreset(obj["name"], obj["sample_rate"], obj["channels"], inserts,
                     obj.get("fader_gain"), obj.get("description", ""))


def capture_preset(bundle: VerifiedSampleBundle, recipe: MixRecipe, node_name: str, name: str,
                   *, include_fader: bool = False, description: str = "") -> MixPreset:
    if type(bundle) is not VerifiedSampleBundle or type(recipe) is not MixRecipe:
        raise SequenceError("expected verified bundle and recipe")
    if bundle.archive_sha256 != recipe.bundle_sha256:
        raise AudioIntegrityError("preset capture source bundle mismatch")
    if type(include_fader) is not bool:
        raise SequenceError("include_fader must be boolean")
    _label(node_name, "capture node")
    node = next((n for n in recipe.graph.nodes if n.name == node_name), None)
    if node is None:
        raise SequenceError("unknown preset capture node")
    if include_fader and node.curve is not None:
        raise SequenceError("cannot capture an automated fader as a static preset")
    inspect_mix(bundle.project, recipe.graph, recipe.options)
    preset = MixPreset(name, bundle.project.sample_rate, bundle.project.channels, node.inserts,
                       node.gain if include_fader else None, description)
    preset.encode()
    return preset


@dataclass(frozen=True, slots=True)
class PresetBank:
    presets: tuple[MixPreset, ...]

    def __post_init__(self) -> None:
        if (type(self.presets) is not tuple or not 1 <= len(self.presets) <= MAX_PRESETS
                or any(type(item) is not MixPreset for item in self.presets)):
            raise SequenceError("expected bounded preset bank")
        if len({item.name for item in self.presets}) != len(self.presets):
            raise SequenceError("duplicate preset names")

    def encode(self) -> bytes:
        records = [{"preset": item.as_object(), "sha256": item.sha256} for item in self.presets]
        raw = _json({"format": BANK_FORMAT, "presets": records})
        if len(raw) > MAX_BANK_BYTES:
            raise AudioLimitError("preset bank exceeds byte budget")
        return raw

    @property
    def sha256(self) -> str:
        return sha256(self.encode()).hexdigest()

    def find(self, name: str) -> MixPreset:
        _label(name, "preset selection")
        for preset in self.presets:
            if preset.name == name:
                return preset
        raise SequenceError("unknown bank preset")


def parse_preset_bank(data: bytes) -> PresetBank:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_BANK_BYTES:
        raise SequenceError("invalid preset bank size")
    obj = _object(_decode(data), {"format", "presets"}, set(), "preset bank")
    if obj["format"] != BANK_FORMAT:
        raise SequenceError("unsupported preset bank format")
    presets = []
    for raw in _array(obj["presets"], MAX_PRESETS, "preset records"):
        record = _object(raw, {"preset", "sha256"}, set(), "preset record")
        item = parse_preset(_json(record["preset"]))
        _sha(record["sha256"])
        if item.sha256 != record["sha256"]:
            raise AudioIntegrityError("preset bank record digest mismatch")
        presets.append(item)
    return PresetBank(tuple(presets))


@dataclass(frozen=True, slots=True)
class PresetPlacement:
    node: str
    preset: str
    mode: str = "append"
    apply_fader: bool = False
    clear_fader_curve: bool = False

    def __post_init__(self) -> None:
        _label(self.node, "preset destination node")
        _label(self.preset, "preset name")
        if self.mode not in ("append", "prepend", "replace"):
            raise SequenceError("unsupported preset insertion mode")
        if type(self.apply_fader) is not bool or type(self.clear_fader_curve) is not bool:
            raise SequenceError("preset fader options must be boolean")
        if self.clear_fader_curve and not self.apply_fader:
            raise SequenceError("curve clearing requires explicit fader application")


@dataclass(frozen=True, slots=True)
class PresetApplication:
    expected_recipe_sha256: str
    expected_bank_sha256: str
    placements: tuple[PresetPlacement, ...]

    def __post_init__(self) -> None:
        _sha(self.expected_recipe_sha256)
        _sha(self.expected_bank_sha256)
        if (type(self.placements) is not tuple or not 1 <= len(self.placements) <= MAX_NODES
                or any(type(item) is not PresetPlacement for item in self.placements)):
            raise SequenceError("invalid preset application table")
        if len({item.node for item in self.placements}) != len(self.placements):
            raise SequenceError("one preset application per node is required")

    def encode(self) -> bytes:
        return _json({"format": APPLICATION_FORMAT, **asdict(self)})


def parse_preset_application(data: bytes) -> PresetApplication:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_PRESET_BYTES:
        raise SequenceError("invalid preset application size")
    obj = _object(_decode(data), {"format", "expected_recipe_sha256", "expected_bank_sha256", "placements"},
                  set(), "preset application")
    if obj["format"] != APPLICATION_FORMAT:
        raise SequenceError("unsupported preset application format")
    placements = tuple(PresetPlacement(**_object(raw, {"node", "preset"},
                                                  {"mode", "apply_fader", "clear_fader_curve"}, "preset placement"))
                       for raw in _array(obj["placements"], MAX_NODES, "preset placements"))
    return PresetApplication(obj["expected_recipe_sha256"], obj["expected_bank_sha256"], placements)


def _apply_node(node: MixNode, preset: MixPreset, placement: PresetPlacement) -> MixNode:
    chain = {"append": node.inserts + preset.inserts, "prepend": preset.inserts + node.inserts,
             "replace": preset.inserts}[placement.mode]
    if placement.mode == "replace" and any(type(insert) in KEYED_TYPES or getattr(insert, "curve", None) is not None
                                            for insert in node.inserts):
        raise SequenceError("remove project-bound inserts explicitly before replacing with preset")
    gain, curve = node.gain, node.curve
    if placement.apply_fader:
        if preset.fader_gain is None:
            raise SequenceError("preset has no static fader gain")
        if curve is not None and not placement.clear_fader_curve:
            raise SequenceError("automated fader requires explicit curve clearing")
        gain, curve = preset.fader_gain, None
    return replace(node, inserts=chain, gain=gain, curve=curve)


def apply_presets(bundle: VerifiedSampleBundle, recipe: MixRecipe, bank: PresetBank,
                  application: PresetApplication) -> MixRecipe:
    if type(bundle) is not VerifiedSampleBundle or type(recipe) is not MixRecipe or type(bank) is not PresetBank or type(application) is not PresetApplication:
        raise SequenceError("expected bundle, recipe, bank and preset application")
    if (recipe.bundle_sha256 != bundle.archive_sha256 or recipe.sha256 != application.expected_recipe_sha256
            or bank.sha256 != application.expected_bank_sha256):
        raise AudioIntegrityError("preset application digest guard mismatch")
    nodes = {node.name: node for node in recipe.graph.nodes}
    for placement in application.placements:
        if placement.node not in nodes:
            raise SequenceError("unknown preset destination node")
        preset = bank.find(placement.preset)
        if (preset.sample_rate, preset.channels) != (bundle.project.sample_rate, bundle.project.channels):
            raise SequenceError("preset clock or channel geometry differs from project")
        nodes[placement.node] = _apply_node(nodes[placement.node], preset, placement)
    graph = MixGraph(tuple(nodes.values()), recipe.graph.edges, recipe.graph.master)
    result = replace(recipe, graph=graph)
    inspect_mix(bundle.project, graph, recipe.options)
    result.encode()
    return result
