"""Lossless offline mix freezing and reusable canonical sample assets.

The archive contains selected post-fader streams with exact float32 sample
identities. Unlike integer WAV exports, overrange samples are not clipped
or normalized. A freeze is an immutable snapshot of one recipe and source
bundle, not an editable effect-state checkpoint or proof of asset rights.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
import zipfile

from .contracts import AudioBuffer
from .errors import AudioFormatError, AudioIntegrityError, AudioLimitError
from .sample_mix_io import MixRecipe, parse_recipe
from .sample_mix_render import MAX_MIX_OUTPUT_BYTES, PreparedMix, inspect_mix
from .sample_sequence import SequenceError, _label
from .sample_sequence_bundle import (VerifiedSampleBundle, _atomic_publish, _checked_zip_members,
    _member, _read_local_bytes, _read_member, _validate_container)
from .sample_sequence_io import _array, _object
from .sample_sequence_project import SourceIdentity, _decode, _json, _sha, encode_project, pcm_bytes

FORMAT = "sonumio-mix-freeze-v1"
MANIFEST = "freeze.json"
MAX_STREAMS = 17
MAX_MANIFEST_BYTES = 2 * 1024 * 1024
MAX_FREEZE_BYTES = MAX_MIX_OUTPUT_BYTES + MAX_MANIFEST_BYTES + 65536


def _path(index: int) -> str:
    return f"pcm/{index:03d}.f32le"


@dataclass(frozen=True, slots=True)
class FreezeSelection:
    name: str
    node: str | None = None

    def __post_init__(self) -> None:
        _label(self.name, "frozen source name")
        if self.node is not None:
            _label(self.node, "frozen mix node")


@dataclass(frozen=True, slots=True)
class FrozenStream:
    selection: FreezeSelection
    identity: SourceIdentity

    def __post_init__(self) -> None:
        if type(self.selection) is not FreezeSelection or type(self.identity) is not SourceIdentity:
            raise SequenceError("invalid frozen stream record")
        if self.selection.name != self.identity.name:
            raise SequenceError("frozen stream name differs from PCM identity")


@dataclass(frozen=True, slots=True)
class FreezeManifest:
    project_sha256: str
    recipe: MixRecipe
    streams: tuple[FrozenStream, ...]

    def __post_init__(self) -> None:
        _sha(self.project_sha256)
        if type(self.recipe) is not MixRecipe:
            raise SequenceError("expected frozen mix recipe")
        if (type(self.streams) is not tuple or not 1 <= len(self.streams) <= MAX_STREAMS
                or any(type(stream) is not FrozenStream for stream in self.streams)):
            raise SequenceError("expected bounded frozen stream table")
        selections = tuple(stream.selection for stream in self.streams)
        _validate_selections(self.recipe, selections)
        identities = tuple(stream.identity for stream in self.streams)
        if any(identity.frames != self.recipe.options.region.frames for identity in identities):
            raise SequenceError("frozen stream frame count differs from recipe")
        if len({(identity.sample_rate, identity.channels) for identity in identities}) != 1:
            raise SequenceError("frozen PCM clocks differ")
        if self.recipe.options.region.stop > identities[0].sample_rate * 120:
            raise AudioLimitError("frozen recipe region exceeds source clock")
        if sum(identity.spec.byte_count for identity in identities) > MAX_MIX_OUTPUT_BYTES:
            raise AudioLimitError("frozen PCM exceeds aggregate memory budget")

    def as_dict(self) -> dict:
        return {"format": FORMAT, "project_sha256": self.project_sha256,
                "recipe": self.recipe.as_object(), "recipe_sha256": self.recipe.sha256,
                "streams": [asdict(stream) for stream in self.streams]}

    def encode(self) -> bytes:
        data = _json(self.as_dict())
        if len(data) > MAX_MANIFEST_BYTES:
            raise AudioLimitError("freeze manifest exceeds byte budget")
        return data


def _validate_selections(recipe: MixRecipe, selections: tuple[FreezeSelection, ...]) -> None:
    if (type(selections) is not tuple or not 1 <= len(selections) <= MAX_STREAMS
            or any(type(item) is not FreezeSelection for item in selections)):
        raise SequenceError("expected bounded freeze selections")
    if len({item.name for item in selections}) != len(selections) or len({item.node for item in selections}) != len(selections):
        raise SequenceError("duplicate frozen source name or selected node")
    if any(item.node is not None and item.node not in recipe.options.retain_nodes for item in selections):
        raise SequenceError("frozen node must already be retained in recipe")


def parse_freeze_manifest(data: bytes) -> FreezeManifest:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_MANIFEST_BYTES:
        raise SequenceError("invalid freeze manifest size")
    obj = _object(_decode(data), {"format", "project_sha256", "recipe", "recipe_sha256", "streams"},
                  set(), "freeze manifest")
    if obj["format"] != FORMAT:
        raise SequenceError("unsupported frozen mix format")
    recipe = parse_recipe(_json(obj["recipe"]))
    _sha(obj["recipe_sha256"])
    if recipe.sha256 != obj["recipe_sha256"]:
        raise AudioIntegrityError("frozen mix recipe digest mismatch")
    streams = []
    for raw in _array(obj["streams"], MAX_STREAMS, "frozen streams"):
        item = _object(raw, {"selection", "identity"}, set(), "frozen stream")
        selection = FreezeSelection(**_object(item["selection"], {"name", "node"}, set(), "freeze selection"))
        identity = SourceIdentity(**_object(item["identity"], {"name", "sample_rate", "frames", "channels", "sha256"},
                                            set(), "frozen PCM identity"))
        streams.append(FrozenStream(selection, identity))
    return FreezeManifest(obj["project_sha256"], recipe, tuple(streams))


def preflight_freeze(bundle: VerifiedSampleBundle, recipe: MixRecipe,
                     selections: tuple[FreezeSelection, ...]) -> dict:
    if type(bundle) is not VerifiedSampleBundle or type(recipe) is not MixRecipe:
        raise SequenceError("expected verified bundle and mix recipe")
    if bundle.archive_sha256 != recipe.bundle_sha256:
        raise AudioIntegrityError("freeze source bundle mismatch")
    _validate_selections(recipe, selections)
    report = inspect_mix(bundle.project, recipe.graph, recipe.options)
    # PreparedMix always materializes its master in addition to selected nodes.
    nodes = sum(item.node is not None for item in selections)
    size = (nodes + 1) * recipe.options.region.frames * bundle.project.channels * 4
    if size > MAX_MIX_OUTPUT_BYTES:
        raise AudioLimitError("freeze render exceeds output PCM budget")
    return {**report, "selected_streams": len(selections), "render_pcm_bytes": size,
            "source_verified": True, "render_verified": False}


def create_freeze(bundle: VerifiedSampleBundle, recipe: MixRecipe,
                  selections: tuple[FreezeSelection, ...]) -> bytes:
    preflight_freeze(bundle, recipe, selections)
    retained = tuple(item.node for item in selections if item.node is not None)
    options = replace(recipe.options, retain_nodes=retained)
    rendered = PreparedMix(bundle.project, bundle.sources, recipe.graph, options).render()
    outputs = {None: rendered.audio, **dict(rendered.nodes)}
    records = tuple(FrozenStream(item, SourceIdentity.from_audio(item.name, outputs[item.node])) for item in selections)
    manifest = FreezeManifest(rendered.report.project_sha256, recipe, records)
    index = manifest.encode()
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w", allowZip64=False) as archive:
        archive.writestr(_member(MANIFEST), index)
        for i, stream in enumerate(records):
            archive.writestr(_member(_path(i)), pcm_bytes(outputs[stream.selection.node]))
    if buffer.tell() > MAX_FREEZE_BYTES:
        raise AudioLimitError("frozen mix exceeds archive byte budget")
    return buffer.getvalue()


@dataclass(frozen=True, slots=True)
class VerifiedFreeze:
    manifest: FreezeManifest
    sources: Mapping[str, AudioBuffer]
    archive_sha256: str
    archive_bytes: int
    replay_verified: bool

    def summary(self) -> dict:
        return {"protocol": "sonumio-mix-freeze-verification-v1", "archive_sha256": self.archive_sha256,
                "archive_bytes": self.archive_bytes, "manifest": self.manifest.as_dict(),
                "pcm_identity_verified": True, "render_replay_verified": self.replay_verified,
                "normalization_applied": False, "quantization_applied": False, "rights_verified": False}

    def source(self, name: str) -> tuple[SourceIdentity, AudioBuffer]:
        _label(name, "frozen asset selection")
        for stream in self.manifest.streams:
            if stream.identity.name == name:
                audio = self.sources[name]
                stream.identity.verify(audio)
                return stream.identity, audio
        raise SequenceError("unknown frozen source")


def verify_freeze(data: bytes, *, expected_sha256: str | None = None,
                  replay_bundle: VerifiedSampleBundle | None = None) -> VerifiedFreeze:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_FREEZE_BYTES:
        raise AudioLimitError("invalid frozen archive size")
    digest = sha256(data).hexdigest()
    if expected_sha256 is not None:
        _sha(expected_sha256)
        if digest != expected_sha256:
            raise AudioIntegrityError("frozen archive digest mismatch")
    try:
        with zipfile.ZipFile(BytesIO(data), "r", allowZip64=False) as archive:
            entries = _checked_zip_members(archive, kind="frozen mix", index_name=MANIFEST,
                                            min_members=2, max_members=MAX_STREAMS + 1,
                                            max_index_bytes=MAX_MANIFEST_BYTES, max_payload_bytes=MAX_FREEZE_BYTES)
            _validate_container(data, archive)
            encoded = _read_member(archive, entries[MANIFEST], entries[MANIFEST].file_size)
            manifest = parse_freeze_manifest(encoded)
            if manifest.encode() != encoded:
                raise AudioFormatError("freeze manifest is not canonical")
            if set(entries) != {MANIFEST, *(_path(i) for i in range(len(manifest.streams)))}:
                raise AudioFormatError("frozen archive members differ from manifest")
            for i, stream in enumerate(manifest.streams):
                if entries[_path(i)].file_size != stream.identity.spec.byte_count:
                    raise AudioIntegrityError("frozen asset geometry mismatch")
            sources = {}
            for i, stream in enumerate(manifest.streams):
                identity = stream.identity
                sources[identity.name] = identity.decode(_read_member(archive, entries[_path(i)], identity.spec.byte_count))
    except (zipfile.BadZipFile, zipfile.LargeZipFile, NotImplementedError, EOFError, RuntimeError) as exc:
        raise AudioFormatError("invalid frozen mix archive") from exc
    if replay_bundle is not None:
        if type(replay_bundle) is not VerifiedSampleBundle:
            raise SequenceError("expected verified freeze replay bundle")
        if (manifest.recipe.bundle_sha256 != replay_bundle.archive_sha256
                or manifest.project_sha256 != sha256(encode_project(replay_bundle.project)).hexdigest()):
            raise AudioIntegrityError("freeze replay source mismatch")
        if create_freeze(replay_bundle, manifest.recipe, tuple(s.selection for s in manifest.streams)) != data:
            raise AudioIntegrityError("frozen mix differs from exact replay")
    return VerifiedFreeze(manifest, MappingProxyType(sources), digest, len(data), replay_bundle is not None)


def read_freeze(path: str | Path, *, expected_sha256: str | None = None,
                replay_bundle: VerifiedSampleBundle | None = None) -> VerifiedFreeze:
    return verify_freeze(_read_local_bytes(path, MAX_FREEZE_BYTES), expected_sha256=expected_sha256,
                         replay_bundle=replay_bundle)


def publish_freeze(path: str | Path, bundle: VerifiedSampleBundle, recipe: MixRecipe,
                   selections: tuple[FreezeSelection, ...], *, expected_sha256: str | None = None,
                   overwrite: bool = False) -> VerifiedFreeze:
    data = create_freeze(bundle, recipe, selections)
    verified = verify_freeze(data, expected_sha256=expected_sha256)
    _atomic_publish(Path(path), data, suffix=".zip", overwrite=overwrite)
    return verified
