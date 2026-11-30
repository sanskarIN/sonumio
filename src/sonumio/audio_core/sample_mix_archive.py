"""Atomic, replay-verified mixer exports bound to an exact source bundle.

Archive members contain canonical integer WAV, not effect state or arbitrary
paths. Verification without the original bundle checks bytes and geometry;
only explicit replay also verifies the numerical mix and pre-encoding metrics.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import zipfile

from .contracts import check_rate
from .errors import AudioContractError, AudioFormatError, AudioIntegrityError, AudioLimitError
from .sample_mix_io import MixRecipe, parse_recipe
from .sample_mix_render import inspect_mix, render_mix
from .sample_preview_export import ExportSettings, WavRecord, MAX_EXPORT_BYTES, MAX_MANIFEST_BYTES
from .sample_sequence import SequenceError, _integer
from .sample_sequence_bundle import (
    VerifiedSampleBundle, _atomic_publish, _checked_zip_members, _member, _read_local_bytes,
    _read_member, _validate_container,
)
from .sample_sequence_io import _array, _object
from .sample_sequence_preview import signal_stats
from .sample_sequence_project import _decode, _json, _sha, encode_project
from .waveio import encode_wav_bytes, inspect_wav_bytes

FORMAT = "sonumio-mix-wav-archive-v1"
MANIFEST = "mix.json"
MAX_STREAMS = 17
MAX_ENCODING_SAMPLES = 2_000_000


def _path(index: int) -> str:
    return "master.wav" if index == 0 else f"nodes/{index:03d}.wav"


@dataclass(frozen=True, slots=True)
class MixArchiveManifest:
    project_sha256: str
    recipe: MixRecipe
    sample_rate: int
    channels: int
    settings: ExportSettings
    records: tuple[WavRecord, ...]

    def __post_init__(self) -> None:
        _sha(self.project_sha256)
        check_rate(self.sample_rate)
        _integer(self.channels, "mix output channels", 1, 2)
        if type(self.recipe) is not MixRecipe or type(self.settings) is not ExportSettings:
            raise SequenceError("invalid mix archive recipe or output settings")
        options = self.recipe.options
        if (type(self.records) is not tuple or not 1 <= len(self.records) <= MAX_STREAMS
                or any(type(record) is not WavRecord for record in self.records)):
            raise SequenceError("expected bounded WAV record table")
        if tuple(record.track for record in self.records) != (None, *options.retain_nodes):
            raise SequenceError("mix archive node records disagree with recipe")
        if set(options.retain_nodes) - {node.name for node in self.recipe.graph.nodes} or self.recipe.graph.master in options.retain_nodes:
            raise SequenceError("unknown or master retained node")
        frames = options.region.frames
        if options.region.stop > self.sample_rate * 120:
            raise AudioLimitError("mix archive exceeds sample clock")
        if frames * self.channels > MAX_ENCODING_SAMPLES:
            raise AudioLimitError("mix encoding work exceeds sample budget")
        payload = frames * self.channels * (self.settings.bits // 8)
        size = 44 + payload + (payload & 1)
        if size * len(self.records) > MAX_EXPORT_BYTES:
            raise AudioLimitError("mix archive WAV members exceed byte budget")
        for index, record in enumerate(self.records):
            if record.path != _path(index) or record.bytes_written != size:
                raise SequenceError("mix WAV name or size differs from expected geometry")
            if record.overrange_samples > frames * self.channels:
                raise SequenceError("mix WAV overrange count exceeds samples")
            if record.peak * 10 ** (self.settings.headroom_db / 20) > 1 and not self.settings.allow_clipping:
                raise SequenceError("mix WAV declares unapproved clipping")

    def as_dict(self) -> dict:
        return {"format": FORMAT, "project_sha256": self.project_sha256,
                "recipe": self.recipe.as_object(), "recipe_sha256": self.recipe.sha256,
                "sample_rate": self.sample_rate, "channels": self.channels,
                "settings": asdict(self.settings), "records": [asdict(record) for record in self.records]}


def parse_mix_manifest(data: bytes) -> MixArchiveManifest:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_MANIFEST_BYTES:
        raise AudioLimitError("mix manifest exceeds byte budget")
    obj = _object(_decode(data), {"format", "project_sha256", "recipe", "recipe_sha256", "sample_rate",
                                  "channels", "settings", "records"}, set(), "mix manifest")
    if obj["format"] != FORMAT:
        raise SequenceError("unsupported mix archive format")
    recipe = parse_recipe(_json(obj["recipe"]))
    _sha(obj["recipe_sha256"])
    if recipe.sha256 != obj["recipe_sha256"]:
        raise AudioIntegrityError("mix recipe digest mismatch")
    settings = ExportSettings(**_object(obj["settings"], {"bits", "headroom_db", "allow_clipping", "dither_seed"}, set(), "mix settings"))
    records = tuple(WavRecord(**_object(record, {"path", "track", "bytes_written", "sha256", "peak", "overrange_samples"},
                                        set(), "mix WAV record"))
                    for record in _array(obj["records"], MAX_STREAMS, "mix WAV records"))
    return MixArchiveManifest(obj["project_sha256"], recipe, obj["sample_rate"], obj["channels"], settings, records)


def preflight_mix_archive(bundle: VerifiedSampleBundle, recipe: MixRecipe, settings: ExportSettings) -> dict:
    if type(bundle) is not VerifiedSampleBundle or type(recipe) is not MixRecipe or type(settings) is not ExportSettings:
        raise SequenceError("expected verified source bundle, recipe and export settings")
    if bundle.archive_sha256 != recipe.bundle_sha256:
        raise AudioIntegrityError("mix recipe source bundle digest mismatch")
    project = bundle.project
    report = inspect_mix(project, recipe.graph, recipe.options)
    samples = recipe.options.region.frames * project.channels
    if samples > MAX_ENCODING_SAMPLES:
        raise AudioLimitError("mix encoding exceeds sample budget")
    payload = samples * (settings.bits // 8)
    streams = 1 + len(recipe.options.retain_nodes)
    if (44 + payload + (payload & 1)) * streams + MAX_MANIFEST_BYTES + 16384 > MAX_EXPORT_BYTES:
        raise AudioLimitError("mix archive exceeds byte budget")
    recipe.encode()
    return {**report, "bundle_sha256": bundle.archive_sha256, "recipe_sha256": recipe.sha256,
            "stream_count": streams, "pcm_payload_bytes": payload * streams,
            "source_verified": True, "render_verified": False}


def create_mix_archive(bundle: VerifiedSampleBundle, recipe: MixRecipe,
                       settings: ExportSettings = ExportSettings()) -> bytes:
    preflight_mix_archive(bundle, recipe, settings)
    result = render_mix(bundle.project, bundle.sources, recipe.graph, recipe.options)
    streams = ((None, result.audio), *result.nodes)
    records = []
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w", allowZip64=False) as archive:
        for index, (name, audio) in enumerate(streams):
            stats = signal_stats(audio)
            if stats.peak * 10 ** (settings.headroom_db / 20) > 1 and not settings.allow_clipping:
                raise AudioContractError("mix WAV exceeds normalized PCM; reduce gain or explicitly allow clipping")
            encoded = encode_wav_bytes(audio, settings=settings.quantization(index))
            path = _path(index)
            records.append(WavRecord(path, name, len(encoded), sha256(encoded).hexdigest(), stats.peak, stats.overrange_samples))
            archive.writestr(_member(path), encoded)
            del encoded
        manifest = MixArchiveManifest(result.report.project_sha256, recipe, result.audio.sample_rate,
                                      result.audio.channels, settings, tuple(records))
        encoded = _json(manifest.as_dict())
        if len(encoded) > MAX_MANIFEST_BYTES:
            raise AudioLimitError("mix manifest exceeds byte budget")
        archive.writestr(_member(MANIFEST), encoded)
    if buffer.tell() > MAX_EXPORT_BYTES:
        raise AudioLimitError("mix archive exceeds byte budget")
    return buffer.getvalue()


@dataclass(frozen=True, slots=True)
class VerifiedMixArchive:
    manifest: MixArchiveManifest
    sha256: str
    bytes_written: int
    replay_verified: bool

    def summary(self) -> dict:
        return {"protocol": "sonumio-mix-archive-verification-v1", "sha256": self.sha256,
                "bytes_written": self.bytes_written, "manifest": self.manifest.as_dict(),
                "wav_checksums_verified": True, "wav_geometry_verified": True,
                "render_replay_verified": self.replay_verified,
                "pre_encoding_measurements_verified": self.replay_verified, "rights_verified": False}


def verify_mix_archive(data: bytes, *, expected_sha256: str | None = None,
                       replay_bundle: VerifiedSampleBundle | None = None) -> VerifiedMixArchive:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_EXPORT_BYTES:
        raise AudioLimitError("mix archive exceeds byte budget or is empty")
    digest = sha256(data).hexdigest()
    if expected_sha256 is not None:
        _sha(expected_sha256)
        if digest != expected_sha256:
            raise AudioIntegrityError("mix archive digest mismatch")
    try:
        with zipfile.ZipFile(BytesIO(data), "r", allowZip64=False) as archive:
            entries = _checked_zip_members(archive, kind="mix WAV archive", index_name=MANIFEST,
                                            min_members=2, max_members=MAX_STREAMS + 1,
                                            max_index_bytes=MAX_MANIFEST_BYTES, max_payload_bytes=MAX_EXPORT_BYTES)
            _validate_container(data, archive)
            encoded = _read_member(archive, entries[MANIFEST], entries[MANIFEST].file_size)
            manifest = parse_mix_manifest(encoded)
            if encoded != _json(manifest.as_dict()):
                raise AudioFormatError("mix manifest is not canonical")
            if set(entries) != {MANIFEST, *(record.path for record in manifest.records)}:
                raise AudioFormatError("mix archive members differ from manifest")
            for record in manifest.records:
                content = _read_member(archive, entries[record.path], record.bytes_written)
                if sha256(content).hexdigest() != record.sha256:
                    raise AudioIntegrityError("mix WAV checksum mismatch")
                info, _ = inspect_wav_bytes(content)
                if info.ignored_chunks or (info.sample_rate, info.channels, info.frames, info.bits_per_sample) != (
                        manifest.sample_rate, manifest.channels, manifest.recipe.options.region.frames, manifest.settings.bits):
                    raise AudioIntegrityError("mix WAV geometry mismatch")
                del content
    except (zipfile.BadZipFile, zipfile.LargeZipFile, NotImplementedError, EOFError, RuntimeError) as exc:
        raise AudioFormatError("invalid mix WAV archive") from exc
    if replay_bundle is not None:
        if type(replay_bundle) is not VerifiedSampleBundle:
            raise SequenceError("expected verified replay bundle")
        if (replay_bundle.archive_sha256 != manifest.recipe.bundle_sha256
                or sha256(encode_project(replay_bundle.project)).hexdigest() != manifest.project_sha256):
            raise AudioIntegrityError("mix replay source mismatch")
        if create_mix_archive(replay_bundle, manifest.recipe, manifest.settings) != data:
            raise AudioIntegrityError("mix archive differs from exact replay")
    return VerifiedMixArchive(manifest, digest, len(data), replay_bundle is not None)


def read_mix_archive(path: str | Path, *, expected_sha256: str | None = None,
                     replay_bundle: VerifiedSampleBundle | None = None) -> VerifiedMixArchive:
    return verify_mix_archive(_read_local_bytes(path, MAX_EXPORT_BYTES), expected_sha256=expected_sha256,
                              replay_bundle=replay_bundle)


def publish_mix_archive(path: str | Path, bundle: VerifiedSampleBundle, recipe: MixRecipe,
                        settings: ExportSettings = ExportSettings(), *, expected_sha256: str | None = None,
                        overwrite: bool = False) -> VerifiedMixArchive:
    data = create_mix_archive(bundle, recipe, settings)
    checked = verify_mix_archive(data, expected_sha256=expected_sha256)
    _atomic_publish(Path(path), data, suffix=".zip", overwrite=overwrite)
    return checked


def select_mix_wav(data: bytes, *, node: str | None = None, expected_sha256: str | None = None) -> tuple[WavRecord, bytes]:
    checked = verify_mix_archive(data, expected_sha256=expected_sha256)
    record = next((record for record in checked.manifest.records if record.track == node), None)
    if record is None:
        raise SequenceError("requested node is not in the verified archive")
    with zipfile.ZipFile(BytesIO(data), "r", allowZip64=False) as archive:
        content = _read_member(archive, archive.getinfo(record.path), record.bytes_written)
    if sha256(content).hexdigest() != record.sha256:
        raise AudioIntegrityError("selected mix WAV checksum mismatch")
    return record, content
