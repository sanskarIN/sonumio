"""Atomic, replay-verifiable WAV preview/stem archives for local projects.

The ZIP holds an ordinary PCM WAV master, optional isolated pre-master track
WAVs, and a canonical render manifest. It contains no source asset paths and
never extracts files. The verifier can check geometry and checksums without
sources, or rerender against the exact original project archive. Neither
check establishes recording rights or perceptual quality.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import zipfile

from .contracts import check_rate
from .dither import QuantizationSettings
from .errors import AudioContractError, AudioFormatError, AudioIntegrityError, AudioLimitError
from .sample_sequence import SequenceError, _integer, _label
from .sample_sequence_bundle import (
    VerifiedSampleBundle, _atomic_publish, _member, _read_local_bytes,
    _read_member, _validate_container, _checked_zip_members,
)
from .sample_sequence_io import _array, _object
from .sample_sequence_project import _decode, _json, _sha, encode_project
from .sample_sequence_preview import MAX_TRACKS, PreviewOptions, preview_project, signal_stats
from .sample_preview_io import parse_preview_object, preview_options_object
from .waveio import encode_wav_bytes, inspect_wav_bytes

FORMAT = "sonumio-preview-wav-archive-v1"
MANIFEST = "render.json"
MAX_EXPORT_BYTES = 48 * 1024 * 1024
MAX_MANIFEST_BYTES = 2 * 1024 * 1024
MAX_EXPORT_MEMBERS = MAX_TRACKS + 2


@dataclass(frozen=True, slots=True)
class ExportSettings:
    bits: int = 24
    headroom_db: float = 0.
    allow_clipping: bool = False
    dither_seed: int | None = None

    def __post_init__(self) -> None:
        if type(self.allow_clipping) is not bool:
            raise SequenceError("allow_clipping must be boolean")
        QuantizationSettings(bits=self.bits, headroom_db=self.headroom_db,
                             dither=self.dither_seed is not None, seed=self.dither_seed)

    def quantization(self, index: int) -> QuantizationSettings:
        # Independent deterministic dither streams for master and each stem.
        _integer(index, "export stream index", 0, MAX_TRACKS)
        seed = None
        if self.dither_seed is not None:
            material = f"sonumio-preview-dither-v1:{self.dither_seed}:{index}".encode("ascii")
            seed = int.from_bytes(sha256(material).digest()[:4], "big")
        return QuantizationSettings(bits=self.bits, headroom_db=self.headroom_db,
                                    dither=seed is not None, seed=seed)


@dataclass(frozen=True, slots=True)
class WavRecord:
    path: str
    track: str | None
    bytes_written: int
    sha256: str
    peak: float
    overrange_samples: int

    def __post_init__(self) -> None:
        if type(self.path) is not str:
            raise SequenceError("expected member path")
        if self.track is not None:
            _label(self.track, "stem track")
        _integer(self.bytes_written, "WAV member bytes", 44, MAX_EXPORT_BYTES)
        _sha(self.sha256)
        if type(self.peak) not in (int, float) or not 0 <= self.peak <= 3.4028234663852886e38:
            raise SequenceError("invalid preview member peak")
        _integer(self.overrange_samples, "overrange sample count", 0, MAX_EXPORT_BYTES)


def _name(index: int) -> str:
    return "master.wav" if index == 0 else f"stems/{index:03d}.wav"


@dataclass(frozen=True, slots=True)
class ExportManifest:
    bundle_sha256: str
    project_sha256: str
    sample_rate: int
    channels: int
    options: PreviewOptions
    settings: ExportSettings
    records: tuple[WavRecord, ...]

    def __post_init__(self) -> None:
        _sha(self.bundle_sha256)
        _sha(self.project_sha256)
        check_rate(self.sample_rate)
        _integer(self.channels, "export channels", 1, 2)
        if type(self.options) is not PreviewOptions or type(self.settings) is not ExportSettings:
            raise SequenceError("invalid preview export options")
        if (type(self.records) is not tuple or not 1 <= len(self.records) <= MAX_TRACKS + 1
                or any(type(r) is not WavRecord for r in self.records)):
            raise SequenceError("invalid WAV export records")
        if self.records[0].track is not None or any(r.track is None for r in self.records[1:]):
            raise SequenceError("master must precede all track stems")
        names = [r.track for r in self.records[1:]]
        if names != sorted(set(names)):
            raise SequenceError("stem names must be unique and sorted")
        if bool(names) != self.options.retain_stems:
            raise SequenceError("stem records disagree with preview options")
        frames = self.options.region.frames
        pcm_size = frames * self.channels * (self.settings.bits // 8)
        wav_size = 44 + pcm_size + (pcm_size & 1)
        if wav_size * len(self.records) > MAX_EXPORT_BYTES:
            raise AudioLimitError("WAV records exceed export byte budget")
        for index, record in enumerate(self.records):
            if record.path != _name(index) or record.bytes_written != wav_size:
                raise SequenceError("WAV record name or size disagrees with geometry")
            if record.overrange_samples > frames * self.channels:
                raise SequenceError("overrange count exceeds sample count")
            if record.peak * 10 ** (self.settings.headroom_db / 20) > 1. and not self.settings.allow_clipping:
                raise SequenceError("WAV record exceeds allowed peak")

    def as_dict(self) -> dict:
        return {"format": FORMAT, "bundle_sha256": self.bundle_sha256,
                "project_sha256": self.project_sha256, "sample_rate": self.sample_rate,
                "channels": self.channels, "options": preview_options_object(self.options),
                "settings": asdict(self.settings), "records": [asdict(r) for r in self.records]}


def parse_manifest(data: bytes) -> ExportManifest:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_MANIFEST_BYTES:
        raise AudioLimitError("render manifest exceeds byte budget or is empty")
    obj = _object(_decode(data), {"format", "bundle_sha256", "project_sha256", "sample_rate",
                                  "channels", "options", "settings", "records"}, set(), "render manifest")
    if obj["format"] != FORMAT:
        raise SequenceError("unsupported render manifest format")
    settings = ExportSettings(**_object(obj["settings"], {"bits", "headroom_db", "allow_clipping", "dither_seed"}, set(), "export settings"))
    records = tuple(WavRecord(**_object(item, {"path", "track", "bytes_written", "sha256", "peak", "overrange_samples"}, set(), "WAV record"))
                    for item in _array(obj["records"], MAX_TRACKS + 1, "WAV records"))
    return ExportManifest(obj["bundle_sha256"], obj["project_sha256"], obj["sample_rate"],
                          obj["channels"], parse_preview_object(obj["options"]), settings, records)


def _preflight_export(bundle: VerifiedSampleBundle, options: PreviewOptions, settings: ExportSettings) -> None:
    if type(bundle) is not VerifiedSampleBundle or type(options) is not PreviewOptions or type(settings) is not ExportSettings:
        raise SequenceError("expected verified bundle, preview options and export settings")
    project = bundle.project
    count = 1 + (len(project.tracks) if options.retain_stems else 0)
    size = options.region.frames * project.channels * (settings.bits // 8)
    if (44 + size + (size & 1)) * count + MAX_MANIFEST_BYTES + 16384 > MAX_EXPORT_BYTES:
        raise AudioLimitError("preview WAV archive exceeds preflight byte budget")
    # Quantizer uses float64/int64 temporaries; cap its single-stream work.
    if options.region.frames * project.channels > 2_000_000:
        raise AudioLimitError("preview WAV encoding exceeds sample work budget")


def create_preview_archive(bundle: VerifiedSampleBundle, options: PreviewOptions,
                           settings: ExportSettings = ExportSettings()) -> bytes:
    _preflight_export(bundle, options, settings)
    rendered = preview_project(bundle.project, bundle.sources, options)
    buffers = [(None, rendered.audio), *((stem.name, stem.audio) for stem in rendered.stems)]
    records = []
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w", allowZip64=False) as archive:
        for index, (track, audio) in enumerate(buffers):
            stats = signal_stats(audio)
            if stats.peak * 10 ** (settings.headroom_db / 20) > 1. and not settings.allow_clipping:
                raise AudioContractError("preview member exceeds normalized PCM; reduce gain or explicitly allow clipping")
            data = encode_wav_bytes(audio, settings=settings.quantization(index))
            path = _name(index)
            records.append(WavRecord(path, track, len(data), sha256(data).hexdigest(), stats.peak, stats.overrange_samples))
            archive.writestr(_member(path), data)
            del data
        manifest = ExportManifest(bundle.archive_sha256, sha256(encode_project(bundle.project)).hexdigest(),
                                  rendered.audio.sample_rate, rendered.audio.channels, options, settings, tuple(records))
        encoded = _json(manifest.as_dict())
        if len(encoded) > MAX_MANIFEST_BYTES:
            raise AudioLimitError("preview render manifest exceeds byte budget")
        archive.writestr(_member(MANIFEST), encoded)
    if buffer.tell() > MAX_EXPORT_BYTES:
        raise AudioLimitError("preview archive exceeds byte budget")
    return buffer.getvalue()


@dataclass(frozen=True, slots=True)
class VerifiedPreviewArchive:
    manifest: ExportManifest
    archive_sha256: str
    archive_bytes: int
    replay_verified: bool

    def summary(self) -> dict:
        return {"protocol": "sonumio-preview-archive-verification-v1", "archive_sha256": self.archive_sha256,
                "archive_bytes": self.archive_bytes, "manifest": self.manifest.as_dict(),
                "wav_checksums_verified": True, "wav_geometry_verified": True,
                "render_replay_verified": self.replay_verified, "rights_verified": False,
                "model_inference": False}


def _members(archive: zipfile.ZipFile) -> dict[str, zipfile.ZipInfo]:
    return _checked_zip_members(archive, kind="preview archive", index_name=MANIFEST,
                                min_members=2, max_members=MAX_EXPORT_MEMBERS, max_index_bytes=MAX_MANIFEST_BYTES,
                                max_payload_bytes=MAX_EXPORT_BYTES, max_member_bytes=MAX_EXPORT_BYTES)


def verify_preview_archive(data: bytes, *, expected_sha256: str | None = None,
                           replay_bundle: VerifiedSampleBundle | None = None) -> VerifiedPreviewArchive:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_EXPORT_BYTES:
        raise AudioLimitError("preview archive exceeds byte budget or is empty")
    digest = sha256(data).hexdigest()
    if expected_sha256 is not None:
        _sha(expected_sha256)
        if expected_sha256 != digest:
            raise AudioIntegrityError("preview archive digest mismatch")
    try:
        with zipfile.ZipFile(BytesIO(data), "r", allowZip64=False) as archive:
            entries = _members(archive)
            _validate_container(data, archive)
            encoded = _read_member(archive, entries[MANIFEST], entries[MANIFEST].file_size)
            manifest = parse_manifest(encoded)
            if encoded != _json(manifest.as_dict()):
                raise AudioFormatError("preview manifest is not canonical")
            if set(entries) != {MANIFEST, *(r.path for r in manifest.records)}:
                raise AudioFormatError("preview archive contains missing or unknown members")
            for record in manifest.records:
                content = _read_member(archive, entries[record.path], record.bytes_written)
                if sha256(content).hexdigest() != record.sha256:
                    raise AudioIntegrityError("preview WAV digest mismatch")
                info, _ = inspect_wav_bytes(content)
                if (info.sample_rate, info.channels, info.frames, info.bits_per_sample) != (
                    manifest.sample_rate, manifest.channels, manifest.options.region.frames, manifest.settings.bits
                ) or info.ignored_chunks:
                    raise AudioIntegrityError("preview WAV geometry mismatch")
                del content
    except (zipfile.BadZipFile, zipfile.LargeZipFile, NotImplementedError, EOFError, RuntimeError) as exc:
        raise AudioFormatError("invalid preview WAV archive") from exc
    if replay_bundle is not None:
        if type(replay_bundle) is not VerifiedSampleBundle:
            raise SequenceError("expected verified replay source bundle")
        if (replay_bundle.archive_sha256 != manifest.bundle_sha256
                or sha256(encode_project(replay_bundle.project)).hexdigest() != manifest.project_sha256):
            raise AudioIntegrityError("preview replay source project mismatch")
        replay = create_preview_archive(replay_bundle, manifest.options, manifest.settings)
        if replay != data:
            raise AudioIntegrityError("preview archive differs from exact render replay")
    return VerifiedPreviewArchive(manifest, digest, len(data), replay_bundle is not None)


def publish_preview_archive(path: str | Path, bundle: VerifiedSampleBundle, options: PreviewOptions,
                            settings: ExportSettings = ExportSettings(), *, expected_sha256: str | None = None,
                            overwrite: bool = False) -> VerifiedPreviewArchive:
    data = create_preview_archive(bundle, options, settings)
    checked = verify_preview_archive(data, expected_sha256=expected_sha256)
    _atomic_publish(Path(path), data, suffix=".zip", overwrite=overwrite)
    return checked


def read_preview_archive(path: str | Path, *, expected_sha256: str | None = None,
                         replay_bundle: VerifiedSampleBundle | None = None) -> VerifiedPreviewArchive:
    return verify_preview_archive(_read_local_bytes(path, MAX_EXPORT_BYTES), expected_sha256=expected_sha256,
                                  replay_bundle=replay_bundle)
