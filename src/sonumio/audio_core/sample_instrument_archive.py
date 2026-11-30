"""Atomic instrument render archives with source-bound PCM/WAV replay.

The archive retains master and explicitly named pre-master stems in either
lossless canonical float32 or ordinary integer WAV. Its digest identifies
exact bytes, not source rights or authorship. No extraction is performed.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import zipfile

import numpy as np

from .contracts import check_rate
from .errors import AudioContractError, AudioFormatError, AudioIntegrityError, AudioLimitError
from .sample_instrument_bundle import VerifiedInstrumentBundle
from .sample_instrument_model import MAX_INSTRUMENTS
from .sample_instrument_render import MAX_INSTRUMENT_BLOCK
from .sample_preview_export import ExportSettings
from .sample_sequence import MAX_FRAMES, SequenceError, _integer, _label, _number
from .sample_sequence_bundle import _atomic_publish, _checked_zip_members, _member, _read_local_bytes, _read_member, _validate_container
from .sample_sequence_io import _array, _object
from .sample_sequence_preview import FrameRegion
from .sample_sequence_project import _decode, _json, _sha, pcm_bytes
from .waveio import encode_wav_bytes, inspect_wav_bytes

FORMAT = "sonumio-instrument-render-archive-v1"
MANIFEST = "render.json"
MAX_ARCHIVE_BYTES = 48 * 1024 * 1024
MAX_INDEX_BYTES = 256 * 1024


@dataclass(frozen=True, slots=True)
class InstrumentArchiveOptions:
    region: FrameRegion
    parts: tuple[str, ...] = ()
    encoding: str = "wav"
    settings: ExportSettings = ExportSettings()

    def __post_init__(self) -> None:
        if type(self.region) is not FrameRegion:
            raise SequenceError("expected instrument archive region")
        if type(self.parts) is not tuple or len(self.parts) > MAX_INSTRUMENTS:
            raise SequenceError("invalid instrument stem tuple")
        for name in self.parts:
            _label(name, "archive part")
        if self.parts != tuple(sorted(set(self.parts))):
            raise SequenceError("instrument stem names must be unique and sorted")
        if self.encoding not in ("wav", "float32") or type(self.settings) is not ExportSettings:
            raise SequenceError("invalid instrument archive encoding")
        if self.encoding == "float32" and self.settings != ExportSettings():
            raise SequenceError("integer PCM settings do not apply to lossless float32 archives")

    def payload_bytes(self, channels: int) -> int:
        _integer(channels, "archive channel count", 1, 2)
        if self.encoding == "float32":
            return self.region.frames * channels * 4
        size = self.region.frames * channels * (self.settings.bits // 8)
        return 44 + size + (size & 1)


@dataclass(frozen=True, slots=True)
class InstrumentArchiveRecord:
    member: str
    part: str | None
    bytes_written: int
    sha256: str
    effective_peak: float
    overrange_samples: int

    def __post_init__(self) -> None:
        if type(self.member) is not str:
            raise SequenceError("expected instrument archive member path")
        if self.part is not None:
            _label(self.part, "archive part")
        _integer(self.bytes_written, "archive member bytes", 1, MAX_ARCHIVE_BYTES)
        _sha(self.sha256)
        _number(self.effective_peak, "archive member peak", 0, float(np.finfo(np.float32).max))
        _integer(self.overrange_samples, "overrange sample count", 0, MAX_FRAMES * 2)


def _path(index: int, encoding: str) -> str:
    suffix = "wav" if encoding == "wav" else "f32le"
    return f"master.{suffix}" if index == 0 else f"parts/{index:03d}.{suffix}"


@dataclass(frozen=True, slots=True)
class InstrumentArchiveManifest:
    source_sha256: str
    project_sha256: str
    sample_rate: int
    channels: int
    options: InstrumentArchiveOptions
    records: tuple[InstrumentArchiveRecord, ...]

    def __post_init__(self) -> None:
        _sha(self.source_sha256)
        _sha(self.project_sha256)
        check_rate(self.sample_rate)
        _integer(self.channels, "archive channels", 1, 2)
        if type(self.options) is not InstrumentArchiveOptions:
            raise SequenceError("expected instrument archive options")
        if (type(self.records) is not tuple or len(self.records) != len(self.options.parts) + 1
                or any(type(row) is not InstrumentArchiveRecord for row in self.records)):
            raise SequenceError("archive record count does not match retained stems")
        sample_count = self.options.region.frames * self.channels
        size = self.options.payload_bytes(self.channels)
        for index, (record, part) in enumerate(zip(self.records, (None, *self.options.parts))):
            if record.part != part or record.member != _path(index, self.options.encoding) or record.bytes_written != size:
                raise SequenceError("archive record geometry or part identity mismatch")
            if record.overrange_samples > sample_count:
                raise SequenceError("invalid overrange sample count")
            if (record.overrange_samples > 0) != (record.effective_peak > 1):
                raise SequenceError("archive peak and overrange metadata disagree")
            if self.options.encoding == "wav" and not self.options.settings.allow_clipping and record.overrange_samples:
                raise SequenceError("archive clipping policy conflicts with recorded peak")
        if size * len(self.records) + MAX_INDEX_BYTES > MAX_ARCHIVE_BYTES:
            raise AudioLimitError("instrument render archive exceeds aggregate byte budget")

    def as_dict(self) -> dict:
        return {"format": FORMAT, **asdict(self)}

    def encode(self) -> bytes:
        data = _json(self.as_dict())
        if len(data) > MAX_INDEX_BYTES:
            raise AudioLimitError("instrument render archive index exceeds budget")
        return data


def parse_archive_options(raw: object) -> InstrumentArchiveOptions:
    row = _object(raw, {"region"}, {"parts", "encoding", "settings"}, "instrument archive options")
    region = FrameRegion(**_object(row["region"], {"start", "stop"}, set(), "instrument archive region"))
    settings = ExportSettings(**_object(row.get("settings", {}), set(),
        {"bits", "headroom_db", "allow_clipping", "dither_seed"}, "instrument archive settings"))
    return InstrumentArchiveOptions(region, tuple(_array(row.get("parts", []), MAX_INSTRUMENTS, "retained parts")),
                                    row.get("encoding", "wav"), settings)


def parse_archive_manifest(data: bytes) -> InstrumentArchiveManifest:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_INDEX_BYTES:
        raise AudioLimitError("invalid instrument archive index size")
    row = _object(_decode(data), {"format", "source_sha256", "project_sha256", "sample_rate", "channels", "options", "records"},
                  set(), "instrument render archive index")
    if row["format"] != FORMAT:
        raise SequenceError("unsupported instrument render archive format")
    records = tuple(InstrumentArchiveRecord(**_object(item, {"member", "part", "bytes_written", "sha256",
        "effective_peak", "overrange_samples"}, set(), "instrument archive record"))
        for item in _array(row["records"], MAX_INSTRUMENTS + 1, "archive records"))
    return InstrumentArchiveManifest(row["source_sha256"], row["project_sha256"], row["sample_rate"], row["channels"],
                                     parse_archive_options(row["options"]), records)


def _measure(samples: np.ndarray, headroom_db: float) -> tuple[float, int]:
    magnitude = np.abs(samples.astype(np.float64)) * 10. ** (headroom_db / 20.)
    return float(np.max(magnitude)), int(np.count_nonzero(magnitude > 1.))


def create_instrument_render_archive(bundle: VerifiedInstrumentBundle, options: InstrumentArchiveOptions, *,
                                     block_frames: int = 4096) -> bytes:
    if type(bundle) is not VerifiedInstrumentBundle or type(options) is not InstrumentArchiveOptions:
        raise SequenceError("expected verified instrument bundle and archive options")
    _integer(block_frames, "archive block frames", 1, MAX_INSTRUMENT_BLOCK)
    prepared = bundle.prepare()
    channels = prepared.compiled.channels
    if options.payload_bytes(channels) * (len(options.parts) + 1) + MAX_INDEX_BYTES > MAX_ARCHIVE_BYTES:
        raise AudioLimitError("instrument render archive exceeds aggregate byte budget")
    result = prepared.render(options.region, block_frames=block_frames, retain_parts=options.parts)
    records, payloads = [], []
    for index, part in enumerate((None, *options.parts)):
        audio = result.audio if part is None else result.parts[part]
        peak, count = _measure(audio.samples, options.settings.headroom_db)
        if options.encoding == "wav":
            if count and not options.settings.allow_clipping:
                raise AudioContractError("instrument archive output exceeds normalized PCM")
            # Stable stream-specific seed, including for banks with more than
            # MAX_TRACKS sequencer parts. Do not share mutable RNG state.
            from .dither import QuantizationSettings
            seed = options.settings.dither_seed
            if seed is not None:
                seed = int.from_bytes(sha256(f"instrument-archive-v1:{seed}:{index}".encode()).digest()[:4], "big")
            payload = encode_wav_bytes(audio, settings=QuantizationSettings(options.settings.bits,
                seed is not None, seed, options.settings.headroom_db))
        else:
            payload = pcm_bytes(audio)
        path = _path(index, options.encoding)
        records.append(InstrumentArchiveRecord(path, part, len(payload), sha256(payload).hexdigest(), peak, count))
        payloads.append(payload)
    manifest = InstrumentArchiveManifest(bundle.archive_sha256, bundle.project.sha256, prepared.compiled.sample_rate,
                                         channels, options, tuple(records))
    out = BytesIO()
    with zipfile.ZipFile(out, "w", allowZip64=False) as archive:
        archive.writestr(_member(MANIFEST), manifest.encode())
        for record, payload in zip(records, payloads):
            archive.writestr(_member(record.member), payload)
    data = out.getvalue()
    if len(data) > MAX_ARCHIVE_BYTES:
        raise AudioLimitError("instrument render archive exceeds final byte budget")
    return data


@dataclass(frozen=True, slots=True)
class VerifiedInstrumentRenderArchive:
    manifest: InstrumentArchiveManifest
    archive_sha256: str
    archive_bytes: int
    replay_verified: bool

    def summary(self) -> dict:
        return {"protocol": "sonumio-instrument-render-verification-v1", "archive_sha256": self.archive_sha256,
                "archive_bytes": self.archive_bytes, "manifest": self.manifest.as_dict(), "payload_checksums_verified": True,
                "geometry_verified": True, "render_replay_verified": self.replay_verified,
                "unquantized_peak_verified": self.replay_verified or self.manifest.options.encoding == "float32",
                "rights_verified": False, "model_inference": False}


def verify_instrument_render_archive(data: bytes, *, expected_sha256: str | None = None,
                                     replay_bundle: VerifiedInstrumentBundle | None = None,
                                     block_frames: int = 4096) -> VerifiedInstrumentRenderArchive:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_ARCHIVE_BYTES:
        raise AudioLimitError("invalid bounded instrument render archive")
    digest = sha256(data).hexdigest()
    if expected_sha256 is not None:
        _sha(expected_sha256)
        if digest != expected_sha256:
            raise AudioIntegrityError("instrument render archive checksum mismatch")
    try:
        with zipfile.ZipFile(BytesIO(data), "r", allowZip64=False) as archive:
            entries = _checked_zip_members(archive, kind="instrument render archive", index_name=MANIFEST,
                min_members=2, max_members=MAX_INSTRUMENTS + 2, max_index_bytes=MAX_INDEX_BYTES,
                max_payload_bytes=MAX_ARCHIVE_BYTES, max_member_bytes=MAX_ARCHIVE_BYTES)
            _validate_container(data, archive)
            raw = _read_member(archive, entries[MANIFEST], entries[MANIFEST].file_size)
            manifest = parse_archive_manifest(raw)
            if raw != manifest.encode():
                raise AudioFormatError("noncanonical instrument render archive index")
            if set(entries) != {MANIFEST, *(row.member for row in manifest.records)}:
                raise AudioFormatError("missing or unexpected instrument archive payload")
            for row in manifest.records:
                payload = _read_member(archive, entries[row.member], row.bytes_written)
                if sha256(payload).hexdigest() != row.sha256:
                    raise AudioIntegrityError("instrument render payload checksum mismatch")
                if manifest.options.encoding == "wav":
                    info, _ = inspect_wav_bytes(payload)
                    if (info.sample_rate, info.channels, info.frames, info.bits_per_sample) != (
                        manifest.sample_rate, manifest.channels, manifest.options.region.frames, manifest.options.settings.bits
                    ) or info.ignored_chunks:
                        raise AudioIntegrityError("instrument archive WAV geometry mismatch")
                else:
                    samples = np.frombuffer(payload, dtype="<f4")
                    if not np.isfinite(samples).all():
                        raise AudioIntegrityError("nonfinite instrument archive PCM")
                    if _measure(samples, 0.) != (row.effective_peak, row.overrange_samples):
                        raise AudioIntegrityError("lossless instrument archive PCM statistics mismatch")
                del payload
    except (zipfile.BadZipFile, zipfile.LargeZipFile, NotImplementedError, EOFError, RuntimeError) as exc:
        raise AudioFormatError("malformed instrument render archive") from exc
    if replay_bundle is not None:
        if type(replay_bundle) is not VerifiedInstrumentBundle:
            raise SequenceError("expected verified instrument replay bundle")
        if (manifest.source_sha256, manifest.project_sha256) != (replay_bundle.archive_sha256, replay_bundle.project.sha256):
            raise AudioIntegrityError("instrument replay source mismatch")
        if create_instrument_render_archive(replay_bundle, manifest.options, block_frames=block_frames) != data:
            raise AudioIntegrityError("instrument archive differs from exact replay")
    return VerifiedInstrumentRenderArchive(manifest, digest, len(data), replay_bundle is not None)


def publish_instrument_render_archive(path: str | Path, bundle: VerifiedInstrumentBundle,
                                      options: InstrumentArchiveOptions, *, block_frames: int = 4096,
                                      expected_sha256: str | None = None, overwrite: bool = False) -> VerifiedInstrumentRenderArchive:
    data = create_instrument_render_archive(bundle, options, block_frames=block_frames)
    result = verify_instrument_render_archive(data, expected_sha256=expected_sha256)
    _atomic_publish(Path(path), data, suffix=".zip", overwrite=overwrite)
    return result


def read_instrument_render_archive(path: str | Path, *, expected_sha256: str | None = None,
                                   replay_bundle: VerifiedInstrumentBundle | None = None) -> VerifiedInstrumentRenderArchive:
    return verify_instrument_render_archive(_read_local_bytes(path, MAX_ARCHIVE_BYTES), expected_sha256=expected_sha256,
                                            replay_bundle=replay_bundle)


def select_instrument_payload(data: bytes, *, part: str | None = None, expected_sha256: str | None = None) -> tuple[bytes, InstrumentArchiveRecord]:
    verified = verify_instrument_render_archive(data, expected_sha256=expected_sha256)
    record = next((row for row in verified.manifest.records if row.part == part), None)
    if record is None:
        raise SequenceError("instrument render archive does not retain requested part")
    with zipfile.ZipFile(BytesIO(data), "r", allowZip64=False) as archive:
        payload = _read_member(archive, archive.getinfo(record.member), record.bytes_written)
    return payload, record
