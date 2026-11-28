"""Deterministic, bounded, authenticated harmonic/percussive audio stem archives.

Unlike a general-purpose ZIP library this format never extracts user-selected
paths. An archive holds exactly a canonical manifest and two ordinary signed
integer-PCM WAVE stems. The manifest records mathematical DSP settings and
checksums, not a claim of perfect source separation or of model inference.

An archive SHA proves byte identity only. It is NOT a signature, provenance
of legal permission, or proof that a claimed source waveform was actually used.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import io
import math
import os
from pathlib import Path
import tempfile
import zipfile

from .contracts import AudioBuffer
from .errors import AudioContractError, AudioFormatError, AudioIntegrityError, AudioLimitError
from .hashing import canonical_json_bytes, parse_canonical_json, strict_sha256, digest_audio
from .hpss import HpssSettings, split_harmonic_percussive

FORMAT = "sonumio-complementary-hpss-package-v1"
MEMBERS = ("manifest.json", "harmonic.wav", "percussive.wav")
ZIP_DATE = (1980, 1, 1, 0, 0, 0)
MAX_PACKAGE_BYTES = 64 * 1024 * 1024
MAX_MANIFEST_BYTES = 32 * 1024
MAX_STEM_BYTES = 24 * 1024 * 1024
MAX_TOTAL_AUDIO_BYTES = 48 * 1024 * 1024
MAX_SAMPLES = 6_000_000


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _integer(value, label: str, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise AudioContractError(f"Invalid {label}: expected bounded integer")
    return value


@dataclass(frozen=True, slots=True)
class HpssBundleOptions:
    hpss: HpssSettings = HpssSettings()
    output_bits: int = 16
    dither_seed: int | None = None
    maximum_archive_bytes: int = MAX_PACKAGE_BYTES

    def __post_init__(self):
        if not isinstance(self.hpss, HpssSettings):
            raise AudioContractError("Expected validated HPSS filter settings")
        _integer(self.output_bits, "HPSS output bit depth", 8, 32)
        if self.output_bits not in (8, 16, 24, 32):
            raise AudioContractError("HPSS archive supports integer PCM only")
        if self.dither_seed is not None:
            _integer(self.dither_seed, "HPSS dither seed", 0, 2**32-1)
        _integer(self.maximum_archive_bytes, "HPSS archive byte budget",
                 1024, MAX_PACKAGE_BYTES)


@dataclass(frozen=True, slots=True)
class HpssArchiveReceipt:
    archive_sha256: str
    archive_bytes: int
    manifest_sha256: str
    harmonic_wav_sha256: str
    percussive_wav_sha256: str
    source_audio_sha256: str
    channels: int
    frames: int
    sample_rate: int
    bits_per_sample: int
    reconstruction_peak_error: float
    protocol: str = FORMAT

    def as_dict(self) -> dict:
        return {
            **asdict(self),
            "trained_model_inference": False,
            "perfect_source_separation_claimed": False,
            "perceptual_quality_established": False,
            "source_recording_modified": False,
            "signature_verified": False,
        }


def _zip_info(name: str) -> zipfile.ZipInfo:
    if name not in MEMBERS:
        raise AudioFormatError("Unexpected HPSS package member name")
    info = zipfile.ZipInfo(name, date_time=ZIP_DATE)
    info.create_system = 3
    info.compress_type = zipfile.ZIP_STORED
    info.external_attr = 0o100644 << 16
    info.extra = b""
    info.comment = b""
    return info


def _canonical_zip(manifest: bytes, harmonic: bytes, percussive: bytes) -> bytes:
    if (type(manifest) is not bytes or not 0 < len(manifest) <= MAX_MANIFEST_BYTES
            or any(type(w) is not bytes or not 44 < len(w) <= MAX_STEM_BYTES
                   for w in (harmonic, percussive))):
        raise AudioLimitError("HPSS archive members violate size budgets")
    if len(harmonic) + len(percussive) > MAX_TOTAL_AUDIO_BYTES:
        raise AudioLimitError("HPSS total PCM bytes exceed memory budget")
    output = io.BytesIO()
    with zipfile.ZipFile(output, mode="w", compression=zipfile.ZIP_STORED,
                         allowZip64=False) as archive:
        for name, value in zip(MEMBERS, (manifest, harmonic, percussive)):
            archive.writestr(_zip_info(name), value)
    content = output.getvalue()
    if len(content) > MAX_PACKAGE_BYTES:
        raise AudioLimitError("HPSS ZIP exceeds maximum archive size")
    return content


def _read_zip(raw: bytes) -> tuple[bytes, bytes, bytes]:
    """Bounded strict reader; no extraction and no arbitrary filenames."""
    if type(raw) is not bytes or not 300 <= len(raw) <= MAX_PACKAGE_BYTES:
        raise AudioLimitError("HPSS ZIP exceeds bounded input byte count")
    try:
        with zipfile.ZipFile(io.BytesIO(raw), "r") as archive:
            if archive.comment:
                raise AudioFormatError("HPSS ZIP comments are forbidden")
            infos = archive.infolist()
            if len(infos) != len(MEMBERS) or tuple(x.filename for x in infos) != MEMBERS:
                raise AudioFormatError("HPSS archive requires three canonical filenames")
            maxima = (MAX_MANIFEST_BYTES, MAX_STEM_BYTES, MAX_STEM_BYTES)
            if sum(info.file_size for info in infos[1:]) > MAX_TOTAL_AUDIO_BYTES:
                raise AudioLimitError("HPSS ZIP declares excessive PCM payload")
            contents = []
            for info, bound in zip(infos, maxima):
                if (info.compress_type != zipfile.ZIP_STORED or info.flag_bits != 0
                        or info.is_dir() or info.extra or info.comment
                        or info.file_size != info.compress_size
                        or not 0 < info.file_size <= bound
                        or info.create_system != 3
                        or info.external_attr != (0o100644 << 16)):
                    raise AudioFormatError("Noncanonical or unsafe HPSS member attributes")
                with archive.open(info, "r") as stream:
                    body = stream.read(bound + 1)
                    if len(body) != info.file_size or stream.read(1):
                        raise AudioIntegrityError("HPSS ZIP member length mismatch")
                contents.append(body)
    except (zipfile.BadZipFile, zipfile.LargeZipFile, EOFError,
            NotImplementedError, RuntimeError, ValueError) as exc:
        raise AudioFormatError("Malformed HPSS ZIP archive") from exc
    manifest, harmonic, percussive = contents
    if _canonical_zip(manifest, harmonic, percussive) != raw:
        raise AudioIntegrityError("HPSS ZIP not in canonical byte representation")
    return manifest, harmonic, percussive


def _validate_manifest(data: object, *, harmonic: bytes, percussive: bytes) -> dict:
    from .waveio import inspect_wav_bytes
    if type(data) is not dict or set(data) != {
        "protocol", "source_audio_sha256", "sample_rate", "channels", "frames",
        "output_bits", "dither_seed", "hpss_settings", "dsp_report", "members"
    }:
        raise AudioFormatError("Unknown or incomplete HPSS manifest schema")
    if data["protocol"] != FORMAT:
        raise AudioFormatError("Unsupported HPSS archive protocol")
    strict_sha256(data["source_audio_sha256"])
    for name, low, high in (("sample_rate", 8000, 192000),
                            ("channels", 1, 8), ("frames", 1, MAX_SAMPLES),
                            ("output_bits", 8, 32)):
        _integer(data[name], name, low, high)
    if data["output_bits"] not in (8, 16, 24, 32):
        raise AudioFormatError("Unsupported HPSS WAV bit depth")
    if data["dither_seed"] is not None:
        _integer(data["dither_seed"], "HPSS archive dither seed", 0, 2**32-1)
    if type(data["hpss_settings"]) is not dict:
        raise AudioFormatError("HPSS settings must be an object")
    try:
        if set(data["hpss_settings"]) != set(asdict(HpssSettings())):
            raise AudioFormatError("Incomplete HPSS filter configuration")
        HpssSettings(**data["hpss_settings"])
    except TypeError as exc:
        raise AudioFormatError("Malformed HPSS filter configuration") from exc
    report = data["dsp_report"]
    expected_stats = {
        "protocol", "channels", "frames", "sample_rate", "analysis_frames",
        "fft_bins", "harmonic_median_frames", "percussive_median_bins",
        "harmonic_energy_fraction", "percussive_energy_fraction",
        "signal_peak", "harmonic_peak", "percussive_peak",
        "reconstruction_peak_error", "reconstruction_rms_error",
        "model_inference", "perfect_instrument_isolation_claimed",
        "perceptual_quality_established", "source_recording_modified",
    }
    if (type(report) is not dict or set(report) != expected_stats
            or report["protocol"] != "sonumio-median-hpss-v1"):
        raise AudioFormatError("Invalid HPSS diagnostic receipt")
    if any(report[key] is not False for key in (
        "model_inference", "perfect_instrument_isolation_claimed",
        "perceptual_quality_established", "source_recording_modified",
    )):
        raise AudioFormatError("HPSS diagnostics claim unsupported provenance")
    for field in ("channels", "frames", "sample_rate"):
        if type(report[field]) is not int or report[field] != data[field]:
            raise AudioIntegrityError("HPSS diagnostics disagree with source geometry")
    for field in ("analysis_frames", "fft_bins", "harmonic_median_frames",
                  "percussive_median_bins"):
        _integer(report[field], field, 1, MAX_SAMPLES)
    for field in ("harmonic_energy_fraction", "percussive_energy_fraction",
                  "signal_peak", "harmonic_peak", "percussive_peak",
                  "reconstruction_peak_error", "reconstruction_rms_error"):
        value = report[field]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise AudioFormatError("HPSS diagnostics require nonnegative finite numbers")
    for field in ("harmonic_energy_fraction", "percussive_energy_fraction"):
        if report[field] > 1.:
            raise AudioFormatError("HPSS component energy fraction outside [0,1]")
    if (report["harmonic_median_frames"] != data["hpss_settings"]["harmonic_median_frames"]
            or report["percussive_median_bins"] != data["hpss_settings"]["percussive_median_bins"]
            or report["fft_bins"] != data["hpss_settings"]["n_fft"] // 2 + 1):
        raise AudioIntegrityError("HPSS diagnostics disagree with filter geometry")
    members = data["members"]
    if (type(members) is not list or len(members) != 2
            or any(type(row) is not dict or set(row) != {"name", "sha256", "bytes"}
                   for row in members)):
        raise AudioFormatError("Invalid HPSS member digest rows")
    for row, (name, wav) in zip(members, zip(MEMBERS[1:], (harmonic, percussive))):
        if row["name"] != name or type(row["bytes"]) is not int or row["bytes"] != len(wav):
            raise AudioIntegrityError("HPSS manifest/WAV geometry differs")
        strict_sha256(row["sha256"])
        if row["sha256"] != _digest(wav):
            raise AudioIntegrityError("HPSS member WAV digest mismatch")
        info, _ = inspect_wav_bytes(wav)
        if (info.sample_rate != data["sample_rate"]
                or info.channels != data["channels"]
                or info.frames != data["frames"]
                or info.bits_per_sample != data["output_bits"]):
            raise AudioIntegrityError("HPSS harmonic/percussive WAV geometry differs")
    return data


def inspect_hpss_bundle(raw: bytes, *, expected_sha256: str | None = None) -> HpssArchiveReceipt:
    if expected_sha256 is not None:
        strict_sha256(expected_sha256)
        if _digest(raw) != expected_sha256:
            raise AudioIntegrityError("HPSS ZIP does not match pinned SHA256")
    manifest, harmonic, percussive = _read_zip(raw)
    data = parse_canonical_json(manifest, max_bytes=MAX_MANIFEST_BYTES)
    if canonical_json_bytes(data, max_bytes=MAX_MANIFEST_BYTES) != manifest:
        raise AudioFormatError("HPSS manifest is not canonical JSON")
    _validate_manifest(data, harmonic=harmonic, percussive=percussive)
    report = data["dsp_report"]
    return HpssArchiveReceipt(
        _digest(raw), len(raw), _digest(manifest), _digest(harmonic),
        _digest(percussive), data["source_audio_sha256"],
        data["channels"], data["frames"], data["sample_rate"],
        data["output_bits"], float(report["reconstruction_peak_error"]),
    )


def create_hpss_bundle(audio: AudioBuffer,
                       options: HpssBundleOptions = HpssBundleOptions()) -> tuple[bytes, HpssArchiveReceipt]:
    """Partition the original STFT and produce reproducible stem ZIP bytes."""
    if not isinstance(audio, AudioBuffer) or not isinstance(options, HpssBundleOptions):
        raise AudioContractError("Expected immutable AudioBuffer and bundle settings")
    if audio.channels * audio.frames > MAX_SAMPLES:
        raise AudioLimitError("HPSS source exceeds bounded output sample budget")
    estimated = audio.channels * audio.frames * (options.output_bits // 8) * 2
    if estimated + MAX_MANIFEST_BYTES + 1024 > options.maximum_archive_bytes:
        raise AudioLimitError("HPSS output exceeds requested archive budget")
    from .dither import QuantizationSettings
    from .waveio import encode_wav_bytes
    separated = split_harmonic_percussive(audio, options.hpss)
    waveforms = []
    for index, part in enumerate((separated.harmonic, separated.percussive)):
        seed = ((options.dither_seed + index) & 0xffffffff
                if options.dither_seed is not None else None)
        wav = encode_wav_bytes(part, settings=QuantizationSettings(
            bits=options.output_bits, dither=seed is not None, seed=seed,
        ))
        waveforms.append(wav)
    harmonic, percussive = waveforms
    manifest = {
        "protocol": FORMAT,
        "source_audio_sha256": digest_audio(audio),
        "sample_rate": audio.sample_rate,
        "channels": audio.channels,
        "frames": audio.frames,
        "output_bits": options.output_bits,
        "dither_seed": options.dither_seed,
        "hpss_settings": asdict(options.hpss),
        "dsp_report": separated.stats.as_dict(),
        "members": [
            {"name": name, "bytes": len(wav), "sha256": _digest(wav)}
            for name, wav in zip(MEMBERS[1:], (harmonic, percussive))
        ],
    }
    encoded = canonical_json_bytes(manifest, max_bytes=MAX_MANIFEST_BYTES)
    result = _canonical_zip(encoded, harmonic, percussive)
    if len(result) > options.maximum_archive_bytes:
        raise AudioLimitError("HPSS archive exceeds requested publication limit")
    return result, inspect_hpss_bundle(result)


def _distinct_input_output(source: Path | None, target: Path) -> None:
    if source is not None:
        from .room_response_io import ensure_distinct
        ensure_distinct(source, target)


def publish_hpss_bundle(raw: bytes, destination: Path | str, *,
                        expected_sha256: str | None = None,
                        source_path: Path | str | None = None,
                        overwrite: bool = False, create_parent: bool = False) -> HpssArchiveReceipt:
    """Atomic, verified local publication; no partial/temporary stem files."""
    if type(overwrite) is not bool or type(create_parent) is not bool:
        raise AudioContractError("HPSS overwrite/create-parent flags must be boolean")
    target = Path(destination)
    if target.suffix.lower() != ".zip":
        raise AudioFormatError("HPSS archive output requires .zip extension")
    source = Path(source_path) if source_path is not None else None
    _distinct_input_output(source, target)
    receipt = inspect_hpss_bundle(raw, expected_sha256=expected_sha256)
    from .asset_archive import _parent, _target
    _parent(target, create_parent)
    _target(target, overwrite)
    scratch = None
    try:
        with tempfile.NamedTemporaryFile(mode="w+b", dir=target.parent,
                                         prefix=".sonumio-hpss-", suffix=".partial",
                                         delete=False) as stream:
            scratch = Path(stream.name)
            if stream.write(raw) != len(raw):
                raise OSError("HPSS archive staged short write")
            stream.flush()
            os.fsync(stream.fileno())
            stream.seek(0)
            digest = hashlib.sha256()
            written = 0
            while True:
                payload = stream.read(1024*1024)
                if not payload:
                    break
                written += len(payload)
                digest.update(payload)
            if written != len(raw) or digest.hexdigest() != receipt.archive_sha256:
                raise AudioIntegrityError("HPSS archive staged copy mismatch")
        _distinct_input_output(source, target)
        _parent(target, False)
        _target(target, overwrite)
        if overwrite:
            os.replace(scratch, target)
            scratch = None
        else:
            try:
                os.link(scratch, target)
            except FileExistsError as exc:
                raise AudioFormatError("HPSS archive already exists; use overwrite") from exc
            except OSError as exc:
                raise AudioFormatError("Atomic HPSS no-clobber publication unsupported") from exc
        return receipt
    finally:
        if scratch is not None:
            scratch.unlink(missing_ok=True)
