"""Portable rendered-stem archives, with structural and independent replay checks.

The archive stores the master and individually quantized source stems. It
does not embed the original sample library. Structural inspection verifies
actual decoded PCM, WAV geometry and quantized reassembly error. Original
render claims are independently verified only with the pinned project and
its independently supplied source WAVs.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import io
import json
from pathlib import Path
import struct
import zipfile

from .asset_archive import _member_info, _snapshot
from .contracts import AudioLayout, AudioSpec
from .hashing import digest_audio
from .sample_bank import MAX_BANK_SOURCES
from .sample_bank_archive import MAX_RECEIPT_BYTES, _preflight_zip, _publish, _read_member
from .sample_bank_project import ExportFormat, LoadedProject, _distinct, load_project, source_paths
from .sample_bank_stems import (
    EncodedStem, EncodedStemProject, MAX_STEM_PCM_BYTES, MAX_STEM_WAV_BYTES,
    quantized_reconstruction_error, render_project_stems, stem_dither_seed,
)
from .sample_bank_sequence import SequenceError, SequenceLimitError, identifier, integer, number
from .sample_bank_sequence_io import (
    _array, _bad_constant, _check_nesting, _object, _pairs, _parse_int, _parse_float,
    canonical_bytes, validate_digest,
)
from .wave_reader import _decode_canonical_header
from .waveio import decode_wav_bytes

MANIFEST = "manifest.json"
MASTER = "master.wav"
SCHEMA = "sonumio-sample-bank-stem-archive-v1"
MAX_ARCHIVE_BYTES = MAX_STEM_WAV_BYTES + MAX_RECEIPT_BYTES + 64 * 1024
MAX_MEMBERS = MAX_BANK_SOURCES + 2


def _stem_name(source_id):
    return "stems/" + identifier(source_id, "stem ID") + ".wav"


def _digest(raw):
    return sha256(raw).hexdigest()


def _checked_receipt(receipt, schema):
    if type(receipt) is not dict or receipt.get("schema") != schema:
        raise SequenceError("Invalid stem archive receipt schema")
    claimed = validate_digest(receipt.get("receipt_sha256"))
    body = dict(receipt)
    body.pop("receipt_sha256")
    if _digest(canonical_bytes(body)) != claimed:
        raise SequenceError("Stem archive receipt SHA-256 mismatch")
    return receipt


def _manifest_bytes(receipt):
    raw = canonical_bytes({"schema": SCHEMA, "receipt": receipt})
    if not 1 <= len(raw) <= MAX_RECEIPT_BYTES:
        raise SequenceLimitError("Stem archive manifest exceeds byte budget")
    return raw


def _encode(manifest, master, stems):
    if not 1 <= len(manifest) <= MAX_RECEIPT_BYTES:
        raise SequenceLimitError("Invalid stem manifest size")
    if type(stems) is not dict or len(stems) > MAX_BANK_SOURCES:
        raise SequenceLimitError("Invalid stem archive member count")
    if any(type(raw) is not bytes or len(raw) <= 44 for raw in (master, *stems.values())):
        raise SequenceError("Expected complete immutable WAV members")
    if len(master) + sum(map(len, stems.values())) > MAX_STEM_WAV_BYTES:
        raise SequenceLimitError("Stem archive WAVs exceed byte budget")
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED, allowZip64=False) as archive:
        archive.writestr(_member_info(MANIFEST), manifest)
        archive.writestr(_member_info(MASTER), master)
        for source_id in sorted(stems):
            archive.writestr(_member_info(_stem_name(source_id)), stems[source_id])
    raw = output.getvalue()
    if len(raw) > MAX_ARCHIVE_BYTES:
        raise SequenceLimitError("Stem archive exceeds byte budget")
    return raw


def _parse_manifest(raw):
    if type(raw) is not bytes or not 1 <= len(raw) <= MAX_RECEIPT_BYTES:
        raise SequenceLimitError("Invalid stem manifest size")
    _check_nesting(raw)
    try:
        manifest = json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs,
                              parse_constant=_bad_constant, parse_int=_parse_int,
                          parse_float=_parse_float)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise SequenceError("Malformed stem manifest JSON") from exc
    _object(manifest, ("schema", "receipt"))
    if manifest["schema"] != SCHEMA:
        raise SequenceError("Unsupported stem archive schema")
    try:
        canonical = canonical_bytes(manifest)
    except (ValueError, TypeError, OverflowError) as exc:
        raise SequenceError("Invalid finite stem manifest data") from exc
    if canonical != raw:
        raise SequenceError("Stem archive manifest must be canonical")
    receipt = _object(manifest["receipt"], (
        "schema", "project_bytes_sha256", "project_sha256", "sources", "format",
        "render", "master", "stems", "decoded_reconstruction",
        "source_audio_verified", "audio_rendered", "receipt_sha256",
    ))
    _checked_receipt(receipt, "sonumio-sample-bank-stem-export-v1")
    validate_digest(receipt["project_bytes_sha256"])
    validate_digest(receipt["project_sha256"])
    if receipt["source_audio_verified"] is not True or receipt["audio_rendered"] is not True:
        raise SequenceError("Invalid stem render declaration")
    fmt = ExportFormat(**_object(receipt["format"], ("bits", "dither_seed")))
    source_ids = []
    for source in _array(receipt["sources"], 1, MAX_BANK_SOURCES):
        if type(source) is not dict:
            raise SequenceError("Invalid source declaration")
        source_ids.append(identifier(source.get("id"), "declared source ID"))
        validate_digest(source.get("source_sha256"))
        validate_digest(source.get("pcm_sha256"))
    if source_ids != sorted(set(source_ids)):
        raise SequenceError("Stem source declarations must be sorted and unique")
    render = _object(receipt["render"], (
        "schema", "master", "stems", "include_silent", "sum_protocol",
        "exact_unquantized_reconstruction", "model_inference", "receipt_sha256",
    ))
    _checked_receipt(render, "sonumio-sample-bank-stems-v1")
    if (type(render["include_silent"]) is not bool or
            render["exact_unquantized_reconstruction"] is not True or
            render["model_inference"] is not False or
            render["sum_protocol"] != "source-id-ordered-float64-to-float32-v1"):
        raise SequenceError("Invalid source stem render protocol")
    _checked_receipt(render["master"], "sonumio-sample-bank-render-v1")
    validate_digest(render["master"].get("output_pcm_sha256"))
    master = _member_record(receipt["master"], None, fmt)
    stems = []
    for record in _array(receipt["stems"], 0, MAX_BANK_SOURCES):
        if type(record) is not dict:
            raise SequenceError("Invalid stem member record")
        source_id = identifier(record.get("source_id"), "stem source ID")
        stems.append(_member_record(record, source_id, fmt))
    ids = [record["source_id"] for record in stems]
    if ids != sorted(set(ids)) or not set(ids) <= set(source_ids):
        raise SequenceError("Stem member IDs must be sorted unique declared sources")
    if render["include_silent"] and ids != source_ids:
        raise SequenceError("Archive omitted a declared silent stem")
    raw_stems = _array(render["stems"], 0, MAX_BANK_SOURCES)
    if len(raw_stems) != len(stems):
        raise SequenceError("Pre-encoding stem count differs from member count")
    for pre, encoded in zip(raw_stems, stems):
        _object(pre, ("source_id", "pcm_sha256", "sample_rate", "frames", "channels",
                      "trigger_count", "peak_polyphony", "peak", "rms"))
        if (pre["source_id"] != encoded["source_id"] or
                pre["pcm_sha256"] != encoded["pre_encoding_pcm_sha256"] or
                any(pre[field] != encoded[field] for field in ("sample_rate", "frames", "channels"))):
            raise SequenceError("Pre-encoding stem declaration differs from member record")
        integer(pre["trigger_count"], "trigger count", 0, 2048)
        integer(pre["peak_polyphony"], "polyphony", 0, min(64, pre["trigger_count"]))
        number(pre["peak"], "pre-encoding peak", 0, 1)
        number(pre["rms"], "pre-encoding RMS", 0, 1)
    pre_master = render["master"]
    if (pre_master["output_pcm_sha256"] != master["pre_encoding_pcm_sha256"] or
            pre_master.get("output_frames") != master["frames"] or
            pre_master.get("output_channels") != master["channels"]):
        raise SequenceError("Pre-encoding master differs from member record")
    return receipt, master, stems


def _member_record(record, source_id, fmt):
    _object(record, (
        "role", "source_id", "sample_rate", "channels", "frames", "bits",
        "dither_seed", "wav_bytes", "wav_sha256", "pre_encoding_pcm_sha256",
        "decoded_pcm_sha256", "quantization_error",
    ))
    role = "master" if source_id is None else "stem"
    if record["role"] != role or record["source_id"] != source_id:
        raise SequenceError("Unexpected stem role or source ID")
    integer(record["sample_rate"], "member sample rate", 8000, 192000)
    integer(record["channels"], "member channels", 1, 2)
    integer(record["frames"], "member frames", 1, record["sample_rate"] * 120)
    integer(record["bits"], "member bit depth", 8, 32)
    if record["bits"] != fmt.bits:
        raise SequenceError("Stem member bit depth differs from format")
    seed = fmt.dither_seed if source_id is None else stem_dither_seed(fmt.dither_seed, source_id)
    if record["dither_seed"] is not None:
        integer(record["dither_seed"], "member dither seed", 0, 2**32 - 1)
    if record["dither_seed"] != seed:
        raise SequenceError("Stem member dither seed differs from protocol")
    integer(record["wav_bytes"], "member byte length", 45, MAX_STEM_WAV_BYTES)
    for field in ("wav_sha256", "pre_encoding_pcm_sha256", "decoded_pcm_sha256"):
        validate_digest(record[field])
    error = _object(record["quantization_error"], ("peak", "rms"))
    number(error["peak"], "quantization peak error", 0, 2)
    number(error["rms"], "quantization RMS error", 0, error["peak"])
    return record


def _decode_member(raw, record, remaining):
    if len(raw) != record["wav_bytes"] or _digest(raw) != record["wav_sha256"]:
        raise SequenceError("Stem member WAV SHA-256 or length mismatch")
    info = _decode_canonical_header(raw[:44], len(raw))
    if info.data_bytes & 1 and raw[-1] != 0:
        raise SequenceError("Stem member has noncanonical padding")
    if ((info.sample_rate, info.channels, info.frames, info.bits_per_sample) !=
            (record["sample_rate"], record["channels"], record["frames"], record["bits"])):
        raise SequenceError("Stem WAV geometry differs from manifest")
    spec = AudioSpec(info.sample_rate, AudioLayout.for_channels(info.channels), info.frames)
    if spec.byte_count > remaining:
        raise SequenceLimitError("Decoded stem payload exceeds aggregate PCM budget")
    audio = decode_wav_bytes(raw)
    if digest_audio(audio) != record["decoded_pcm_sha256"]:
        raise SequenceError("Stem member decoded PCM SHA-256 mismatch")
    return EncodedStem(record["source_id"], raw, audio, record)


@dataclass(frozen=True, slots=True)
class VerifiedStemArchive:
    archive_sha256: str
    archive_bytes: int
    master: EncodedStem
    stems: tuple[EncodedStem, ...]
    receipt: dict
    replay_verified: bool

    def as_dict(self):
        return {
            "schema": "sonumio-verified-sample-bank-stem-archive-v1",
            "archive_sha256": self.archive_sha256,
            "archive_bytes": self.archive_bytes,
            "receipt": self.receipt,
            "stem_count": len(self.stems),
            "member_pcm_verified": True,
            "decoded_reconstruction_verified": True,
            "original_source_replay_verified": self.replay_verified,
            "signature_verified": False,
        }


def verify_stem_archive_bytes(raw: bytes, *, expected_sha256: str | None = None,
                              loaded: LoadedProject | None = None) -> VerifiedStemArchive:
    entries = _preflight_zip(raw, minimum=2, maximum=MAX_MEMBERS, max_bytes=MAX_ARCHIVE_BYTES)
    digest = _digest(raw)
    if expected_sha256 is not None and digest != validate_digest(expected_sha256):
        raise SequenceError("Stem archive SHA-256 mismatch")
    if loaded is not None and type(loaded) is not LoadedProject:
        raise SequenceError("Expected LoadedProject for independent replay")
    try:
        with zipfile.ZipFile(io.BytesIO(raw), "r") as archive:
            infos = archive.infolist()
            names = [info.filename for info in infos]
            if (len(infos) != entries or archive.comment or
                    len(set(names)) != len(names) or names[:2] != [MANIFEST, MASTER]):
                raise SequenceError("Unexpected or duplicate stem archive members")
            manifest = _read_member(archive, infos[0], MAX_RECEIPT_BYTES)
            receipt, master_record, stem_records = _parse_manifest(manifest)
            expected = [MANIFEST, MASTER, *(_stem_name(record["source_id"]) for record in stem_records)]
            if names != expected:
                raise SequenceError("Stem archive names/order differ from manifest")
            if sum(info.file_size for info in infos[1:]) > MAX_STEM_WAV_BYTES:
                raise SequenceLimitError("Stem archive WAV payload exceeds budget")
            remaining = MAX_STEM_PCM_BYTES
            master = _decode_member(_read_member(archive, infos[1], MAX_STEM_WAV_BYTES),
                                    master_record, remaining)
            remaining -= master.decoded.spec.byte_count
            stems = []
            for info, record in zip(infos[2:], stem_records):
                stem = _decode_member(_read_member(archive, info, MAX_STEM_WAV_BYTES),
                                      record, remaining)
                remaining -= stem.decoded.spec.byte_count
                if stem.decoded.spec != master.decoded.spec:
                    raise SequenceError("Stem and master clocks/layouts differ")
                stems.append(stem)
    except (zipfile.BadZipFile, zipfile.LargeZipFile, EOFError, RuntimeError,
            NotImplementedError, UnicodeError, struct.error) as exc:
        raise SequenceError("Malformed stem archive ZIP") from exc
    stems = tuple(stems)
    canonical = _encode(manifest, master.wav, {stem.source_id: stem.wav for stem in stems})
    if canonical != raw:
        raise SequenceError("Stem ZIP representation is not canonical")
    measured = quantized_reconstruction_error(master.decoded, stems)
    if canonical_bytes(measured) != canonical_bytes(receipt["decoded_reconstruction"]):
        raise SequenceError("Declared decoded stem reconstruction differs from measured PCM")
    if loaded is not None:
        replay = render_project_stems(loaded, include_silent=receipt["render"]["include_silent"])
        if (canonical_bytes(replay.receipt) != canonical_bytes(receipt) or
                replay.master.wav != master.wav or
                [(stem.source_id, stem.wav) for stem in replay.stems] !=
                [(stem.source_id, stem.wav) for stem in stems]):
            raise SequenceError("Independent original source stem replay mismatch")
    return VerifiedStemArchive(digest, len(raw), master, stems, receipt, loaded is not None)


def create_stem_archive_bytes(loaded: LoadedProject, *, include_silent=True) -> bytes:
    result = render_project_stems(loaded, include_silent=include_silent)
    return _encode(_manifest_bytes(result.receipt), result.master.wav,
                   {stem.source_id: stem.wav for stem in result.stems})


def read_stem_archive_file(path, *, expected_sha256=None, loaded=None):
    if expected_sha256 is not None:
        validate_digest(expected_sha256)
    raw = _snapshot(path, MAX_ARCHIVE_BYTES)
    return verify_stem_archive_bytes(raw, expected_sha256=expected_sha256, loaded=loaded)


def export_stem_archive(project_path, destination, *, bindings: dict,
                        expected_project_sha256=None, expected_archive_sha256=None,
                        include_silent=True, overwrite=False, create_parent=False):
    if any(type(flag) is not bool for flag in (include_silent, overwrite, create_parent)):
        raise SequenceError("Invalid stem archive publication flags")
    if expected_archive_sha256 is not None:
        validate_digest(expected_archive_sha256)
    target = Path(destination)
    if target.suffix.lower() != ".zip":
        raise SequenceError("Stem archive destination must end in .zip")
    loaded = load_project(project_path, bindings=bindings, expected_sha256=expected_project_sha256)
    paths = (Path(project_path), *source_paths(loaded.project, bindings).values())
    _distinct(target, paths)
    raw = create_stem_archive_bytes(loaded, include_silent=include_silent)
    result = verify_stem_archive_bytes(raw, expected_sha256=expected_archive_sha256, loaded=loaded)
    _distinct(target, paths)
    _publish(raw, target, result.archive_sha256, overwrite=overwrite, create_parent=create_parent)
    return result
