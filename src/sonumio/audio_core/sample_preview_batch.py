"""Bounded all-or-nothing batch preview export from one verified project.

A batch can export several regions, solo auditions or alternate master
settings without rebuilding the source bundle. Every job has a unique
identifier and a complete reproducible preview recipe. No individual output
is published until all jobs have rendered and passed verification. Nested
archives are inspected in memory, never extracted or executed.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import zipfile

from .errors import AudioFormatError, AudioIntegrityError, AudioLimitError
from .sample_preview_export import (
    MAX_EXPORT_BYTES, ExportSettings, _preflight_export, create_preview_archive, verify_preview_archive,
)
from .sample_preview_io import parse_preview_object, preview_options_object
from .sample_sequence import SequenceError, _integer, _label
from .sample_sequence_bundle import VerifiedSampleBundle, _atomic_publish, _member, _read_local_bytes, _read_member, _validate_container, _checked_zip_members
from .sample_sequence_io import _array, _object
from .sample_sequence_preview import PreviewOptions
from .sample_sequence_project import _decode, _json, _sha, encode_project

FORMAT = "sonumio-preview-batch-v1"
ARCHIVE_FORMAT = "sonumio-preview-batch-archive-v1"
MANIFEST = "batch.json"
MAX_JOBS = 32
MAX_PLAN_BYTES = 4 * 1024 * 1024
MAX_MANIFEST_BYTES = MAX_PLAN_BYTES + 128 * 1024
MAX_BATCH_BYTES = 64 * 1024 * 1024
MAX_BATCH_RENDER_SAMPLES = 16_000_000


@dataclass(frozen=True, slots=True)
class PreviewJob:
    name: str
    options: PreviewOptions
    settings: ExportSettings = ExportSettings()
    expected_sha256: str | None = None

    def __post_init__(self) -> None:
        _label(self.name, "preview job name")
        if type(self.options) is not PreviewOptions or type(self.settings) is not ExportSettings:
            raise SequenceError("invalid preview job options or settings")
        if self.expected_sha256 is not None:
            _sha(self.expected_sha256)

    def as_dict(self) -> dict:
        return {"name": self.name, "options": preview_options_object(self.options),
                "settings": asdict(self.settings), "expected_sha256": self.expected_sha256}


@dataclass(frozen=True, slots=True)
class BatchPlan:
    bundle_sha256: str
    project_sha256: str
    jobs: tuple[PreviewJob, ...]

    def __post_init__(self) -> None:
        _sha(self.bundle_sha256)
        _sha(self.project_sha256)
        if (type(self.jobs) is not tuple or not 1 <= len(self.jobs) <= MAX_JOBS
                or any(type(job) is not PreviewJob for job in self.jobs)):
            raise SequenceError("expected bounded batch jobs")
        if len({job.name for job in self.jobs}) != len(self.jobs):
            raise SequenceError("duplicate batch job name")

    def as_dict(self) -> dict:
        return {"format": FORMAT, "bundle_sha256": self.bundle_sha256,
                "project_sha256": self.project_sha256, "jobs": [job.as_dict() for job in self.jobs]}


def _parse_job(raw: object) -> PreviewJob:
    obj = _object(raw, {"name", "options"}, {"settings", "expected_sha256"}, "preview batch job")
    settings = _object(obj.get("settings", {}), set(), {"bits", "headroom_db", "allow_clipping", "dither_seed"}, "job export settings")
    return PreviewJob(obj["name"], parse_preview_object(obj["options"]), ExportSettings(**settings), obj.get("expected_sha256"))


def parse_batch_object(raw: object) -> BatchPlan:
    obj = _object(raw, {"format", "bundle_sha256", "project_sha256", "jobs"}, set(), "preview batch")
    if obj["format"] != FORMAT:
        raise SequenceError("unsupported preview batch format")
    jobs = tuple(_parse_job(value) for value in _array(obj["jobs"], MAX_JOBS, "batch jobs"))
    return BatchPlan(obj["bundle_sha256"], obj["project_sha256"], jobs)


def parse_batch_plan(data: bytes) -> BatchPlan:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_PLAN_BYTES:
        raise SequenceError("preview batch plan exceeds byte budget or is empty")
    return parse_batch_object(_decode(data))


def encode_batch_plan(plan: BatchPlan) -> bytes:
    if type(plan) is not BatchPlan:
        raise SequenceError("expected BatchPlan")
    data = _json(plan.as_dict())
    if len(data) > MAX_PLAN_BYTES:
        raise AudioLimitError("preview batch plan exceeds byte budget")
    return data


def _job_path(index: int) -> str:
    return f"renders/{index:03d}.zip"


@dataclass(frozen=True, slots=True)
class BatchEstimate:
    job_count: int
    rendered_samples: int
    estimated_archive_bytes: int
    full_project_frames: int
    sample_rate: int
    channels: int


def estimate_batch(bundle: VerifiedSampleBundle, plan: BatchPlan) -> BatchEstimate:
    if type(bundle) is not VerifiedSampleBundle or type(plan) is not BatchPlan:
        raise SequenceError("expected verified bundle and batch plan")
    if bundle.archive_sha256 != plan.bundle_sha256 or sha256(encode_project(bundle.project)).hexdigest() != plan.project_sha256:
        raise AudioIntegrityError("batch plan source project digest mismatch")
    project = bundle.project
    timeline = project.inspect(bundle.sources)
    names = {track.name for track in project.tracks}
    samples = 0
    # Include outer manifest, central/local headers and per-job manifest
    # estimates. Actual byte budget is checked again after every render.
    estimate = len(encode_batch_plan(plan)) + 32768
    for job in plan.jobs:
        _preflight_export(bundle, job.options, job.settings)
        options = job.options
        if options.region.stop > timeline.frames:
            raise SequenceError(f"batch job {job.name} region exceeds project output")
        if {c.track for c in options.controls} - names:
            raise SequenceError(f"batch job {job.name} references unknown track")
        for curve in (options.master_curve, *(c.curve for c in options.controls)):
            if curve is not None and curve.points[-1].frame >= timeline.frames:
                raise SequenceError(f"batch job {job.name} gain point lies outside project")
        members = 1 + (len(project.tracks) if options.retain_stems else 0)
        region_samples = options.region.frames * project.channels
        samples += region_samples * members
        wav_payload = region_samples * (job.settings.bits // 8)
        estimate += (44 + wav_payload + (wav_payload & 1)) * members
        estimate += len(_json(job.as_dict())) + 32768
        if samples > MAX_BATCH_RENDER_SAMPLES:
            raise AudioLimitError("batch exceeds aggregate output sample budget")
        if estimate > MAX_BATCH_BYTES:
            raise AudioLimitError("batch exceeds aggregate archive byte estimate")
    return BatchEstimate(len(plan.jobs), samples, estimate, timeline.frames, project.sample_rate, project.channels)


@dataclass(frozen=True, slots=True)
class JobRecord:
    name: str
    path: str
    sha256: str
    bytes_written: int
    frames: int
    wav_members: int

    def __post_init__(self) -> None:
        _label(self.name, "render job name")
        if type(self.path) is not str:
            raise SequenceError("invalid batch member path")
        _sha(self.sha256)
        _integer(self.bytes_written, "job archive bytes", 1, MAX_EXPORT_BYTES)
        _integer(self.frames, "job frames", 1, 120 * 192000)
        _integer(self.wav_members, "job WAV member count", 1, 17)


@dataclass(frozen=True, slots=True)
class BatchManifest:
    plan: BatchPlan
    sample_rate: int
    channels: int
    records: tuple[JobRecord, ...]

    def __post_init__(self) -> None:
        if type(self.plan) is not BatchPlan:
            raise SequenceError("expected BatchPlan")
        _integer(self.sample_rate, "batch sample rate", 8000, 192000)
        _integer(self.channels, "batch channels", 1, 2)
        if (type(self.records) is not tuple or len(self.records) != len(self.plan.jobs)
                or any(type(record) is not JobRecord for record in self.records)):
            raise SequenceError("batch record count differs from job plan")
        for i, (job, record) in enumerate(zip(self.plan.jobs, self.records)):
            if record.name != job.name or record.path != _job_path(i) or record.frames != job.options.region.frames:
                raise SequenceError("batch job record differs from planned identity or geometry")
            if job.expected_sha256 is not None and job.expected_sha256 != record.sha256:
                raise AudioIntegrityError("batch job digest differs from expected recipe digest")
            if (record.wav_members > 1) != job.options.retain_stems:
                raise SequenceError("batch record stem count differs from options")
        if sum(r.bytes_written for r in self.records) > MAX_BATCH_BYTES:
            raise AudioLimitError("batch job archives exceed byte budget")
        if sum(r.frames * self.channels * r.wav_members for r in self.records) > MAX_BATCH_RENDER_SAMPLES:
            raise AudioLimitError("batch records exceed aggregate sample budget")

    def as_dict(self) -> dict:
        return {"format": ARCHIVE_FORMAT, "plan": self.plan.as_dict(), "sample_rate": self.sample_rate,
                "channels": self.channels, "records": [asdict(record) for record in self.records]}


def parse_batch_manifest(data: bytes) -> BatchManifest:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_MANIFEST_BYTES:
        raise AudioLimitError("batch manifest exceeds byte budget or is empty")
    raw = _object(_decode(data), {"format", "plan", "sample_rate", "channels", "records"}, set(), "batch manifest")
    if raw["format"] != ARCHIVE_FORMAT:
        raise SequenceError("unsupported batch archive format")
    plan = parse_batch_object(raw["plan"])
    records = tuple(JobRecord(**_object(item, {"name", "path", "sha256", "bytes_written", "frames", "wav_members"}, set(), "job record"))
                    for item in _array(raw["records"], MAX_JOBS, "batch records"))
    return BatchManifest(plan, raw["sample_rate"], raw["channels"], records)


def create_batch_archive(bundle: VerifiedSampleBundle, plan: BatchPlan) -> bytes:
    estimate = estimate_batch(bundle, plan)
    records = []
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w", allowZip64=False) as archive:
        for index, job in enumerate(plan.jobs):
            data = create_preview_archive(bundle, job.options, job.settings)
            verified = verify_preview_archive(data, expected_sha256=job.expected_sha256)
            record = JobRecord(job.name, _job_path(index), verified.archive_sha256, len(data),
                               job.options.region.frames, len(verified.manifest.records))
            if buffer.tell() + len(data) > MAX_BATCH_BYTES:
                raise AudioLimitError("batch actual archive bytes exceed budget")
            archive.writestr(_member(record.path), data)
            records.append(record)
            del data
        manifest = BatchManifest(plan, estimate.sample_rate, estimate.channels, tuple(records))
        encoded = _json(manifest.as_dict())
        if len(encoded) > MAX_MANIFEST_BYTES:
            raise AudioLimitError("batch manifest exceeds byte budget")
        archive.writestr(_member(MANIFEST), encoded)
    if buffer.tell() > MAX_BATCH_BYTES:
        raise AudioLimitError("batch archive exceeds final byte budget")
    return buffer.getvalue()


def _members(archive: zipfile.ZipFile) -> dict[str, zipfile.ZipInfo]:
    return _checked_zip_members(archive, kind="batch archive", index_name=MANIFEST,
                                min_members=2, max_members=MAX_JOBS + 1, max_index_bytes=MAX_MANIFEST_BYTES,
                                max_payload_bytes=MAX_BATCH_BYTES, max_member_bytes=MAX_BATCH_BYTES)


@dataclass(frozen=True, slots=True)
class VerifiedBatchArchive:
    manifest: BatchManifest
    archive_sha256: str
    archive_bytes: int
    replay_verified: bool

    def summary(self) -> dict:
        return {"protocol": "sonumio-preview-batch-verification-v1", "archive_sha256": self.archive_sha256,
                "archive_bytes": self.archive_bytes, "manifest": self.manifest.as_dict(),
                "job_count": len(self.manifest.records), "all_wav_checksums_verified": True,
                "all_jobs_replay_verified": self.replay_verified, "rights_verified": False}


def verify_batch_archive(data: bytes, *, expected_sha256: str | None = None,
                         replay_bundle: VerifiedSampleBundle | None = None) -> VerifiedBatchArchive:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_BATCH_BYTES:
        raise AudioLimitError("batch archive exceeds byte budget or is empty")
    digest = sha256(data).hexdigest()
    if expected_sha256 is not None:
        _sha(expected_sha256)
        if digest != expected_sha256:
            raise AudioIntegrityError("batch archive digest mismatch")
    try:
        with zipfile.ZipFile(BytesIO(data), "r", allowZip64=False) as archive:
            entries = _members(archive)
            _validate_container(data, archive)
            encoded = _read_member(archive, entries[MANIFEST], entries[MANIFEST].file_size)
            manifest = parse_batch_manifest(encoded)
            if encoded != _json(manifest.as_dict()):
                raise AudioFormatError("batch manifest is not canonical")
            if set(entries) != {MANIFEST, *(r.path for r in manifest.records)}:
                raise AudioFormatError("batch archive has missing or unknown members")
            if replay_bundle is not None:
                estimate_batch(replay_bundle, manifest.plan)
            for job, record in zip(manifest.plan.jobs, manifest.records):
                nested = _read_member(archive, entries[record.path], record.bytes_written)
                verified = verify_preview_archive(nested, expected_sha256=record.sha256, replay_bundle=replay_bundle)
                inner = verified.manifest
                if (inner.bundle_sha256 != manifest.plan.bundle_sha256 or inner.project_sha256 != manifest.plan.project_sha256
                        or inner.sample_rate != manifest.sample_rate or inner.channels != manifest.channels
                        or inner.options != job.options or inner.settings != job.settings
                        or len(inner.records) != record.wav_members):
                    raise AudioIntegrityError("nested preview disagrees with batch recipe")
                del nested
    except (zipfile.BadZipFile, zipfile.LargeZipFile, NotImplementedError, EOFError, RuntimeError) as exc:
        raise AudioFormatError("invalid preview batch archive") from exc
    return VerifiedBatchArchive(manifest, digest, len(data), replay_bundle is not None)


def publish_batch_archive(path: str | Path, bundle: VerifiedSampleBundle, plan: BatchPlan, *,
                          expected_sha256: str | None = None, overwrite: bool = False) -> VerifiedBatchArchive:
    data = create_batch_archive(bundle, plan)
    result = verify_batch_archive(data, expected_sha256=expected_sha256)
    _atomic_publish(Path(path), data, suffix=".zip", overwrite=overwrite)
    return result


def read_batch_archive(path: str | Path, *, expected_sha256: str | None = None,
                       replay_bundle: VerifiedSampleBundle | None = None) -> VerifiedBatchArchive:
    return verify_batch_archive(_read_local_bytes(path, MAX_BATCH_BYTES), expected_sha256=expected_sha256,
                                replay_bundle=replay_bundle)


def select_batch_job(data: bytes, name: str, *, expected_sha256: str | None = None) -> bytes:
    """Return one verified nested preview archive, never extract arbitrary paths."""
    _label(name, "batch job name")
    verified = verify_batch_archive(data, expected_sha256=expected_sha256)
    record = next((record for record in verified.manifest.records if record.name == name), None)
    if record is None:
        raise SequenceError("unknown batch job")
    with zipfile.ZipFile(BytesIO(data), "r", allowZip64=False) as archive:
        content = _read_member(archive, archive.getinfo(record.path), record.bytes_written)
    if sha256(content).hexdigest() != record.sha256:
        raise AudioIntegrityError("selected job archive digest mismatch")
    return content
