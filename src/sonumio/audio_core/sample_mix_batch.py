"""All-or-nothing alternate mix renders for one verified source bundle.

Each job owns its complete graph, frame region, and quantization settings.
Unlike a batch of independent preview jobs, causal mixes may process a long
prefix to reconstruct insert state: admission limits account for that work,
not just the output window. Archives reuse the existing bounded mix verifier.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import zipfile

from .contracts import check_rate
from .errors import AudioFormatError, AudioIntegrityError, AudioLimitError
from .sample_mix_archive import create_mix_archive, preflight_mix_archive, verify_mix_archive
from .sample_mix_io import MixRecipe, parse_recipe
from .sample_preview_batch import JobRecord
from .sample_preview_export import ExportSettings
from .sample_sequence import SequenceError, _integer, _label
from .sample_sequence_bundle import (VerifiedSampleBundle, _atomic_publish, _checked_zip_members,
    _member, _read_local_bytes, _read_member, _validate_container)
from .sample_sequence_io import _array, _object
from .sample_sequence_project import _decode, _json, _sha, encode_project

FORMAT = "sonumio-mix-batch-v1"
ARCHIVE_FORMAT = "sonumio-mix-batch-archive-v1"
MANIFEST = "mix-batch.json"
MAX_JOBS = 16
MAX_PLAN_BYTES = 4 * 1024 * 1024
MAX_MANIFEST_BYTES = MAX_PLAN_BYTES + 128 * 1024
MAX_BATCH_BYTES = 64 * 1024 * 1024
MAX_BATCH_WORK = 600_000_000
MAX_BATCH_SAMPLES = 12_000_000


def _job_path(index: int) -> str:
    return f"mixes/{index:03d}.zip"


@dataclass(frozen=True, slots=True)
class MixJob:
    name: str
    recipe: MixRecipe
    settings: ExportSettings = ExportSettings()
    expected_sha256: str | None = None

    def __post_init__(self):
        _label(self.name, "mix job name")
        if type(self.recipe) is not MixRecipe or type(self.settings) is not ExportSettings:
            raise SequenceError("invalid mix job recipe or settings")
        if self.expected_sha256 is not None:
            _sha(self.expected_sha256)

    def as_dict(self):
        return {"name": self.name, "recipe": self.recipe.as_object(),
                "settings": asdict(self.settings), "expected_sha256": self.expected_sha256}


@dataclass(frozen=True, slots=True)
class MixBatchPlan:
    bundle_sha256: str
    jobs: tuple[MixJob, ...]

    def __post_init__(self):
        _sha(self.bundle_sha256)
        if (type(self.jobs) is not tuple or not 1 <= len(self.jobs) <= MAX_JOBS
                or any(type(job) is not MixJob for job in self.jobs)):
            raise SequenceError("expected bounded mix batch jobs")
        if len({job.name for job in self.jobs}) != len(self.jobs):
            raise SequenceError("duplicate mix job identifier")
        if any(job.recipe.bundle_sha256 != self.bundle_sha256 for job in self.jobs):
            raise AudioIntegrityError("mix batch jobs must bind the same source archive")

    def as_dict(self):
        return {"format": FORMAT, "bundle_sha256": self.bundle_sha256,
                "jobs": [job.as_dict() for job in self.jobs]}

    def encode(self):
        data = _json(self.as_dict())
        if len(data) > MAX_PLAN_BYTES:
            raise AudioLimitError("mix batch plan exceeds byte budget")
        return data

    @property
    def sha256(self):
        return sha256(self.encode()).hexdigest()


def _parse_plan(raw: object) -> MixBatchPlan:
    obj = _object(raw, {"format", "bundle_sha256", "jobs"}, set(), "mix batch plan")
    if obj["format"] != FORMAT:
        raise SequenceError("unknown mix batch format")
    jobs = []
    for raw_job in _array(obj["jobs"], MAX_JOBS, "mix batch jobs"):
        job = _object(raw_job, {"name", "recipe"}, {"settings", "expected_sha256"}, "mix batch job")
        settings = ExportSettings(**_object(job.get("settings", {}), set(),
                    {"bits", "headroom_db", "allow_clipping", "dither_seed"}, "mix batch export settings"))
        jobs.append(MixJob(job["name"], parse_recipe(_json(job["recipe"])), settings, job.get("expected_sha256")))
    result = MixBatchPlan(obj["bundle_sha256"], tuple(jobs))
    result.encode()
    return result


def parse_mix_batch(data: bytes) -> MixBatchPlan:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_PLAN_BYTES:
        raise AudioLimitError("mix batch plan exceeds byte budget")
    return _parse_plan(_decode(data))


@dataclass(frozen=True, slots=True)
class JobEstimate:
    name: str
    processing_frames: int
    output_frames: int
    warmup_frames: int
    output_samples: int
    work_units: int
    estimated_bytes: int


@dataclass(frozen=True, slots=True)
class MixBatchEstimate:
    plan_sha256: str
    sample_rate: int
    channels: int
    jobs: tuple[JobEstimate, ...]
    work_units: int
    output_samples: int
    estimated_bytes: int

    def as_dict(self):
        return {**asdict(self), "protocol": "sonumio-mix-batch-estimate-v1",
                "all_jobs_preflight_passed": True, "render_verified": False}


def estimate_mix_batch(bundle: VerifiedSampleBundle, plan: MixBatchPlan) -> MixBatchEstimate:
    if type(bundle) is not VerifiedSampleBundle or type(plan) is not MixBatchPlan:
        raise SequenceError("expected verified source and mix batch plan")
    if bundle.archive_sha256 != plan.bundle_sha256:
        raise AudioIntegrityError("mix batch source digest mismatch")
    project = bundle.project
    project.inspect(bundle.sources)
    plan_bytes = len(plan.encode())
    samples = work = 0
    # Include the duplicated outer plan, each complete recipe in the inner
    # manifest, bounded record overhead and both ZIP directory structures.
    estimated = plan_bytes + 32768
    rows = []
    for job in plan.jobs:
        info = preflight_mix_archive(bundle, job.recipe, job.settings)
        region = job.recipe.options.region
        count = region.frames * project.channels * info["stream_count"]
        unit = info["budget"]["work_units"]
        # Include repeated source playback prefix even if the graph is cheap.
        unit += region.stop * project.channels * len(project.tracks)
        payload = region.frames * project.channels * (job.settings.bits // 8)
        size = (44 + payload + (payload & 1)) * info["stream_count"] + len(job.recipe.encode()) + 32768
        samples += count
        work += unit
        estimated += size
        if work > MAX_BATCH_WORK:
            raise AudioLimitError("mix batch exceeds aggregate causal processing budget")
        if samples > MAX_BATCH_SAMPLES or estimated > MAX_BATCH_BYTES:
            raise AudioLimitError("mix batch exceeds aggregate output budget")
        rows.append(JobEstimate(job.name, region.stop, region.frames, region.start, count, unit, size))
    return MixBatchEstimate(plan.sha256, project.sample_rate, project.channels, tuple(rows), work, samples, estimated)


@dataclass(frozen=True, slots=True)
class MixBatchManifest:
    plan: MixBatchPlan
    project_sha256: str
    sample_rate: int
    channels: int
    records: tuple[JobRecord, ...]

    def __post_init__(self):
        if type(self.plan) is not MixBatchPlan:
            raise SequenceError("expected mix batch plan")
        _sha(self.project_sha256)
        check_rate(self.sample_rate)
        _integer(self.channels, "mix batch channels", 1, 2)
        if (type(self.records) is not tuple or len(self.records) != len(self.plan.jobs)
                or any(type(record) is not JobRecord for record in self.records)):
            raise SequenceError("mix batch record count differs from plan")
        for index, (job, record) in enumerate(zip(self.plan.jobs, self.records)):
            if (record.path != _job_path(index) or record.name != job.name
                    or record.frames != job.recipe.options.region.frames
                    or record.wav_members != 1 + len(job.recipe.options.retain_nodes)):
                raise SequenceError("mix batch record disagrees with planned output")
            if job.expected_sha256 is not None and job.expected_sha256 != record.sha256:
                raise AudioIntegrityError("mix batch record differs from expected job digest")
        if sum(r.bytes_written for r in self.records) > MAX_BATCH_BYTES:
            raise AudioLimitError("mix batch records exceed byte budget")
        if sum(r.frames * self.channels * r.wav_members for r in self.records) > MAX_BATCH_SAMPLES:
            raise AudioLimitError("mix batch records exceed sample budget")

    def as_dict(self):
        return {"format": ARCHIVE_FORMAT, "plan": self.plan.as_dict(), "plan_sha256": self.plan.sha256,
                "project_sha256": self.project_sha256, "sample_rate": self.sample_rate,
                "channels": self.channels, "records": [asdict(r) for r in self.records]}


def _parse_manifest(data: bytes) -> MixBatchManifest:
    if not 1 <= len(data) <= MAX_MANIFEST_BYTES:
        raise AudioLimitError("mix batch manifest exceeds byte budget")
    obj = _object(_decode(data), {"format", "plan", "plan_sha256", "project_sha256", "sample_rate", "channels", "records"},
                  set(), "mix batch manifest")
    if obj["format"] != ARCHIVE_FORMAT:
        raise SequenceError("unsupported mix batch archive format")
    plan = _parse_plan(obj["plan"])
    if plan.sha256 != obj["plan_sha256"]:
        raise AudioIntegrityError("mix batch plan digest mismatch")
    records = tuple(JobRecord(**_object(raw, {"name", "path", "sha256", "bytes_written", "frames", "wav_members"},
                                        set(), "mix job record")) for raw in _array(obj["records"], MAX_JOBS, "mix job records"))
    return MixBatchManifest(plan, obj["project_sha256"], obj["sample_rate"], obj["channels"], records)


def create_mix_batch(bundle: VerifiedSampleBundle, plan: MixBatchPlan) -> bytes:
    estimate = estimate_mix_batch(bundle, plan)
    records = []
    output = BytesIO()
    with zipfile.ZipFile(output, "w", allowZip64=False) as archive:
        for index, job in enumerate(plan.jobs):
            data = create_mix_archive(bundle, job.recipe, job.settings)
            verified = verify_mix_archive(data, expected_sha256=job.expected_sha256)
            if output.tell() + len(data) > MAX_BATCH_BYTES:
                raise AudioLimitError("actual mix batch output exceeds budget")
            record = JobRecord(job.name, _job_path(index), verified.sha256, len(data),
                               job.recipe.options.region.frames, len(verified.manifest.records))
            archive.writestr(_member(record.path), data)
            records.append(record)
            del data
        manifest = MixBatchManifest(plan, sha256(encode_project(bundle.project)).hexdigest(),
                                    estimate.sample_rate, estimate.channels, tuple(records))
        encoded = _json(manifest.as_dict())
        if len(encoded) > MAX_MANIFEST_BYTES:
            raise AudioLimitError("mix batch manifest exceeds byte budget")
        archive.writestr(_member(MANIFEST), encoded)
    if output.tell() > MAX_BATCH_BYTES:
        raise AudioLimitError("final mix batch archive exceeds byte budget")
    return output.getvalue()


@dataclass(frozen=True, slots=True)
class VerifiedMixBatch:
    manifest: MixBatchManifest
    sha256: str
    bytes_written: int
    replay_verified: bool

    def summary(self):
        return {"protocol": "sonumio-mix-batch-verification-v1", "manifest": self.manifest.as_dict(),
                "sha256": self.sha256, "bytes_written": self.bytes_written, "all_wav_checksums_verified": True,
                "all_jobs_replay_verified": self.replay_verified, "rights_verified": False}


def verify_mix_batch(data: bytes, *, expected_sha256: str | None = None,
                     replay_bundle: VerifiedSampleBundle | None = None) -> VerifiedMixBatch:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_BATCH_BYTES:
        raise AudioLimitError("mix batch archive exceeds byte budget")
    digest = sha256(data).hexdigest()
    if expected_sha256 is not None:
        _sha(expected_sha256)
        if digest != expected_sha256:
            raise AudioIntegrityError("mix batch archive digest mismatch")
    try:
        with zipfile.ZipFile(BytesIO(data), "r", allowZip64=False) as archive:
            entries = _checked_zip_members(archive, kind="mix batch", index_name=MANIFEST, min_members=2,
                        max_members=MAX_JOBS + 1, max_index_bytes=MAX_MANIFEST_BYTES, max_payload_bytes=MAX_BATCH_BYTES)
            _validate_container(data, archive)
            raw = _read_member(archive, entries[MANIFEST], entries[MANIFEST].file_size)
            manifest = _parse_manifest(raw)
            if raw != _json(manifest.as_dict()) or set(entries) != {MANIFEST, *(r.path for r in manifest.records)}:
                raise AudioFormatError("noncanonical mix batch manifest or unexpected members")
            if replay_bundle is not None:
                estimate_mix_batch(replay_bundle, manifest.plan)
                if sha256(encode_project(replay_bundle.project)).hexdigest() != manifest.project_sha256:
                    raise AudioIntegrityError("mix batch replay project digest mismatch")
            for job, record in zip(manifest.plan.jobs, manifest.records):
                nested = _read_member(archive, entries[record.path], record.bytes_written)
                checked = verify_mix_archive(nested, expected_sha256=record.sha256, replay_bundle=replay_bundle)
                inner = checked.manifest
                if (inner.recipe != job.recipe or inner.settings != job.settings
                        or inner.project_sha256 != manifest.project_sha256 or inner.sample_rate != manifest.sample_rate
                        or inner.channels != manifest.channels or len(inner.records) != record.wav_members):
                    raise AudioIntegrityError("nested mix does not match outer batch job")
                del nested
    except (zipfile.BadZipFile, zipfile.LargeZipFile, NotImplementedError, EOFError, RuntimeError) as exc:
        raise AudioFormatError("invalid mix batch ZIP") from exc
    return VerifiedMixBatch(manifest, digest, len(data), replay_bundle is not None)


def publish_mix_batch(path: str | Path, bundle: VerifiedSampleBundle, plan: MixBatchPlan, *,
                      expected_sha256: str | None = None, overwrite: bool = False) -> VerifiedMixBatch:
    data = create_mix_batch(bundle, plan)
    checked = verify_mix_batch(data, expected_sha256=expected_sha256)
    _atomic_publish(Path(path), data, suffix=".zip", overwrite=overwrite)
    return checked


def select_mix_job(data: bytes, name: str, *, expected_sha256: str | None = None) -> tuple[JobRecord, bytes]:
    _label(name, "mix job name")
    checked = verify_mix_batch(data, expected_sha256=expected_sha256)
    record = next((r for r in checked.manifest.records if r.name == name), None)
    if record is None:
        raise SequenceError("unknown mix batch job")
    with zipfile.ZipFile(BytesIO(data), "r", allowZip64=False) as archive:
        payload = _read_member(archive, archive.getinfo(record.path), record.bytes_written)
    if sha256(payload).hexdigest() != record.sha256:
        raise AudioIntegrityError("selected mix batch job digest mismatch")
    return record, payload


def read_mix_batch(path: str | Path, *, expected_sha256: str | None = None,
                   replay_bundle: VerifiedSampleBundle | None = None) -> VerifiedMixBatch:
    return verify_mix_batch(_read_local_bytes(path, MAX_BATCH_BYTES), expected_sha256=expected_sha256,
                            replay_bundle=replay_bundle)
