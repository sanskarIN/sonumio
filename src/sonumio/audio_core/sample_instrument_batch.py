"""Source-bound, all-or-nothing delivery of multiple instrument regions.

Preflight includes every render, even when output settings differ only in
quantization. No files are extracted or published before all jobs verify.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import zipfile

from .errors import AudioFormatError, AudioIntegrityError, AudioLimitError
from .sample_instrument_archive import (
    MAX_ARCHIVE_BYTES, MAX_INDEX_BYTES, InstrumentArchiveOptions,
    create_instrument_render_archive, parse_archive_options, verify_instrument_render_archive,
)
from .sample_instrument_bundle import VerifiedInstrumentBundle
from .sample_sequence import SequenceError, _integer, _label
from .sample_sequence_bundle import (_atomic_publish, _checked_zip_members, _member,
    _read_local_bytes, _read_member, _validate_container)
from .sample_sequence_io import _object, _array
from .sample_sequence_project import _decode, _json, _sha

FORMAT = 'sonumio-instrument-batch-v1'
INDEX_FORMAT = 'sonumio-instrument-batch-index-v1'
INDEX = 'batch.json'
MAX_JOBS = 32
MAX_PLAN_BYTES = 256 * 1024
MAX_BATCH_BYTES = 64 * 1024 * 1024
MAX_BATCH_WORK = 300_000_000
MAX_BATCH_SAMPLES = 12_000_000
MAX_MANIFEST_BYTES = 512 * 1024


@dataclass(frozen=True, slots=True)
class InstrumentBatchJob:
    name: str
    options: InstrumentArchiveOptions
    expected_sha256: str | None = None

    def __post_init__(self):
        _label(self.name, 'instrument batch job')
        if type(self.options) is not InstrumentArchiveOptions:
            raise SequenceError('expected instrument archive options')
        if self.expected_sha256 is not None:
            _sha(self.expected_sha256)


@dataclass(frozen=True, slots=True)
class InstrumentBatchPlan:
    source_sha256: str
    jobs: tuple[InstrumentBatchJob, ...]

    def __post_init__(self):
        _sha(self.source_sha256)
        if (type(self.jobs) is not tuple or not 1 <= len(self.jobs) <= MAX_JOBS
                or any(type(j) is not InstrumentBatchJob for j in self.jobs)):
            raise SequenceError('invalid instrument batch jobs')
        if len({j.name for j in self.jobs}) != len(self.jobs):
            raise SequenceError('duplicate instrument batch job name')

    def as_dict(self):
        return {'format': FORMAT, 'source_sha256': self.source_sha256,
                'jobs': [asdict(j) for j in self.jobs]}

    def encode(self):
        raw = _json(self.as_dict())
        if len(raw) > MAX_PLAN_BYTES:
            raise AudioLimitError('instrument batch plan exceeds byte budget')
        return raw

    @property
    def sha256(self):
        return sha256(self.encode()).hexdigest()


def _parse_plan(raw):
    obj = _object(raw, {'format','source_sha256','jobs'}, set(), 'instrument batch plan')
    if obj['format'] != FORMAT:
        raise SequenceError('unsupported instrument batch plan')
    jobs = []
    for value in _array(obj['jobs'], MAX_JOBS, 'instrument batch jobs'):
        row = _object(value, {'name','options'}, {'expected_sha256'}, 'instrument batch job')
        jobs.append(InstrumentBatchJob(row['name'], parse_archive_options(row['options']), row.get('expected_sha256')))
    return InstrumentBatchPlan(obj['source_sha256'], tuple(jobs))


def parse_instrument_batch(data: bytes) -> InstrumentBatchPlan:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_PLAN_BYTES:
        raise AudioLimitError('invalid instrument batch plan byte count')
    result = _parse_plan(_decode(data))
    result.encode()
    return result


@dataclass(frozen=True, slots=True)
class BatchEstimate:
    name: str
    work_units: int
    samples: int
    maximum_bytes: int


def estimate_instrument_batch(bundle: VerifiedInstrumentBundle, plan: InstrumentBatchPlan, *, block_frames=4096):
    if type(bundle) is not VerifiedInstrumentBundle or type(plan) is not InstrumentBatchPlan:
        raise SequenceError('expected verified instrument bundle and batch plan')
    if bundle.archive_sha256 != plan.source_sha256:
        raise AudioIntegrityError('instrument batch source mismatch')
    prepared = bundle.prepare()
    rows = []
    total_bytes = len(plan.encode()) + MAX_MANIFEST_BYTES
    work = samples = 0
    for job in plan.jobs:
        options = job.options
        units = prepared.estimate_work(options.region, block_frames=block_frames, retain_parts=options.parts)
        streams = 1 + len(options.parts)
        count = options.region.frames * prepared.compiled.channels * streams
        # Generous fixed bound for index and central/local ZIP records.
        size = options.payload_bytes(prepared.compiled.channels) * streams + MAX_INDEX_BYTES + 32768
        if size > MAX_ARCHIVE_BYTES:
            raise AudioLimitError('instrument batch job archive exceeds byte budget')
        work += units
        samples += count
        total_bytes += size
        if work > MAX_BATCH_WORK or samples > MAX_BATCH_SAMPLES or total_bytes > MAX_BATCH_BYTES:
            raise AudioLimitError('instrument batch exceeds aggregate work or output budget')
        rows.append(BatchEstimate(job.name, units, count, size))
    return tuple(rows)


def _path(index):
    return f'jobs/{index:03d}.zip'


@dataclass(frozen=True, slots=True)
class InstrumentBatchRecord:
    name: str
    member: str
    sha256: str
    bytes_written: int

    def __post_init__(self):
        _label(self.name, 'instrument batch record name')
        _sha(self.sha256)
        _integer(self.bytes_written, 'instrument batch job bytes', 1, MAX_ARCHIVE_BYTES)
        if type(self.member) is not str:
            raise SequenceError('invalid instrument batch member')


@dataclass(frozen=True, slots=True)
class InstrumentBatchManifest:
    plan: InstrumentBatchPlan
    project_sha256: str
    records: tuple[InstrumentBatchRecord, ...]

    def __post_init__(self):
        _sha(self.project_sha256)
        if type(self.plan) is not InstrumentBatchPlan or type(self.records) is not tuple or len(self.records) != len(self.plan.jobs):
            raise SequenceError('invalid instrument batch manifest')
        for index, (job, record) in enumerate(zip(self.plan.jobs, self.records)):
            if type(record) is not InstrumentBatchRecord or record.name != job.name or record.member != _path(index):
                raise SequenceError('instrument batch record does not match plan')
            if job.expected_sha256 is not None and job.expected_sha256 != record.sha256:
                raise AudioIntegrityError('instrument batch job digest differs from plan')
        if sum(r.bytes_written for r in self.records) > MAX_BATCH_BYTES:
            raise AudioLimitError('instrument batch records exceed byte budget')

    def encode(self):
        raw = _json({'format': INDEX_FORMAT, 'plan': self.plan.as_dict(), 'plan_sha256': self.plan.sha256,
                     'project_sha256': self.project_sha256, 'records': [asdict(r) for r in self.records]})
        if len(raw) > MAX_MANIFEST_BYTES:
            raise AudioLimitError('instrument batch manifest exceeds byte budget')
        return raw


def _parse_manifest(data):
    obj = _object(_decode(data), {'format','plan','plan_sha256','project_sha256','records'}, set(), 'instrument batch manifest')
    if obj['format'] != INDEX_FORMAT:
        raise SequenceError('unsupported instrument batch manifest')
    plan = _parse_plan(obj['plan'])
    if plan.sha256 != obj['plan_sha256']:
        raise AudioIntegrityError('instrument batch plan digest mismatch')
    records = tuple(InstrumentBatchRecord(**_object(r, {'name','member','sha256','bytes_written'}, set(), 'instrument batch record'))
                    for r in _array(obj['records'], MAX_JOBS, 'instrument batch records'))
    return InstrumentBatchManifest(plan, obj['project_sha256'], records)


def create_instrument_batch(bundle, plan, *, block_frames=4096):
    estimate_instrument_batch(bundle, plan, block_frames=block_frames)
    out = BytesIO()
    records = []
    with zipfile.ZipFile(out, 'w', allowZip64=False) as archive:
        for index, job in enumerate(plan.jobs):
            payload = create_instrument_render_archive(bundle, job.options, block_frames=block_frames)
            checked = verify_instrument_render_archive(payload, expected_sha256=job.expected_sha256)
            record = InstrumentBatchRecord(job.name, _path(index), checked.archive_sha256, len(payload))
            if out.tell() + len(payload) + MAX_MANIFEST_BYTES > MAX_BATCH_BYTES:
                raise AudioLimitError('instrument batch actual output exceeds byte budget')
            archive.writestr(_member(record.member), payload)
            records.append(record)
        manifest = InstrumentBatchManifest(plan, bundle.project.sha256, tuple(records))
        archive.writestr(_member(INDEX), manifest.encode())
    if out.tell() > MAX_BATCH_BYTES:
        raise AudioLimitError('instrument batch ZIP exceeds byte budget')
    return out.getvalue()


@dataclass(frozen=True, slots=True)
class VerifiedInstrumentBatch:
    manifest: InstrumentBatchManifest
    sha256: str
    bytes_written: int
    replay_verified: bool

    def summary(self):
        return {'protocol': 'sonumio-instrument-batch-verification-v1', 'sha256': self.sha256,
                'bytes_written': self.bytes_written, 'manifest': _decode(self.manifest.encode()),
                'payloads_verified': True, 'replay_verified': self.replay_verified, 'rights_verified': False}


def verify_instrument_batch(data, *, expected_sha256=None, replay_bundle=None, block_frames=4096):
    if type(data) is not bytes or not 1 <= len(data) <= MAX_BATCH_BYTES:
        raise AudioLimitError('invalid instrument batch byte count')
    digest = sha256(data).hexdigest()
    if expected_sha256 is not None:
        _sha(expected_sha256)
        if digest != expected_sha256:
            raise AudioIntegrityError('instrument batch digest mismatch')
    try:
        with zipfile.ZipFile(BytesIO(data), 'r', allowZip64=False) as archive:
            entries = _checked_zip_members(archive, kind='instrument batch', index_name=INDEX,
                min_members=2, max_members=MAX_JOBS+1, max_index_bytes=MAX_MANIFEST_BYTES,
                max_payload_bytes=MAX_BATCH_BYTES, max_member_bytes=MAX_ARCHIVE_BYTES)
            _validate_container(data, archive)
            raw = _read_member(archive, entries[INDEX], entries[INDEX].file_size)
            manifest = _parse_manifest(raw)
            if raw != manifest.encode() or set(entries) != {INDEX, *(r.member for r in manifest.records)}:
                raise AudioFormatError('noncanonical instrument batch index or unexpected member')
            if replay_bundle is not None:
                estimate_instrument_batch(replay_bundle, manifest.plan, block_frames=block_frames)
                if replay_bundle.project.sha256 != manifest.project_sha256:
                    raise AudioIntegrityError('instrument batch replay project mismatch')
            samples = 0
            geometry = None
            for job, record in zip(manifest.plan.jobs, manifest.records):
                payload = _read_member(archive, entries[record.member], record.bytes_written)
                result = verify_instrument_render_archive(payload, expected_sha256=record.sha256,
                    replay_bundle=replay_bundle, block_frames=block_frames)
                inner = result.manifest
                if (inner.options != job.options or inner.project_sha256 != manifest.project_sha256
                        or inner.source_sha256 != manifest.plan.source_sha256):
                    raise AudioIntegrityError('nested instrument render does not match batch plan')
                clock = inner.sample_rate, inner.channels
                if geometry is not None and geometry != clock:
                    raise AudioIntegrityError('instrument batch geometry mismatch')
                geometry = clock
                samples += inner.options.region.frames * inner.channels * len(inner.records)
                if samples > MAX_BATCH_SAMPLES:
                    raise AudioLimitError('verified instrument batch exceeds sample budget')
    except (zipfile.BadZipFile, zipfile.LargeZipFile, EOFError, RuntimeError, NotImplementedError) as exc:
        raise AudioFormatError('invalid instrument batch ZIP') from exc
    return VerifiedInstrumentBatch(manifest, digest, len(data), replay_bundle is not None)


def publish_instrument_batch(path, bundle, plan, *, expected_sha256=None, overwrite=False, block_frames=4096):
    data = create_instrument_batch(bundle, plan, block_frames=block_frames)
    result = verify_instrument_batch(data, expected_sha256=expected_sha256)
    _atomic_publish(Path(path), data, suffix='.zip', overwrite=overwrite)
    return result


def read_instrument_batch(path, **kwargs):
    return verify_instrument_batch(_read_local_bytes(path, MAX_BATCH_BYTES), **kwargs)


def select_instrument_job(data, name, *, expected_sha256=None):
    _label(name, 'instrument batch job name')
    result = verify_instrument_batch(data, expected_sha256=expected_sha256)
    record = next((r for r in result.manifest.records if r.name == name), None)
    if record is None:
        raise SequenceError('unknown instrument batch job')
    with zipfile.ZipFile(BytesIO(data), 'r', allowZip64=False) as archive:
        payload = _read_member(archive, archive.getinfo(record.member), record.bytes_written)
    return payload, record
