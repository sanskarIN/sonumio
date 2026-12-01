"""Bounded all-or-nothing batch rendering of clip delivery archives."""
from __future__ import annotations

from dataclasses import asdict,dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import zipfile

from .errors import AudioContractError,AudioFormatError,AudioIntegrityError,AudioLimitError
from .sample_asset_identity import _decode,_json,_sha
from .sample_archive_transport import (
    _atomic_publish,_checked_zip_members,_member,_read_local_bytes,_read_member,_validate_container,
)
from .sample_clip_delivery import (
    DeliveryPlan,MAX_DELIVERY_BYTES,create_delivery,parse_plan,preflight_delivery,verify_delivery,
)
from .sample_clip_io import VerifiedClipBundle
from .sample_clip_model import MAX_CLIP_WORK
from .sample_clip_quality import ClipQualityPolicy,inspect_clip_quality
from .sample_clip_render import ClipRenderOptions,inspect_clip_render
from .sample_sequence import SequenceError,_integer,_label
from .sample_sequence_io import _array,_object

FORMAT="sonumio-clip-delivery-batch-v1"
INDEX="batch.json"
MAX_JOBS=24
MAX_INDEX=512*1024
MAX_BATCH=64*1024*1024


@dataclass(frozen=True,slots=True)
class DeliveryJob:
    name:str
    plan:DeliveryPlan

    def __post_init__(self):
        _label(self.name,"delivery job")
        if type(self.plan) is not DeliveryPlan:
            raise SequenceError("expected delivery plan")


@dataclass(frozen=True,slots=True)
class BatchPlan:
    archive_sha256:str
    jobs:tuple[DeliveryJob,...]

    def __post_init__(self):
        _sha(self.archive_sha256)
        if (type(self.jobs) is not tuple or not 1<=len(self.jobs)<=MAX_JOBS
                or any(type(j) is not DeliveryJob for j in self.jobs)
                or len({j.name for j in self.jobs})!=len(self.jobs)):
            raise SequenceError("invalid delivery job table")
        if any(j.plan.archive_sha256!=self.archive_sha256 for j in self.jobs):
            raise AudioIntegrityError("batch job source digest mismatch")

    @property
    def sha256(self):
        return sha256(_json({"protocol":"sonumio-clip-delivery-batch-plan-v1",**asdict(self)})).hexdigest()


def parse_batch_plan(raw):
    raw=_object(raw,{"archive_sha256","jobs"},set(),"delivery batch plan")
    jobs=[]
    for row in _array(raw["jobs"],MAX_JOBS,"delivery jobs"):
        row=_object(row,{"name","plan"},set(),"delivery job")
        jobs.append(DeliveryJob(row["name"],parse_plan(row["plan"])))
    return BatchPlan(raw["archive_sha256"],tuple(jobs))


def estimate_batch(bundle,plan,*,block_frames=4096):
    if type(bundle) is not VerifiedClipBundle or type(plan) is not BatchPlan:
        raise SequenceError("expected verified bundle and batch plan")
    if bundle.archive_sha256!=plan.archive_sha256:
        raise AudioIntegrityError("batch source digest mismatch")
    rows=[]
    work=payload=0
    for job in plan.jobs:
        estimate=preflight_delivery(bundle,job.plan,block_frames=block_frames)
        rows.append({"name":job.name,**estimate})
        work+=estimate["budget"]["work_units"]
        # Include each nested archive index and headers, not just PCM.
        payload+=estimate["payload_bytes"]+384*1024
    if work>MAX_CLIP_WORK:
        raise AudioLimitError("batch exceeds combined render work budget")
    if payload+MAX_INDEX>MAX_BATCH:
        raise AudioLimitError("batch exceeds combined delivery byte budget")
    return {"jobs":rows,"work_units":work,"estimated_archive_bytes":payload+MAX_INDEX}


def _path(index):
    return f"jobs/{index:03d}.zip"


@dataclass(frozen=True,slots=True)
class JobRecord:
    name:str
    path:str
    sha256:str
    bytes_written:int

    def __post_init__(self):
        _label(self.name,"delivery job")
        _sha(self.sha256)
        _integer(self.bytes_written,"delivery archive bytes",1,MAX_DELIVERY_BYTES)
        if type(self.path) is not str:
            raise SequenceError("invalid delivery job path")


@dataclass(frozen=True,slots=True)
class BatchManifest:
    plan:BatchPlan
    records:tuple[JobRecord,...]

    def __post_init__(self):
        if type(self.plan) is not BatchPlan or type(self.records) is not tuple:
            raise SequenceError("invalid batch manifest")
        if (len(self.records)!=len(self.plan.jobs) or any(type(r) is not JobRecord for r in self.records)
                or tuple(r.name for r in self.records)!=tuple(j.name for j in self.plan.jobs)):
            raise SequenceError("batch records disagree with plan")
        for i,record in enumerate(self.records):
            if record.path!=_path(i):
                raise SequenceError("noncanonical delivery job path")
        if sum(r.bytes_written for r in self.records)>MAX_BATCH-MAX_INDEX:
            raise AudioLimitError("batch payload exceeds byte budget")

    def encode(self):
        raw=_json({"format":FORMAT,**asdict(self)})
        if len(raw)>MAX_INDEX:
            raise AudioLimitError("batch index exceeds budget")
        return raw


def _parse_manifest(data):
    obj=_object(_decode(data),{"format","plan","records"},set(),"delivery batch manifest")
    if obj["format"]!=FORMAT:
        raise SequenceError("unsupported delivery batch format")
    fields=set(JobRecord.__dataclass_fields__)
    records=tuple(JobRecord(**_object(r,fields,set(),"delivery job receipt"))
                  for r in _array(obj["records"],MAX_JOBS,"delivery job receipts"))
    return BatchManifest(parse_batch_plan(obj["plan"]),records)


def create_batch(bundle,plan,*,block_frames=4096):
    estimate_batch(bundle,plan,block_frames=block_frames)
    records=[]
    payloads=[]
    for i,job in enumerate(plan.jobs):
        raw=create_delivery(bundle,job.plan,block_frames=block_frames)
        records.append(JobRecord(job.name,_path(i),sha256(raw).hexdigest(),len(raw)))
        payloads.append(raw)
    manifest=BatchManifest(plan,tuple(records))
    out=BytesIO()
    with zipfile.ZipFile(out,"w",allowZip64=False) as archive:
        archive.writestr(_member(INDEX),manifest.encode())
        for record,raw in zip(records,payloads):
            archive.writestr(_member(record.path),raw)
    if out.tell()>MAX_BATCH:
        raise AudioLimitError("batch archive exceeds byte budget")
    return out.getvalue()


@dataclass(frozen=True,slots=True)
class VerifiedBatch:
    manifest:BatchManifest
    archive_sha256:str
    archive_bytes:int
    replay_verified:bool

    def summary(self):
        return {"protocol":FORMAT,"archive_sha256":self.archive_sha256,"archive_bytes":self.archive_bytes,
                "plan_sha256":self.manifest.plan.sha256,"records":[asdict(r) for r in self.manifest.records],
                "nested_deliveries_verified":True,"replay_verified":self.replay_verified}


def verify_batch(data,*,expected_sha256=None,replay_bundle=None,block_frames=4096):
    if type(data) is not bytes or not 1<=len(data)<=MAX_BATCH:
        raise AudioLimitError("invalid delivery batch size")
    digest=sha256(data).hexdigest()
    if expected_sha256 is not None:
        _sha(expected_sha256)
        if digest!=expected_sha256:
            raise AudioIntegrityError("batch archive digest mismatch")
    try:
        with zipfile.ZipFile(BytesIO(data),"r",allowZip64=False) as archive:
            members=_checked_zip_members(archive,kind="clip delivery batch",index_name=INDEX,
                min_members=2,max_members=MAX_JOBS+1,max_index_bytes=MAX_INDEX,max_payload_bytes=MAX_BATCH)
            _validate_container(data,archive)
            index=_read_member(archive,members[INDEX],members[INDEX].file_size)
            manifest=_parse_manifest(index)
            if manifest.encode()!=index:
                raise AudioFormatError("noncanonical batch manifest")
            if set(members)!={INDEX,*(r.path for r in manifest.records)}:
                raise AudioFormatError("missing or unknown batch member")
            if replay_bundle is not None:
                estimate_batch(replay_bundle,manifest.plan,block_frames=block_frames)
            for job,record in zip(manifest.plan.jobs,manifest.records):
                raw=_read_member(archive,members[record.path],record.bytes_written)
                verified=verify_delivery(raw,expected_sha256=record.sha256,
                    replay_bundle=replay_bundle,block_frames=block_frames)
                if verified.manifest.plan!=job.plan:
                    raise AudioIntegrityError("nested delivery plan mismatch")
    except (zipfile.BadZipFile,zipfile.LargeZipFile,EOFError,NotImplementedError,RuntimeError) as exc:
        raise AudioFormatError("invalid clip delivery batch") from exc
    return VerifiedBatch(manifest,digest,len(data),replay_bundle is not None)


def publish_batch(path,bundle,plan,*,expected_sha256=None,overwrite=False,block_frames=4096):
    raw=create_batch(bundle,plan,block_frames=block_frames)
    verified=verify_batch(raw,expected_sha256=expected_sha256)
    _atomic_publish(Path(path),raw,suffix=".zip",overwrite=overwrite)
    return verified


def publish_checked_batch(path,bundle,plan,policies,*,expected_sha256=None,overwrite=False,block_frames=4096):
    """Require exactly one source-bound, region-matched policy per job."""
    estimate=estimate_batch(bundle,plan,block_frames=block_frames)
    if type(policies) is not dict or set(policies)!={j.name for j in plan.jobs}:
        raise SequenceError("batch requires one quality policy per job")
    total=estimate["work_units"]
    for job in plan.jobs:
        policy=policies[job.name]
        if (type(policy) is not ClipQualityPolicy or policy.archive_sha256!=plan.archive_sha256
                or policy.region!=job.plan.region or policy.solo_tracks!=job.plan.solo_tracks):
            raise AudioIntegrityError("batch quality policy does not match job")
        if any(r.node is not None and r.node not in job.plan.tracks for r in policy.rules):
            raise SequenceError("quality policy references non-delivered track")
        options=ClipRenderOptions(policy.region,block_frames,
            tuple(r.node for r in policy.rules if r.node is not None),policy.solo_tracks)
        total+=inspect_clip_render(bundle.session,options).work_units
    if total>MAX_CLIP_WORK:
        raise AudioLimitError("checked batch exceeds combined render work budget")
    for job in plan.jobs:
        if not inspect_clip_quality(bundle,policies[job.name],block_frames=block_frames).passed:
            raise AudioContractError("delivery quality gate failed for "+job.name)
    return publish_batch(path,bundle,plan,expected_sha256=expected_sha256,
                         overwrite=overwrite,block_frames=block_frames)


def read_batch(path,**kwargs):
    return verify_batch(_read_local_bytes(path,MAX_BATCH),**kwargs)


def select_job(data,name,*,expected_sha256=None):
    _label(name,"delivery job")
    verified=verify_batch(data,expected_sha256=expected_sha256)
    record=next((r for r in verified.manifest.records if r.name==name),None)
    if record is None:
        raise SequenceError("unknown batch delivery job")
    with zipfile.ZipFile(BytesIO(data),"r",allowZip64=False) as archive:
        return record,_read_member(archive,archive.getinfo(record.path),record.bytes_written)
