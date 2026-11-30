"""Deterministic source-bound PCM and WAV delivery for clip sessions.

A delivery archive contains a canonical manifest, the master, and optional
post-track/pre-master stems. Lossless PCM retains overrange samples. WAV
encoding has explicit bit depth, headroom, clipping and seeded dither.
Checksums establish integrity, not ownership or perceptual quality.
"""
from __future__ import annotations

from dataclasses import asdict,dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
import zipfile

import numpy as np

from .contracts import check_rate,make_buffer
from .dither import QuantizationSettings
from .errors import AudioContractError,AudioFormatError,AudioIntegrityError,AudioLimitError
from .sample_asset_identity import _decode,_json,_sha
from .sample_archive_transport import (
    _atomic_publish,_checked_zip_members,_member,_read_local_bytes,_read_member,_validate_container,
)
from .sample_clip_io import VerifiedClipBundle,session_sha256
from .sample_clip_model import ClipRegion,MAX_CLIP_TRACKS,MAX_CLIP_OUTPUT_BYTES
from .sample_clip_render import ClipRenderOptions,inspect_clip_render
from .sample_sequence import SequenceError,_integer,_label,_number
from .sample_sequence_io import _array,_object
from .waveio import encode_wav_bytes,inspect_wav_bytes

FORMAT="sonumio-clip-delivery-v1"
INDEX="delivery.json"
MAX_INDEX=256*1024
MAX_DELIVERY_BYTES=MAX_CLIP_OUTPUT_BYTES+MAX_INDEX+128*1024
MAX_F32=float(np.finfo(np.float32).max)


@dataclass(frozen=True,slots=True)
class DeliverySettings:
    encoding:str="f32le"
    bits:int=24
    headroom_db:float=0.
    allow_clipping:bool=False
    dither_seed:int|None=None

    def __post_init__(self):
        if self.encoding not in ("f32le","wav"):
            raise SequenceError("unknown delivery encoding")
        if type(self.allow_clipping) is not bool:
            raise SequenceError("allow_clipping must be Boolean")
        QuantizationSettings(bits=self.bits,headroom_db=self.headroom_db,
            dither=self.dither_seed is not None,seed=self.dither_seed)
        if self.encoding=="f32le" and (self.bits!=24 or self.headroom_db!=0
                or self.allow_clipping or self.dither_seed is not None):
            raise SequenceError("lossless delivery does not accept integer encoding controls")

    def quantization(self,index):
        _integer(index,"delivery stream",0,MAX_CLIP_TRACKS)
        seed=None
        if self.dither_seed is not None:
            seed=int.from_bytes(sha256(f"clip-delivery-v1:{self.dither_seed}:{index}".encode()).digest()[:4],"big")
        return QuantizationSettings(bits=self.bits,headroom_db=self.headroom_db,
                                    dither=seed is not None,seed=seed)

    def payload_size(self,frames,channels):
        if self.encoding=="f32le":
            return frames*channels*4
        size=frames*channels*(self.bits//8)
        return 44+size+(size&1)


@dataclass(frozen=True,slots=True)
class DeliveryPlan:
    archive_sha256:str
    region:ClipRegion
    tracks:tuple[str,...]=()
    solo_tracks:tuple[str,...]=()
    settings:DeliverySettings=DeliverySettings()

    def __post_init__(self):
        _sha(self.archive_sha256)
        ClipRenderOptions(self.region,retain_tracks=self.tracks,solo_tracks=self.solo_tracks)
        for names in (self.tracks,self.solo_tracks):
            for name in names:
                _label(name,"delivery track")
            if names!=tuple(sorted(names)):
                raise SequenceError("delivery track selections must be ordered")
        if type(self.settings) is not DeliverySettings:
            raise SequenceError("expected delivery settings")

    @property
    def sha256(self):
        return sha256(_json({"protocol":"sonumio-clip-delivery-plan-v1",**asdict(self)})).hexdigest()


def parse_plan(raw):
    obj=_object(raw,{"archive_sha256","region"},{"tracks","solo_tracks","settings"},"clip delivery plan")
    region=ClipRegion(**_object(obj["region"],{"start","stop"},set(),"delivery region"))
    tracks=tuple(_array(obj.get("tracks",[]),MAX_CLIP_TRACKS,"delivery tracks"))
    solo=tuple(_array(obj.get("solo_tracks",[]),MAX_CLIP_TRACKS,"delivery solo tracks"))
    settings=DeliverySettings(**_object(obj.get("settings",{}),set(),set(DeliverySettings.__dataclass_fields__),"delivery settings"))
    return DeliveryPlan(obj["archive_sha256"],region,tracks,solo,settings)


def preflight_delivery(bundle,plan,*,block_frames=4096):
    if type(bundle) is not VerifiedClipBundle or type(plan) is not DeliveryPlan:
        raise SequenceError("expected verified bundle and delivery plan")
    if bundle.archive_sha256!=plan.archive_sha256:
        raise AudioIntegrityError("delivery source digest mismatch")
    options=ClipRenderOptions(plan.region,block_frames,plan.tracks,plan.solo_tracks)
    budget=inspect_clip_render(bundle.session,options)
    if budget.materialized_bytes>MAX_CLIP_OUTPUT_BYTES:
        raise AudioLimitError("delivery materialized PCM exceeds budget")
    size=plan.settings.payload_size(plan.region.frames,bundle.session.channels)*(1+len(plan.tracks))
    if size>MAX_DELIVERY_BYTES-MAX_INDEX:
        raise AudioLimitError("delivery payload exceeds budget")
    return {"budget":asdict(budget),"payload_bytes":size,"streams":1+len(plan.tracks)}


def _path(index,settings):
    return ("master" if index==0 else f"stems/{index:03d}")+"."+settings.encoding


@dataclass(frozen=True,slots=True)
class DeliveryRecord:
    track:str|None
    path:str
    sha256:str
    bytes_written:int
    peak:float
    overrange_samples:int

    def __post_init__(self):
        if self.track is not None:
            _label(self.track,"delivery stream")
        if type(self.path) is not str:
            raise SequenceError("invalid delivery member path")
        _sha(self.sha256)
        _integer(self.bytes_written,"delivery member bytes",1,MAX_DELIVERY_BYTES)
        _number(self.peak,"delivery sample peak",0,MAX_F32)
        _integer(self.overrange_samples,"delivery overrange samples",0,MAX_CLIP_OUTPUT_BYTES//4)


@dataclass(frozen=True,slots=True)
class DeliveryManifest:
    plan:DeliveryPlan
    session_sha256:str
    sample_rate:int
    channels:int
    records:tuple[DeliveryRecord,...]

    def __post_init__(self):
        if type(self.plan) is not DeliveryPlan:
            raise SequenceError("expected delivery plan")
        _sha(self.session_sha256)
        check_rate(self.sample_rate)
        _integer(self.channels,"delivery channels",1,2)
        names=(None,*self.plan.tracks)
        if (type(self.records) is not tuple or len(self.records)!=len(names)
                or any(type(r) is not DeliveryRecord for r in self.records)
                or tuple(r.track for r in self.records)!=names):
            raise SequenceError("delivery stream records disagree with plan")
        samples=self.channels*self.plan.region.frames
        if samples*4*len(names)>MAX_CLIP_OUTPUT_BYTES:
            raise AudioLimitError("delivery PCM geometry exceeds budget")
        size=self.plan.settings.payload_size(self.plan.region.frames,self.channels)
        for i,record in enumerate(self.records):
            if record.path!=_path(i,self.plan.settings) or record.bytes_written!=size:
                raise SequenceError("delivery record geometry mismatch")
            if record.overrange_samples>samples:
                raise SequenceError("overrange count exceeds sample count")
            if (self.plan.settings.encoding=="wav" and not self.plan.settings.allow_clipping
                    and record.peak*10**(self.plan.settings.headroom_db/20)>1):
                raise AudioContractError("delivery peak exceeds integer PCM range")

    def encode(self):
        data=_json({"format":FORMAT,**asdict(self)})
        if len(data)>MAX_INDEX:
            raise AudioLimitError("delivery index exceeds budget")
        return data


def parse_manifest(data):
    if type(data) is not bytes or not 1<=len(data)<=MAX_INDEX:
        raise AudioLimitError("invalid delivery manifest size")
    obj=_object(_decode(data),{"format","plan","session_sha256","sample_rate","channels","records"},set(),"delivery manifest")
    if obj["format"]!=FORMAT:
        raise SequenceError("unsupported clip delivery format")
    fields=set(DeliveryRecord.__dataclass_fields__)
    records=tuple(DeliveryRecord(**_object(r,fields,set(),"delivery record"))
                  for r in _array(obj["records"],MAX_CLIP_TRACKS+1,"delivery records"))
    return DeliveryManifest(parse_plan(obj["plan"]),obj["session_sha256"],
                            obj["sample_rate"],obj["channels"],records)


def _render(bundle,plan,block_frames):
    preflight_delivery(bundle,plan,block_frames=block_frames)
    options=ClipRenderOptions(plan.region,block_frames,plan.tracks,plan.solo_tracks)
    return bundle.prepare(options).render()


def create_delivery(bundle,plan,*,block_frames=4096):
    result=_render(bundle,plan,block_frames)
    records=[]
    payloads={}
    settings=plan.settings
    for index,name in enumerate((None,*plan.tracks)):
        audio=result.audio if name is None else result.tracks[name]
        peak=float(np.max(np.abs(audio.samples.astype(np.float64))))
        overrange=int(np.count_nonzero(np.abs(audio.samples)>1))
        if settings.encoding=="f32le":
            content=audio.samples.astype("<f4",copy=False).tobytes(order="C")
        else:
            if peak*10**(settings.headroom_db/20)>1 and not settings.allow_clipping:
                raise AudioContractError("delivery peak exceeds integer PCM range")
            content=encode_wav_bytes(audio,settings=settings.quantization(index))
        path=_path(index,settings)
        records.append(DeliveryRecord(name,path,sha256(content).hexdigest(),len(content),peak,overrange))
        payloads[path]=content
    manifest=DeliveryManifest(plan,session_sha256(bundle.session),bundle.session.sample_rate,
                              bundle.session.channels,tuple(records))
    out=BytesIO()
    with zipfile.ZipFile(out,"w",allowZip64=False) as archive:
        archive.writestr(_member(INDEX),manifest.encode())
        for record in records:
            archive.writestr(_member(record.path),payloads[record.path])
    if out.tell()>MAX_DELIVERY_BYTES:
        raise AudioLimitError("delivery archive exceeds byte budget")
    return out.getvalue()


@dataclass(frozen=True,slots=True)
class VerifiedDelivery:
    manifest:DeliveryManifest
    archive_sha256:str
    archive_bytes:int
    replay_verified:bool=False

    def summary(self):
        return {"protocol":FORMAT,"archive_sha256":self.archive_sha256,"archive_bytes":self.archive_bytes,
                "plan_sha256":self.manifest.plan.sha256,
                "session_sha256":self.manifest.session_sha256,
                "sample_rate":self.manifest.sample_rate,"channels":self.manifest.channels,
                "frames":self.manifest.plan.region.frames,
                "records":[asdict(r) for r in self.manifest.records],
                "member_digests_verified":True,"replay_verified":self.replay_verified,
                "source_rights_verified":False,"model_inference":False}


def _verify_payload(manifest,record,raw):
    if sha256(raw).hexdigest()!=record.sha256:
        raise AudioIntegrityError("delivery member digest mismatch")
    frames=manifest.plan.region.frames
    channels=manifest.channels
    settings=manifest.plan.settings
    if settings.encoding=="f32le":
        pcm=np.frombuffer(raw,dtype="<f4")
        if pcm.size!=frames*channels or not np.isfinite(pcm).all():
            raise AudioFormatError("invalid lossless delivery PCM")
        peak=float(np.max(np.abs(pcm.astype(np.float64))))
        count=int(np.count_nonzero(np.abs(pcm)>1))
        if (peak,count)!=(record.peak,record.overrange_samples):
            raise AudioIntegrityError("delivery PCM metrics mismatch")
    else:
        info,_=inspect_wav_bytes(raw)
        if (info.sample_rate,info.channels,info.frames,info.bits_per_sample)!=(
                manifest.sample_rate,channels,frames,settings.bits):
            raise AudioIntegrityError("delivery WAV geometry mismatch")


def verify_delivery(data,*,expected_sha256=None,replay_bundle=None,block_frames=4096):
    if type(data) is not bytes or not 1<=len(data)<=MAX_DELIVERY_BYTES:
        raise AudioLimitError("invalid delivery archive size")
    digest=sha256(data).hexdigest()
    if expected_sha256 is not None:
        _sha(expected_sha256)
        if digest!=expected_sha256:
            raise AudioIntegrityError("delivery archive digest mismatch")
    try:
        with zipfile.ZipFile(BytesIO(data),"r",allowZip64=False) as archive:
            members=_checked_zip_members(archive,kind="clip delivery",index_name=INDEX,
                min_members=2,max_members=MAX_CLIP_TRACKS+2,max_index_bytes=MAX_INDEX,
                max_payload_bytes=MAX_DELIVERY_BYTES)
            _validate_container(data,archive)
            payload=_read_member(archive,members[INDEX],members[INDEX].file_size)
            manifest=parse_manifest(payload)
            if manifest.encode()!=payload:
                raise AudioFormatError("noncanonical delivery manifest")
            if set(members)!={INDEX,*(r.path for r in manifest.records)}:
                raise AudioFormatError("unknown or missing delivery member")
            for record in manifest.records:
                _verify_payload(manifest,record,_read_member(archive,members[record.path],record.bytes_written))
    except (zipfile.BadZipFile,zipfile.LargeZipFile,EOFError,NotImplementedError,RuntimeError) as exc:
        raise AudioFormatError("invalid clip delivery archive") from exc
    replay=False
    if replay_bundle is not None:
        if type(replay_bundle) is not VerifiedClipBundle:
            raise SequenceError("expected verified replay bundle")
        if (replay_bundle.archive_sha256!=manifest.plan.archive_sha256 or
                session_sha256(replay_bundle.session)!=manifest.session_sha256):
            raise AudioIntegrityError("delivery replay source mismatch")
        if create_delivery(replay_bundle,manifest.plan,block_frames=block_frames)!=data:
            raise AudioIntegrityError("delivery replay bytes mismatch")
        replay=True
    return VerifiedDelivery(manifest,digest,len(data),replay)


def read_delivery(path,**kwargs):
    return verify_delivery(_read_local_bytes(path,MAX_DELIVERY_BYTES),**kwargs)


def publish_delivery(path,bundle,plan,*,expected_sha256=None,overwrite=False,block_frames=4096):
    data=create_delivery(bundle,plan,block_frames=block_frames)
    verified=verify_delivery(data,expected_sha256=expected_sha256)
    _atomic_publish(Path(path),data,suffix=".zip",overwrite=overwrite)
    return verified


def select_delivery(data,track=None,*,expected_sha256=None):
    verified=verify_delivery(data,expected_sha256=expected_sha256)
    record=next((r for r in verified.manifest.records if r.track==track),None)
    if record is None:
        raise SequenceError("unknown delivery stream")
    with zipfile.ZipFile(BytesIO(data),"r",allowZip64=False) as archive:
        raw=_read_member(archive,archive.getinfo(record.path),record.bytes_written)
    return record,raw


def extract_delivery(path,data,track=None,*,expected_sha256=None,expected_output_sha256=None,overwrite=False):
    record,raw=select_delivery(data,track,expected_sha256=expected_sha256)
    if expected_output_sha256 is not None:
        _sha(expected_output_sha256)
        if record.sha256!=expected_output_sha256:
            raise AudioIntegrityError("selected delivery stream digest mismatch")
    suffix=Path(record.path).suffix
    _atomic_publish(Path(path),raw,suffix=suffix,overwrite=overwrite)
    return record
