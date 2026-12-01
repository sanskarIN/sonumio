"""Bounded offline audition playlists of source-bound clip regions.

A playlist is an explicit sequence of renders, not a destructive edit of
the underlying project. Each segment selects its own track solo set,
gain and repetition count. Gaps and crossfades are frame-clock operations.
No real-time device access, normalization or implicit resampling occurs.
"""
from __future__ import annotations

from dataclasses import asdict,dataclass
from hashlib import sha256

import numpy as np

from .contracts import AudioBuffer,AudioSpec,AudioLayout,make_buffer
from .errors import AudioIntegrityError,AudioLimitError,AudioContractError
from .sample_asset_identity import _decode,_json,_sha
from .sample_clip_io import VerifiedClipBundle
from .sample_clip_model import ClipRegion,MAX_CLIP_OUTPUT_BYTES,MAX_CLIP_WORK
from .sample_clip_render import ClipRenderOptions,inspect_clip_render
from .sample_sequence import SequenceError,_integer,_label,_number,MAX_FRAMES
from .sample_sequence_io import _array,_object

FORMAT="sonumio-clip-audition-playlist-v1"
MAX_SEGMENTS=64
MAX_REPEATS=16
MAX_EXPANDED=256
MAX_PLAN_BYTES=256*1024


@dataclass(frozen=True,slots=True)
class AuditionSegment:
    name:str
    region:ClipRegion
    repeats:int=1
    gain:float=1.
    solo_tracks:tuple[str,...]=()
    gap_before:int=0
    crossfade:int=0
    fade_shape:str="equal-power"

    def __post_init__(self):
        _label(self.name,"audition segment")
        if type(self.region) is not ClipRegion:
            raise SequenceError("expected audition region")
        _integer(self.repeats,"audition repetition count",1,MAX_REPEATS)
        _number(self.gain,"audition gain",0,4)
        ClipRenderOptions(self.region,solo_tracks=self.solo_tracks)
        _integer(self.gap_before,"audition gap",0,MAX_FRAMES)
        _integer(self.crossfade,"audition crossfade",0,self.region.frames-1)
        if self.gap_before and self.crossfade:
            raise SequenceError("audition gap and crossfade are mutually exclusive")
        if self.crossfade==1:
            raise SequenceError("audition crossfade requires at least two frames")
        if self.fade_shape not in ("linear","equal-power"):
            raise SequenceError("invalid audition fade shape")


@dataclass(frozen=True,slots=True)
class AuditionPlan:
    archive_sha256:str
    segments:tuple[AuditionSegment,...]
    master_gain:float=1.

    def __post_init__(self):
        _sha(self.archive_sha256)
        if (type(self.segments) is not tuple or not 1<=len(self.segments)<=MAX_SEGMENTS
                or any(type(s) is not AuditionSegment for s in self.segments)
                or len({s.name for s in self.segments})!=len(self.segments)):
            raise SequenceError("invalid audition segment table")
        if sum(s.repeats for s in self.segments)>MAX_EXPANDED:
            raise AudioLimitError("audition repetition budget exceeded")
        _number(self.master_gain,"audition master gain",0,4)

    def encode(self):
        raw=_json({"format":FORMAT,**asdict(self)})
        if len(raw)>MAX_PLAN_BYTES:
            raise AudioLimitError("audition plan exceeds byte budget")
        return raw

    @property
    def sha256(self):
        return sha256(self.encode()).hexdigest()


def parse_audition_plan(data):
    if type(data) is not bytes or not 1<=len(data)<=MAX_PLAN_BYTES:
        raise SequenceError("invalid audition plan size")
    raw=_object(_decode(data),{"format","archive_sha256","segments"},{"master_gain"},"audition plan")
    if raw["format"]!=FORMAT:
        raise SequenceError("unsupported audition format")
    segments=[]
    for item in _array(raw["segments"],MAX_SEGMENTS,"audition segments"):
        row=dict(_object(item,{"name","region"},set(AuditionSegment.__dataclass_fields__)-{"name","region"},
                         "audition segment"))
        row["region"]=ClipRegion(**_object(row["region"],{"start","stop"},set(),"audition region"))
        row["solo_tracks"]=tuple(_array(row.get("solo_tracks",[]),32,"audition solo tracks"))
        segments.append(AuditionSegment(**row))
    return AuditionPlan(raw["archive_sha256"],tuple(segments),raw.get("master_gain",1.))


@dataclass(frozen=True,slots=True)
class AuditionPlacement:
    segment:str
    repetition:int
    source_region:ClipRegion
    output_region:ClipRegion
    crossfade:int
    gap_before:int


@dataclass(frozen=True,slots=True)
class AuditionEstimate:
    sample_rate:int
    channels:int
    frames:int
    work_units:int
    output_bytes:int
    placements:tuple[AuditionPlacement,...]

    def as_dict(self):
        return asdict(self)


def estimate_audition(bundle,plan,*,block_frames=4096):
    if type(bundle) is not VerifiedClipBundle or type(plan) is not AuditionPlan:
        raise SequenceError("expected verified clip bundle and audition plan")
    if bundle.archive_sha256!=plan.archive_sha256:
        raise AudioIntegrityError("audition source digest mismatch")
    session=bundle.session
    position=0;work=0;placements=[]
    previous_frames=previous_overlap=0
    for segment in plan.segments:
        options=ClipRenderOptions(segment.region,block_frames,solo_tracks=segment.solo_tracks)
        budget=inspect_clip_render(session,options)
        if budget.materialized_bytes>MAX_CLIP_OUTPUT_BYTES:
            raise AudioLimitError("audition segment exceeds materialized output budget")
        work+=budget.work_units
        for repetition in range(segment.repeats):
            # A gap or crossfade occurs before every copy except the first
            # playlist item, which may have a gap but cannot crossfade.
            overlap=segment.crossfade
            gap=segment.gap_before
            if not placements and overlap:
                raise SequenceError("first audition segment cannot crossfade")
            if overlap and (overlap>=previous_frames or overlap+previous_overlap>=previous_frames):
                raise SequenceError("audition crossfades overlap a previous transition")
            start=position+gap-overlap
            stop=start+segment.region.frames
            if stop>MAX_FRAMES:
                raise AudioLimitError("audition timeline exceeds frame budget")
            placements.append(AuditionPlacement(segment.name,repetition,segment.region,
                ClipRegion(start,stop),overlap,gap))
            position=stop
            previous_frames=segment.region.frames
            previous_overlap=overlap
            work+=segment.region.frames*session.channels*8
    AudioSpec(session.sample_rate,AudioLayout.for_channels(session.channels),position)
    output_bytes=position*session.channels*4
    # float64 mix plus float32 output and a float64 segment scratch.
    if output_bytes>MAX_CLIP_OUTPUT_BYTES:
        raise AudioLimitError("audition output exceeds byte budget")
    if work>MAX_CLIP_WORK:
        raise AudioLimitError("audition exceeds combined render work budget")
    return AuditionEstimate(session.sample_rate,session.channels,position,work,
                            output_bytes,tuple(placements))


@dataclass(frozen=True,slots=True)
class AuditionResult:
    audio:AudioBuffer
    plan_sha256:str
    estimate:AuditionEstimate

    def summary(self):
        data=self.audio.samples.astype(np.float64)
        return {"protocol":"sonumio-clip-audition-result-v1","plan_sha256":self.plan_sha256,
                "estimate":self.estimate.as_dict(),"peak":float(np.max(np.abs(data))),
                "rms":float(np.sqrt(np.mean(data**2))),
                "overrange_samples":int(np.count_nonzero(np.abs(data)>1)),
                "normalized":False,"source_mutated":False,"model_inference":False}


def render_audition(bundle,plan,*,block_frames=4096):
    estimate=estimate_audition(bundle,plan,block_frames=block_frames)
    output=np.zeros((estimate.channels,estimate.frames),dtype=np.float64)
    placements=iter(estimate.placements)
    for segment in plan.segments:
        options=ClipRenderOptions(segment.region,block_frames,solo_tracks=segment.solo_tracks)
        signal=bundle.prepare(options).render().audio.samples.astype(np.float64)*segment.gain
        for repetition in range(segment.repeats):
            item=next(placements)
            region=item.output_region
            overlap=item.crossfade
            if overlap:
                phase=np.linspace(0.,1.,overlap,dtype=np.float64)
                if segment.fade_shape=="linear":
                    old,new=1-phase,phase
                else:
                    old,new=np.cos(phase*np.pi/2),np.sin(phase*np.pi/2)
                    old[-1]=0.;new[0]=0.
                target=output[:,region.start:region.start+overlap]
                target[:]=target*old+signal[:,:overlap]*new
            output[:,region.start+overlap:region.stop]=signal[:,overlap:]
    output*=plan.master_gain
    if not np.isfinite(output).all() or np.max(np.abs(output))>np.finfo(np.float32).max:
        raise AudioLimitError("audition exceeds finite float32 range")
    return AuditionResult(make_buffer(output.astype(np.float32),estimate.sample_rate,
                                      source_note="offline clip audition playlist"),
                          plan.sha256,estimate)


def publish_audition(path,bundle,plan,*,encoding="wav",bits=24,allow_clipping=False,
                     expected_sha256=None,overwrite=False,block_frames=4096):
    from pathlib import Path
    from .dither import QuantizationSettings
    from .sample_archive_transport import _atomic_publish
    from .waveio import encode_wav_bytes
    if encoding not in ("wav","f32le") or type(allow_clipping) is not bool:
        raise SequenceError("invalid audition output settings")
    if encoding=="f32le" and allow_clipping:
        raise SequenceError("lossless audition does not clip")
    result=render_audition(bundle,plan,block_frames=block_frames)
    if encoding=="wav":
        if np.max(np.abs(result.audio.samples))>1 and not allow_clipping:
            raise AudioContractError("audition output exceeds integer PCM range")
        raw=encode_wav_bytes(result.audio,settings=QuantizationSettings(bits=bits))
    else:
        raw=result.audio.samples.astype("<f4",copy=False).tobytes(order="C")
    digest=sha256(raw).hexdigest()
    if expected_sha256 is not None:
        _sha(expected_sha256)
        if digest!=expected_sha256:
            raise AudioIntegrityError("audition output digest mismatch")
    _atomic_publish(Path(path),raw,suffix="."+encoding,overwrite=overwrite)
    return {**result.summary(),"output_sha256":digest,"bytes_written":len(raw)}
