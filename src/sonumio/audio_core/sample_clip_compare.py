"""Source-bound manifest and aligned sample comparison for clip sessions."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import zip_longest

import numpy as np

from .contracts import AudioBuffer, make_buffer
from .errors import AudioIntegrityError, AudioLimitError
from .sample_asset_identity import _json,_sha
from .sample_clip_io import VerifiedClipBundle,session_sha256
from .sample_clip_model import ClipRegion,ClipSession,MAX_CLIP_WORK,MAX_CLIP_OUTPUT_BYTES
from .sample_clip_render import ClipRenderOptions,PreparedClipSession,inspect_clip_render
from .sample_mix_compare import _DeltaAccumulator,DeltaStream
from .sample_sequence import SequenceError,_integer,_label
from .sample_sequence_preview import FrameRegion

MAX_PAIRS=16
MAX_DETAILS=2048
MAX_DETAIL_BYTES=2*1024*1024


def compare_manifests(before,after,*,detail_limit=0):
    if type(before) is not ClipSession or type(after) is not ClipSession:
        raise SequenceError("expected two clip sessions")
    _integer(detail_limit,"comparison detail limit",0,MAX_DETAILS)
    settings=[name for name in ("sample_rate","channels","frames","master_gain")
              if getattr(before,name)!=getattr(after,name)]
    counts={};rows=[];orders=[]
    remaining=MAX_DETAIL_BYTES
    total_details=0
    for name in ("assets","tracks","clips"):
        a={x.name:x for x in getattr(before,name)}
        b={x.name:x for x in getattr(after,name)}
        shared=set(a)&set(b)
        if tuple(n for n in a if n in shared)!=tuple(n for n in b if n in shared):
            orders.append(name)
        changes={"added":0,"removed":0,"modified":0}
        for key in sorted(set(a)|set(b)):
            status="added" if key not in a else "removed" if key not in b else "modified" if a[key]!=b[key] else None
            if status is None:
                continue
            changes[status]+=1
            total_details+=1
            if len(rows)>=detail_limit:
                continue
            left=asdict(a[key]) if key in a else {}
            right=asdict(b[key]) if key in b else {}
            fields=[field for field in sorted(set(left)|set(right))
                    if left.get(field)!=right.get(field) or (field in left)!=(field in right)]
            row={"kind":name,"name":key,"status":status,"changed_fields":fields}
            size=len(_json(row))
            if size<=remaining:
                rows.append(row);remaining-=size
        counts[name]=changes
    return {"before_sha256":session_sha256(before),"after_sha256":session_sha256(after),
            "settings_changed":settings,"order_changed":orders,"counts":counts,
            "details":rows,"details_truncated":len(rows)<total_details}


@dataclass(frozen=True, slots=True)
class TrackPair:
    name: str
    before: str | None
    after: str | None

    def __post_init__(self):
        _label(self.name,"comparison name")
        if self.name=="master" or self.before is None and self.after is None:
            raise SequenceError("invalid comparison pair")
        for name in (self.before,self.after):
            if name is not None:
                _label(name,"comparison track")


@dataclass(frozen=True, slots=True)
class ClipComparisonPlan:
    before_sha256: str
    after_sha256: str
    before_region: ClipRegion
    after_region: ClipRegion
    pairs: tuple[TrackPair,...]=()

    def __post_init__(self):
        _sha(self.before_sha256);_sha(self.after_sha256)
        if type(self.before_region) is not ClipRegion or type(self.after_region) is not ClipRegion:
            raise SequenceError("expected explicit comparison regions")
        if self.before_region.frames!=self.after_region.frames:
            raise SequenceError("comparison ranges must have equal lengths")
        if (type(self.pairs) is not tuple or len(self.pairs)>MAX_PAIRS
                or any(type(p) is not TrackPair for p in self.pairs)
                or len({p.name for p in self.pairs})!=len(self.pairs)):
            raise SequenceError("invalid comparison pair table")

    @property
    def sha256(self):
        return sha256(_json({"protocol":"sonumio-clip-comparison-plan-v1",**asdict(self)})).hexdigest()


@dataclass(frozen=True, slots=True)
class ClipComparison:
    plan: ClipComparisonPlan
    sample_rate: int
    manifest: dict
    master: DeltaStream
    tracks: tuple[DeltaStream,...]

    def as_dict(self):
        return {"protocol":"sonumio-clip-comparison-v1","plan_sha256":self.plan.sha256,
                "sample_rate":self.sample_rate,"manifest":self.manifest,
                "before_region":asdict(self.plan.before_region),"after_region":asdict(self.plan.after_region),
                "master":self.master.as_dict(),"tracks":[t.as_dict() for t in self.tracks],
                "delta_direction":"after-minus-before","normalized":False,"perceptual_equivalence_measured":False}


def _prepared(before,after,plan,block_frames):
    if type(before) is not VerifiedClipBundle or type(after) is not VerifiedClipBundle or type(plan) is not ClipComparisonPlan:
        raise SequenceError("expected two verified bundles and comparison plan")
    if (before.archive_sha256,after.archive_sha256)!=(plan.before_sha256,plan.after_sha256):
        raise AudioIntegrityError("clip comparison source digest mismatch")
    a,b=before.session,after.session
    if (a.sample_rate,a.channels)!=(b.sample_rate,b.channels):
        raise SequenceError("comparison requires identical sample rate and channels")
    options=[]
    for bundle,region,side in ((before,plan.before_region,"before"),(after,plan.after_region,"after")):
        retain=tuple(sorted({getattr(pair,side) for pair in plan.pairs if getattr(pair,side) is not None}))
        options.append(ClipRenderOptions(region,block_frames,retain))
    budgets=[inspect_clip_render(s,o) for s,o in zip((a,b),options)]
    if sum(b.work_units for b in budgets)>MAX_CLIP_WORK:
        raise AudioLimitError("paired comparison exceeds combined render work limit")
    return tuple(PreparedClipSession(bundle.session,bundle.sources,options[i])
                 for i,bundle in enumerate((before,after)))


def compare_audio(before,after,plan,*,block_frames=4096,detail_limit=0):
    a,b=_prepared(before,after,plan,block_frames)
    region=FrameRegion(plan.before_region.start,plan.before_region.stop)
    channels=a.session.channels
    master=_DeltaAccumulator(None,region,channels)
    tracks={p.name:_DeltaAccumulator(p.name,region,channels) for p in plan.pairs}
    for left,right in zip_longest(a.blocks(),b.blocks()):
        if (left is None or right is None or left.region.frames!=right.region.frames
                or left.region.start-plan.before_region.start!=right.region.start-plan.after_region.start):
            raise AudioIntegrityError("comparison render alignment changed")
        master.push(left.region.start,left.audio.samples,right.audio.samples)
        silence=np.zeros_like(left.audio.samples)
        for pair in plan.pairs:
            x=silence if pair.before is None else left.tracks[pair.before].samples
            y=silence if pair.after is None else right.tracks[pair.after].samples
            tracks[pair.name].push(left.region.start,x,y)
    return ClipComparison(plan,a.session.sample_rate,
                          compare_manifests(a.session,b.session,detail_limit=detail_limit),
                          master.finish(),tuple(tracks[p.name].finish() for p in plan.pairs))


def render_null(before,after,plan,*,track=None,block_frames=4096):
    """Materialize an aligned after-minus-before difference without normalizing."""
    a,b=_prepared(before,after,plan,block_frames)
    selected=None
    if track is not None:
        selected=next((p for p in plan.pairs if p.name==track),None)
        if selected is None:
            raise SequenceError("unknown null-test stream")
    frames=plan.before_region.frames
    channels=a.session.channels
    if frames*channels*4>MAX_CLIP_OUTPUT_BYTES:
        raise AudioLimitError("null-test output exceeds materialized byte budget")
    output=np.empty((channels,frames),dtype=np.float32)
    position=0
    for left,right in zip_longest(a.blocks(),b.blocks()):
        if (left is None or right is None or left.region.frames!=right.region.frames
                or left.region.start!=plan.before_region.start+position
                or right.region.start!=plan.after_region.start+position):
            raise AudioIntegrityError("null-test alignment changed")
        if selected is None:
            x,y=left.audio.samples,right.audio.samples
        else:
            silence=np.zeros_like(left.audio.samples)
            x=silence if selected.before is None else left.tracks[selected.before].samples
            y=silence if selected.after is None else right.tracks[selected.after].samples
        delta=y.astype(np.float64)-x.astype(np.float64)
        if np.max(np.abs(delta))>np.finfo(np.float32).max:
            raise AudioLimitError("null-test difference exceeds finite float32 range")
        output[:,position:position+left.region.frames]=delta.astype(np.float32)
        position+=left.region.frames
    if position!=frames:
        raise AudioIntegrityError("incomplete null-test output")
    return make_buffer(output,a.session.sample_rate,source_note="aligned clip null test")
