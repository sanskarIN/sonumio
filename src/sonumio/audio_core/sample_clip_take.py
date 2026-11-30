"""Non-destructive take comping from explicitly selected clip intervals.

A comp is a new collection of clip references on an existing target track.
The chosen source clips keep their sample geometry, orientation, fades
and gain curves. Original tracks are not muted or deleted implicitly;
track processing does not follow the copied source clips.
"""
from __future__ import annotations

from dataclasses import dataclass,replace
from hashlib import sha256

from .sample_asset_identity import _json,_sha
from .sample_clip_edit import subclip,_fresh
from .sample_clip_model import AudioClip,ClipRegion,ClipSession,MAX_CLIPS
from .sample_clip_io import session_sha256
from .sample_sequence import SequenceError,_integer,_label
from .errors import AudioIntegrityError


@dataclass(frozen=True,slots=True)
class TakeChoice:
    clip:str
    region:ClipRegion
    start:int

    def __post_init__(self):
        _label(self.clip,"take clip")
        if type(self.region) is not ClipRegion:
            raise SequenceError("expected take selection region")
        from .sample_sequence import MAX_FRAMES
        _integer(self.start,"comp destination frame",0,MAX_FRAMES-self.region.frames)

    @property
    def destination(self):
        return ClipRegion(self.start,self.start+self.region.frames)


@dataclass(frozen=True,slots=True)
class CompPlan:
    expected_session_sha256:str
    target_track:str
    choices:tuple[TakeChoice,...]
    replace_target:bool=False

    def __post_init__(self):
        _sha(self.expected_session_sha256)
        _label(self.target_track,"comp target track")
        if (type(self.choices) is not tuple or not 1<=len(self.choices)<=MAX_CLIPS
                or any(type(c) is not TakeChoice for c in self.choices)):
            raise SequenceError("invalid take selection table")
        if type(self.replace_target) is not bool:
            raise SequenceError("replace_target must be Boolean")
        if self.choices!=tuple(sorted(self.choices,key=lambda c:(c.start,c.clip))):
            raise SequenceError("comp selections must be ordered by destination")
        for a,b in zip(self.choices,self.choices[1:]):
            if a.destination.stop>b.start:
                raise SequenceError("comp selections overlap")

    @property
    def sha256(self):
        from dataclasses import asdict
        return sha256(_json({"protocol":"sonumio-clip-comp-plan-v1",**asdict(self)})).hexdigest()


@dataclass(frozen=True,slots=True)
class CompPiece:
    source_clip:str
    target_clip:str
    source_region:ClipRegion
    destination_region:ClipRegion


@dataclass(frozen=True,slots=True)
class CompResult:
    session:ClipSession
    plan_sha256:str
    pieces:tuple[CompPiece,...]


def compile_comp(session,plan):
    if type(session) is not ClipSession or type(plan) is not CompPlan:
        raise SequenceError("expected clip session and comp plan")
    if session_sha256(session)!=plan.expected_session_sha256:
        raise AudioIntegrityError("comp session revision changed")
    if plan.target_track not in {t.name for t in session.tracks}:
        raise SequenceError("unknown comp target track")
    by_name={c.name:c for c in session.clips}
    target=[c for c in session.clips if c.track==plan.target_track]
    for choice in plan.choices:
        clip=by_name.get(choice.clip)
        if clip is None or clip.track==plan.target_track:
            raise SequenceError("take must refer to a clip on another track")
        if (choice.region.start<clip.start or choice.region.stop>clip.stop or
                choice.destination.stop>session.frames):
            raise SequenceError("take selection exceeds source or destination")
        if not plan.replace_target and any(c.region.intersect(choice.destination) for c in target):
            raise SequenceError("comp destination overlaps existing target clip")
    if plan.replace_target:
        from .sample_clip_clipboard import clear_region
        result=session
        for choice in plan.choices:
            result=clear_region(result,choice.destination,tracks=(plan.target_track,))
    else:
        result=session
    used={c.name for c in result.clips}
    clips=list(result.clips)
    pieces=[]
    for choice in plan.choices:
        source=by_name[choice.clip]
        name=_fresh("comp-"+source.name,used)
        piece=replace(subclip(source,choice.region,name=name),start=choice.start,track=plan.target_track)
        clips.append(piece)
        pieces.append(CompPiece(choice.clip,name,choice.region,choice.destination))
    return CompResult(replace(result,clips=tuple(clips)),plan.sha256,tuple(pieces))


def suggest_coverage(session,tracks,region):
    """Partition a range by candidate take coverage, without choosing a take."""
    if type(session) is not ClipSession or type(region) is not ClipRegion or region.stop>session.frames:
        raise SequenceError("invalid take inspection region")
    if (type(tracks) is not tuple or not tracks or any(type(n) is not str for n in tracks)
            or len(set(tracks))!=len(tracks) or set(tracks)-{t.name for t in session.tracks}):
        raise SequenceError("invalid take track selection")
    spans=[]
    boundaries={region.start,region.stop}
    for clip in session.clips:
        if clip.track in tracks:
            overlap=clip.region.intersect(region)
            if overlap:
                spans.append((overlap,clip.name))
                boundaries.update((overlap.start,overlap.stop))
    # Sweep boundaries with explicit start/stop events. The output
    # references are capped to keep densely overlapping takes bounded.
    starts={};stops={}
    for span,name in spans:
        starts.setdefault(span.start,[]).append(name)
        stops.setdefault(span.stop,[]).append(name)
    active=set();rows=[];count=0
    times=sorted(boundaries)
    for a,b in zip(times,times[1:]):
        active.difference_update(stops.get(a,()))
        active.update(starts.get(a,()))
        count+=len(active)
        if count>65536:
            from .errors import AudioLimitError
            raise AudioLimitError("take coverage detail budget exceeded")
        rows.append({"start":a,"stop":b,"candidates":sorted(active)})
    return {"protocol":"sonumio-clip-take-coverage-v1","segments":rows,
            "selected_tracks":list(tracks),"automatic_take_selection":False}
