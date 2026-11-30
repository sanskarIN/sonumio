"""Additional guarded clip transaction operations.

This module deliberately accepts metadata-only operations. Asset imports
and replacements have separate verified PCM-binding APIs; a metadata
transaction never accepts arbitrary file paths or silently modifies PCM.
"""
from __future__ import annotations

from dataclasses import replace

from .sample_clip_automation import (
    apply_clip_curve,apply_track_curve,move_gain_point,ramp_gain,
    remove_gain_point,scale_gain_range,set_gain_point,
)
from .sample_clip_clipboard import clear_region
from .sample_clip_io import session_sha256
from .sample_clip_model import ClipRegion
from .sample_clip_precision import move_group,resize_clip,restore_envelope,roll_boundary,slide_clip
from .sample_clip_take import CompPlan,TakeChoice,compile_comp
from .sample_sequence import SequenceError
from .sample_sequence_io import _array,_object


def _curve_target(session,row):
    kind=row["target"]
    name=row["name"]
    if kind=="track":
        entity=next((t for t in session.tracks if t.name==name),None)
        if entity is None:
            raise SequenceError("unknown automation track")
        return entity.curve,session.frames,apply_track_curve
    if kind=="clip":
        entity=next((c for c in session.clips if c.name==name),None)
        if entity is None:
            raise SequenceError("unknown automation clip")
        return entity.curve,entity.envelope_extent,apply_clip_curve
    raise SequenceError("automation target must be track or clip")


def apply_extended_operation(session,raw):
    op=raw["op"]
    def fields(required=(),optional=()):
        return _object(raw,{"op",*required},set(optional),"clip edit "+op)
    if op=="resize-clip":
        r=fields(("name","start","stop"))
        return resize_clip(session,r["name"],ClipRegion(r["start"],r["stop"]))
    if op=="restore-envelope":
        r=fields(("name",))
        return restore_envelope(session,r["name"])
    if op=="roll-boundary":
        r=fields(("left","right","frame"))
        return roll_boundary(session,r["left"],r["right"],r["frame"])
    if op=="slide-clip":
        r=fields(("left","center","right","start"))
        return slide_clip(session,r["left"],r["center"],r["right"],r["start"])
    if op=="move-group":
        r=fields(("names","delta"),("track_map",))
        return move_group(session,tuple(_array(r["names"],4096,"group clips")),r["delta"],track_map=r.get("track_map"))
    if op=="clear-region":
        r=fields(("start","stop"),("tracks",))
        tracks=None if "tracks" not in r else tuple(_array(r["tracks"],32,"clear tracks"))
        return clear_region(session,ClipRegion(r["start"],r["stop"]),tracks=tracks)
    if op=="compile-comp":
        r=fields(("target_track","choices"),("replace_target",))
        choices=[]
        for raw_choice in _array(r["choices"],4096,"take choices"):
            choice=_object(raw_choice,{"clip","start","stop","destination"},set(),"take choice")
            choices.append(TakeChoice(choice["clip"],ClipRegion(choice["start"],choice["stop"]),choice["destination"]))
        plan=CompPlan(session_sha256(session),r["target_track"],tuple(choices),r.get("replace_target",False))
        return compile_comp(session,plan).session
    if op=="rename-clip":
        r=fields(("name","destination"))
        if r["name"] not in {c.name for c in session.clips}:
            raise SequenceError("unknown clip identity")
        return replace(session,clips=tuple(replace(c,name=r["destination"]) if c.name==r["name"] else c
                                          for c in session.clips))
    if op in ("set-gain-point","remove-gain-point","move-gain-point","ramp-gain","scale-gain-range","clear-gain-curve"):
        required=("target","name")
        extra={
            "set-gain-point":("frame","value"),"remove-gain-point":("frame",),
            "move-gain-point":("frame","destination"),"ramp-gain":("start","stop","first","last"),
            "scale-gain-range":("start","stop","factor"),"clear-gain-curve":(),
        }[op]
        r=fields((*required,*extra),("overwrite",) if op=="move-gain-point" else ())
        curve,frames,apply=_curve_target(session,r)
        if op=="set-gain-point":
            curve=set_gain_point(curve,r["frame"],r["value"],frames)
        elif op=="remove-gain-point":
            curve=remove_gain_point(curve,r["frame"],frames)
        elif op=="move-gain-point":
            curve=move_gain_point(curve,r["frame"],r["destination"],frames,overwrite=r.get("overwrite",False))
        elif op=="ramp-gain":
            curve=ramp_gain(curve,ClipRegion(r["start"],r["stop"]),r["first"],r["last"],frames)
        elif op=="scale-gain-range":
            curve=scale_gain_range(curve,ClipRegion(r["start"],r["stop"]),r["factor"],frames)
        else:
            curve=None
        return apply(session,r["name"],curve)
    return None
