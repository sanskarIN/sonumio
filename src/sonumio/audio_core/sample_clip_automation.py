"""Bounded sample-clock automation editing.

These operations act on immutable gain curves. Frame positions are exact
integers, and interpolation follows the renderer's linear convention.
Changes can be applied to track curves or to a clip's retained original
envelope; trimmed clips never silently rebase automation coordinates.
"""
from __future__ import annotations

from dataclasses import replace

from .sample_clip_edit import _find, _curve_value
from .sample_clip_model import ClipGainCurve, ClipGainPoint, ClipRegion, ClipSession
from .sample_sequence import SequenceError, _integer, _number


def _extent(frames):
    from .sample_sequence import MAX_FRAMES
    _integer(frames,"automation extent",1,MAX_FRAMES)


def _points(curve, frames):
    _extent(frames)
    if curve is None:
        return ()
    if type(curve) is not ClipGainCurve or curve.points[-1].frame >= frames:
        raise SequenceError("automation curve exceeds extent")
    return curve.points


def gain_at(curve, frame, frames):
    _points(curve,frames)
    _integer(frame,"automation frame",0,frames-1)
    return 1. if curve is None else _curve_value(curve,frame)


def _make(points):
    if not points:
        return None
    return ClipGainCurve(tuple(ClipGainPoint(f,v) for f,v in sorted(points.items())))


def set_gain_point(curve, frame, value, frames):
    points={p.frame:p.value for p in _points(curve,frames)}
    _integer(frame,"automation frame",0,frames-1)
    _number(value,"automation gain",0,4)
    points[frame]=value
    return _make(points)


def remove_gain_point(curve, frame, frames):
    points={p.frame:p.value for p in _points(curve,frames)}
    _integer(frame,"automation frame",0,frames-1)
    if frame not in points:
        raise SequenceError("unknown automation point")
    del points[frame]
    return _make(points)


def move_gain_point(curve, frame, destination, frames, *, overwrite=False):
    points={p.frame:p.value for p in _points(curve,frames)}
    _integer(frame,"automation frame",0,frames-1)
    _integer(destination,"destination frame",0,frames-1)
    if type(overwrite) is not bool:
        raise SequenceError("overwrite must be Boolean")
    if frame not in points:
        raise SequenceError("unknown automation point")
    if destination != frame and destination in points and not overwrite:
        raise SequenceError("destination automation point exists")
    value=points.pop(frame)
    points[destination]=value
    return _make(points)


def _isolated(curve, region, frames):
    points={p.frame:p.value for p in _points(curve,frames)
            if not region.start <= p.frame < region.stop}
    if region.start:
        points[region.start-1]=gain_at(curve,region.start-1,frames)
    if region.stop < frames:
        points[region.stop]=gain_at(curve,region.stop,frames)
    return points


def ramp_gain(curve, region, first, last, frames):
    """Replace gain over a range, preserving samples outside it exactly
    up to normal floating-point interpolation rounding."""
    _points(curve,frames)
    if type(region) is not ClipRegion or region.stop > frames:
        raise SequenceError("invalid automation range")
    _number(first,"first gain",0,4)
    _number(last,"last gain",0,4)
    if region.frames==1 and first!=last:
        raise SequenceError("one-frame ramp requires identical endpoints")
    points=_isolated(curve,region,frames)
    points[region.start]=first
    points[region.stop-1]=last
    return _make(points)


def scale_gain_range(curve, region, factor, frames):
    """Scale the existing curve within a half-open range without clipping."""
    _points(curve,frames)
    if type(region) is not ClipRegion or region.stop > frames:
        raise SequenceError("invalid automation range")
    _number(factor,"automation scale",0,4)
    points=_isolated(curve,region,frames)
    positions={region.start,region.stop-1}
    positions.update(p.frame for p in _points(curve,frames)
                     if region.start<=p.frame<region.stop)
    for frame in positions:
        points[frame]=gain_at(curve,frame,frames)*factor
    return _make(points)


def crop_gain_curve(curve, region, frames):
    """Rebase a curve onto a new clock, preserving its sampled values."""
    _points(curve,frames)
    if type(region) is not ClipRegion or region.stop>frames:
        raise SequenceError("invalid automation crop")
    if curve is None:
        return None
    points={0:gain_at(curve,region.start,frames),
            region.frames-1:gain_at(curve,region.stop-1,frames)}
    points.update({p.frame-region.start:p.value for p in curve.points
                   if region.start<p.frame<region.stop-1})
    return _make(points)


def apply_track_curve(session, name, curve):
    if type(session) is not ClipSession:
        raise SequenceError("expected clip session")
    _points(curve,session.frames)
    if name not in {t.name for t in session.tracks}:
        raise SequenceError("unknown track")
    return replace(session,tracks=tuple(replace(t,curve=curve) if t.name==name else t
                                        for t in session.tracks))


def apply_clip_curve(session, name, curve):
    clip=_find(session,name)
    _points(curve,clip.envelope_extent)
    return replace(session,clips=tuple(replace(c,curve=curve) if c.name==name else c
                                       for c in session.clips))


def gain_statistics(curve, region, frames):
    """Exact discrete count, mean and RMS via closed-form linear sums.

    The computation is proportional to authored automation points rather
    than the number of audio frames; no PCM allocation is needed.
    """
    import math
    _points(curve,frames)
    if type(region) is not ClipRegion or region.stop>frames:
        raise SequenceError("invalid automation statistics range")
    edges=[region.start]
    edges.extend(p.frame for p in _points(curve,frames)
                 if region.start<p.frame<region.stop)
    edges.append(region.stop)
    total=squares=0.
    low=math.inf
    high=-math.inf
    for start,stop in zip(edges,edges[1:]):
        n=stop-start
        a=gain_at(curve,start,frames)
        b=gain_at(curve,stop-1,frames)
        step=0. if n==1 else (b-a)/(n-1)
        s1=n*(n-1)/2
        s2=n*(n-1)*(2*n-1)/6
        total+=n*a+step*s1
        squares+=n*a*a+2*a*step*s1+step*step*s2
        low=min(low,a,b)
        high=max(high,a,b)
    return {"frames":region.frames,"minimum":low,"maximum":high,
            "mean":total/region.frames,"rms":math.sqrt(max(0.,squares/region.frames))}
