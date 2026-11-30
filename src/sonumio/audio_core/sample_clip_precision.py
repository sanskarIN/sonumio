"""Sample-accurate precision editing of non-destructive audio clips.

Extending a trimmed clip may reveal only frames in its retained original
envelope. Moving an edge never stretches audio, resets fades or changes
the source. Explicit edit geometry and existing session validation are
used for every operation.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from .sample_clip_edit import _find
from .sample_clip_model import AudioClip, ClipRegion, ClipSession
from .sample_sequence import SequenceError, _integer, _label


def _update(session, changes):
    return replace(session, clips=tuple(changes.get(c.name, c) for c in session.clips))


def _source(session, clip):
    return next(asset for asset in session.assets if asset.name == clip.source)


def _whole_envelope(clip, asset):
    """Return the maximal interval represented by the retained envelope."""
    offset = clip.envelope_offset
    extent = clip.envelope_extent
    if clip.reverse:
        hi = clip.source_stop + offset
        lo = hi - extent
    else:
        lo = clip.source_start - offset
        hi = lo + extent
    return max(0, lo), min(asset.frames, hi)


def _edge_limits(session, clip):
    # The original envelope's timeline origin remains fixed when extending.
    # Intersect that extent with the physical source and the session clock.
    lo, hi = _whole_envelope(clip, _source(session, clip))
    if clip.reverse:
        first = clip.start - (hi - clip.source_stop)
        last = clip.stop + (clip.source_start - lo)
    else:
        first = clip.start - (clip.source_start - lo)
        last = clip.stop + (hi - clip.source_stop)
    first = max(0, first, clip.start - clip.envelope_offset)
    last = min(session.frames, last, clip.start - clip.envelope_offset + clip.envelope_extent)
    return first, last


def resize_clip(session, name, region):
    """Trim or restore any positive interval within the original envelope."""
    clip = _find(session, name)
    if type(region) is not ClipRegion:
        raise SequenceError("expected clip region")
    first, last = _edge_limits(session, clip)
    if region.start < first or region.stop > last:
        raise SequenceError("resize exceeds retained envelope or source geometry")
    begin = region.start - clip.start
    end = region.stop - clip.start
    if clip.reverse:
        source_start = clip.source_stop - end
        source_stop = clip.source_stop - begin
    else:
        source_start = clip.source_start + begin
        source_stop = clip.source_start + end
    changed = replace(clip, start=region.start, source_start=source_start,
                      source_stop=source_stop,
                      envelope_offset=clip.envelope_offset + begin,
                      envelope_frames=clip.envelope_extent)
    return _update(session, {name: changed})


def restore_envelope(session, name):
    """Reveal the entire remaining original envelope, clipped to session/source."""
    clip = _find(session, name)
    first, last = _edge_limits(session, clip)
    return resize_clip(session, name, ClipRegion(first, last))


def roll_boundary(session, left, right, frame):
    """Move a shared edge between contiguous clips without changing outer edges."""
    a, b = _find(session, left), _find(session, right)
    if a.name == b.name or a.track != b.track or a.stop != b.start:
        raise SequenceError("roll requires adjacent clips on the same track")
    _integer(frame, "roll boundary", a.start + 1, b.stop - 1)
    result = resize_clip(session, left, ClipRegion(a.start, frame))
    return resize_clip(result, right, ClipRegion(frame, b.stop))


def slide_clip(session, left, center, right, start):
    """Move a middle clip while rolling both neighboring boundaries.

    Total duration and the center clip's source interval remain unchanged.
    A movement is rejected unless both neighbors have sufficient handles.
    """
    a, b, c = (_find(session, name) for name in (left, center, right))
    if (len({left, center, right}) != 3 or len({a.track,b.track,c.track}) != 1
            or a.stop != b.start or b.stop != c.start):
        raise SequenceError("slide requires three contiguous clips on one track")
    _integer(start, "slide start", a.start + 1, c.stop - b.frames - 1)
    stop = start + b.frames
    result = resize_clip(session, left, ClipRegion(a.start, start))
    result = resize_clip(result, right, ClipRegion(stop, c.stop))
    return _update(result, {center: replace(b, start=start)})


def move_group(session, names, delta, *, track_map=None):
    """Move a named group by a single signed frame offset, atomically."""
    if type(session) is not ClipSession:
        raise SequenceError("expected clip session")
    if type(names) is not tuple or not names or len(names) > len(session.clips):
        raise SequenceError("expected bounded clip identity selection")
    for name in names:
        _label(name, "clip identity")
    if len(set(names)) != len(names):
        raise SequenceError("duplicate group clip identity")
    selected = tuple(_find(session, name) for name in names)
    _integer(delta, "group movement", -min(c.start for c in selected),
             session.frames-max(c.stop for c in selected))
    if track_map is None:
        track_map = {}
    if type(track_map) is not dict or set(track_map)-{c.track for c in selected}:
        raise SequenceError("invalid group track mapping")
    for track in track_map.values():
        _label(track, "destination track")
        if track not in {t.name for t in session.tracks}:
            raise SequenceError("unknown destination track")
    return _update(session, {c.name: replace(c, start=c.start+delta,
                                            track=track_map.get(c.track,c.track))
                             for c in selected})


@dataclass(frozen=True, slots=True)
class SnapResult:
    frame: int
    delta: int
    kind: str
    target: str | None = None


def snap_frame(session, frame, *, tolerance, grid=None, tracks=None, exclude=()):
    """Choose the nearest eligible frame, with deterministic tie-breaking.

    Clip boundaries outrank grid points at equal distance; earlier frames
    then win ties. A result never leaves the session clock.
    """
    if type(session) is not ClipSession:
        raise SequenceError("expected clip session")
    _integer(frame, "snap frame", 0, session.frames)
    _integer(tolerance, "snap tolerance", 0, session.frames)
    valid_tracks = {t.name for t in session.tracks}
    valid_clips = {c.name for c in session.clips}
    for value, valid, label in ((tracks,valid_tracks,"snap tracks"),
                                (exclude,valid_clips,"excluded clips")):
        if value is None and label == "snap tracks":
            continue
        if (type(value) is not tuple or any(type(n) is not str for n in value)
                or len(set(value)) != len(value) or set(value)-valid):
            raise SequenceError("invalid " + label)
    selected = valid_tracks if tracks is None else set(tracks)
    excluded = set(exclude)
    candidates = []
    def consider(position, rank, kind, target=None):
        distance = abs(position-frame)
        if 0 <= position <= session.frames and distance <= tolerance:
            candidates.append((distance,rank,position,target or "",kind))
    for clip in session.clips:
        if clip.track in selected and clip.name not in excluded:
            consider(clip.start,0,"clip-start",clip.name)
            consider(clip.stop,0,"clip-stop",clip.name)
    consider(0,1,"session-start")
    consider(session.frames,1,"session-stop")
    if grid is not None:
        _integer(grid,"snap grid",1,session.frames)
        base = frame//grid*grid
        consider(base,2,"grid")
        consider(base+grid,2,"grid")
    if not candidates:
        return SnapResult(frame,0,"none")
    _,_,position,target,kind = min(candidates)
    return SnapResult(position,position-frame,kind,target or None)
