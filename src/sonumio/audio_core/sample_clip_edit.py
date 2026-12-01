"""Pure, non-destructive clip editing on the session frame clock."""
from __future__ import annotations

from dataclasses import replace

from .sample_clip_model import AudioClip, ClipGainCurve, ClipGainPoint, ClipRegion, ClipSession
from .sample_sequence import SequenceError, _integer, _label, MAX_FRAMES


def _find(session: ClipSession, name: str) -> AudioClip:
    if type(session) is not ClipSession:
        raise SequenceError("expected clip session")
    for clip in session.clips:
        if clip.name == name:
            return clip
    raise SequenceError("unknown audio clip")


def _replace(session: ClipSession, name: str, clips: tuple[AudioClip, ...]) -> ClipSession:
    return replace(session, clips=tuple(c for c in session.clips if c.name != name) + clips)


def subclip(clip: AudioClip, region: ClipRegion, *, name: str | None = None) -> AudioClip:
    """Crop without restarting the fade or local automation envelope."""
    if type(clip) is not AudioClip or type(region) is not ClipRegion:
        raise SequenceError("expected audio clip and region")
    if region.start < clip.start or region.stop > clip.stop:
        raise SequenceError("crop must remain inside clip")
    offset, length = region.start - clip.start, region.frames
    if clip.reverse:
        stop = clip.source_stop - offset
        start = stop - length
    else:
        start = clip.source_start + offset
        stop = start + length
    return replace(clip, name=clip.name if name is None else name, start=region.start,
                   source_start=start, source_stop=stop, envelope_offset=clip.envelope_offset+offset,
                   envelope_frames=clip.envelope_extent)


def trim_clip(session: ClipSession, name: str, region: ClipRegion) -> ClipSession:
    return _replace(session, name, (subclip(_find(session, name), region),))


def split_clip(session: ClipSession, name: str, frame: int, right_name: str) -> ClipSession:
    clip = _find(session, name)
    _integer(frame, "split frame", clip.start + 1, clip.stop - 1)
    _label(right_name, "right clip")
    if right_name == name or any(c.name == right_name for c in session.clips):
        raise SequenceError("right clip identity already exists")
    return _replace(session, name, (subclip(clip, ClipRegion(clip.start, frame)),
                                    subclip(clip, ClipRegion(frame, clip.stop), name=right_name)))


def move_clip(session: ClipSession, name: str, start: int, track: str | None = None) -> ClipSession:
    clip = _find(session, name)
    return _replace(session, name, (replace(clip, start=start, track=clip.track if track is None else track),))


def slip_clip(session: ClipSession, name: str, source_start: int) -> ClipSession:
    clip = _find(session, name)
    _integer(source_start, "slip source position", 0, MAX_FRAMES - 1)
    return _replace(session, name, (replace(clip, source_start=source_start, source_stop=source_start+clip.frames),))


def duplicate_clip(session: ClipSession, name: str, destination: str, start: int, track: str | None = None) -> ClipSession:
    clip = _find(session, name)
    _label(destination, "duplicate clip")
    return replace(session, clips=(*session.clips, replace(clip, name=destination, start=start,
                                                          track=clip.track if track is None else track)))


def delete_clip(session: ClipSession, name: str) -> ClipSession:
    _find(session, name)
    return _replace(session, name, ())


def _curve_value(curve: ClipGainCurve, frame: int) -> float:
    points = curve.points
    if frame <= points[0].frame:
        return points[0].value
    if frame >= points[-1].frame:
        return points[-1].value
    for a, b in zip(points, points[1:]):
        if a.frame <= frame <= b.frame:
            return a.value + (b.value-a.value) * (frame-a.frame) / (b.frame-a.frame)
    raise SequenceError("invalid curve geometry")


def _unique_points(points: list[ClipGainPoint]) -> ClipGainCurve:
    return ClipGainCurve(tuple({p.frame: p for p in sorted(points, key=lambda p: p.frame)}.values()))


def extract_region(session: ClipSession, region: ClipRegion) -> ClipSession:
    """Extract a session range, preserving all overlapping clip envelopes."""
    if type(session) is not ClipSession or type(region) is not ClipRegion or region.stop > session.frames:
        raise SequenceError("invalid session extraction region")
    clips = []
    for clip in session.clips:
        overlap = clip.region.intersect(region)
        if overlap:
            clips.append(replace(subclip(clip, overlap), start=overlap.start-region.start))
    tracks = []
    for track in session.tracks:
        curve = track.curve
        if curve is not None:
            points = [ClipGainPoint(0, _curve_value(curve, region.start))]
            points.extend(ClipGainPoint(p.frame-region.start, p.value) for p in curve.points if region.start < p.frame < region.stop)
            if region.frames > 1:
                points.append(ClipGainPoint(region.frames-1, _curve_value(curve, region.stop-1)))
            curve = _unique_points(points)
        tracks.append(replace(track, curve=curve))
    return replace(session, frames=region.frames, clips=tuple(clips), tracks=tuple(tracks))


def _fresh(base: str, taken: set[str]) -> str:
    for index in range(1, 4097):
        suffix = f"-split-{index}"
        name = base[:64-len(suffix)] + suffix
        if name not in taken:
            taken.add(name)
            return name
    raise SequenceError("cannot allocate unique split identity")


def ripple_delete(session: ClipSession, region: ClipRegion) -> ClipSession:
    """Delete an interval from all tracks and shift the remaining frame clock."""
    if type(session) is not ClipSession or type(region) is not ClipRegion or region.stop > session.frames or region.frames == session.frames:
        raise SequenceError("invalid ripple deletion range")
    taken = {c.name for c in session.clips}
    clips = []
    for clip in session.clips:
        if clip.stop <= region.start:
            clips.append(clip)
        elif clip.start >= region.stop:
            clips.append(replace(clip, start=clip.start-region.frames))
        else:
            left = clip.start < region.start
            right = clip.stop > region.stop
            if left:
                clips.append(subclip(clip, ClipRegion(clip.start, region.start)))
            if right:
                piece = subclip(clip, ClipRegion(region.stop, clip.stop), name=_fresh(clip.name, taken) if left else clip.name)
                clips.append(replace(piece, start=region.start))
    tracks = []
    for track in session.tracks:
        curve = track.curve
        if curve is not None:
            points = [p for p in curve.points if p.frame < region.start]
            if region.start:
                points.append(ClipGainPoint(region.start-1, _curve_value(curve, region.start-1)))
            if region.stop < session.frames:
                points.append(ClipGainPoint(region.start, _curve_value(curve, region.stop)))
                points.extend(ClipGainPoint(p.frame-region.frames, p.value) for p in curve.points if p.frame > region.stop)
            curve = _unique_points(points)
        tracks.append(replace(track, curve=curve))
    return replace(session, frames=session.frames-region.frames, tracks=tuple(tracks), clips=tuple(clips))


def insert_silence(session: ClipSession, frame: int, count: int) -> ClipSession:
    """Insert a gap, splitting spanning clips without changing their source PCM."""
    if type(session) is not ClipSession:
        raise SequenceError("expected clip session")
    _integer(frame, "insertion frame", 0, session.frames)
    _integer(count, "insertion frames", 1, MAX_FRAMES-session.frames)
    taken = {c.name for c in session.clips}
    clips = []
    for clip in session.clips:
        if clip.stop <= frame:
            clips.append(clip)
        elif clip.start >= frame:
            clips.append(replace(clip, start=clip.start+count))
        else:
            clips.append(subclip(clip, ClipRegion(clip.start, frame)))
            clips.append(replace(subclip(clip, ClipRegion(frame, clip.stop), name=_fresh(clip.name,taken)), start=frame+count))
    tracks = []
    for track in session.tracks:
        curve = track.curve
        if curve is not None:
            points = [p for p in curve.points if p.frame < frame]
            if frame:
                points.append(ClipGainPoint(frame-1, _curve_value(curve, frame-1)))
            if frame < session.frames:
                points.append(ClipGainPoint(frame+count, _curve_value(curve, frame)))
                points.extend(ClipGainPoint(p.frame+count, p.value) for p in curve.points if p.frame > frame)
            curve = _unique_points(points)
        tracks.append(replace(track, curve=curve))
    return replace(session, frames=session.frames+count, tracks=tuple(tracks), clips=tuple(clips))


def crossfade_clips(session: ClipSession, left: str, right: str, frames: int, *, shape: str = "equal-power") -> ClipSession:
    """Crossfade two explicitly overlapping clips on the same track.

    This changes their edge fades and requires untrimmed envelopes, so it
    cannot silently rewrite another pre-existing cropped envelope.
    """
    a, b = _find(session, left), _find(session, right)
    _integer(frames, "crossfade frames", 2, min(a.frames,b.frames))
    if (a.name == b.name or a.track != b.track or a.start >= b.start or a.stop >= b.stop
            or a.stop-b.start != frames or a.envelope_offset or b.envelope_offset
            or a.envelope_extent != a.frames or b.envelope_extent != b.frames):
        raise SequenceError("crossfade requires exact ordered overlap and whole clip envelopes")
    if (a.fade_in and a.fade_shape != shape) or (b.fade_out and b.fade_shape != shape):
        raise SequenceError("crossfade cannot change an unrelated fade shape")
    modified = {left:replace(a,fade_out=frames,fade_shape=shape), right:replace(b,fade_in=frames,fade_shape=shape)}
    return replace(session, clips=tuple(modified.get(c.name,c) for c in session.clips))
