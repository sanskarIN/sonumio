"""Portable clipboard for non-destructive frame-domain clip editing.

The clipboard preserves source PCM, source intervals, original clip fades,
local automation and relative placement. It intentionally does not copy
track gain, track automation, mute, master gain, or mixer state.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from types import MappingProxyType
from typing import Mapping

from .contracts import AudioBuffer
from .errors import AudioIntegrityError
from .sample_asset_identity import SourceIdentity
from .sample_clip_assets import ClipAssetEdit
from .sample_clip_edit import subclip, _fresh
from .sample_clip_io import create_clip_bundle, verify_clip_bundle
from .sample_clip_model import ClipRegion, ClipSession, ClipTrack
from .sample_sequence import SequenceError, _integer, _label


@dataclass(frozen=True, slots=True)
class ClipClipboard:
    session: ClipSession
    sources: Mapping[str, AudioBuffer]

    def __post_init__(self):
        if type(self.session) is not ClipSession:
            raise SequenceError("expected clipboard session")
        if self.session.master_gain != 1 or any(t != ClipTrack(t.name) for t in self.session.tracks):
            raise SequenceError("clipboard cannot contain track or master processing")
        if {a.name for a in self.session.assets} != {c.source for c in self.session.clips}:
            raise SequenceError("clipboard assets must be exactly the used identities")
        object.__setattr__(self, "sources", self.session.bind(self.sources))


def _select(session, tracks):
    if type(session) is not ClipSession:
        raise SequenceError("expected clip session")
    names = {t.name for t in session.tracks}
    if tracks is None:
        return names
    if (type(tracks) is not tuple or not tracks or
            any(type(name) is not str for name in tracks) or
            len(set(tracks)) != len(tracks) or set(tracks)-names):
        raise SequenceError("invalid clipboard track selection")
    return set(tracks)


def _region(session, region):
    if type(region) is not ClipRegion or region.stop > session.frames:
        raise SequenceError("invalid clipboard selection region")


def copy_region(session, sources, region, *, tracks=None):
    """Snapshot selected intersecting clips, rebased onto a local frame clock."""
    selected = _select(session, tracks)
    _region(session, region)
    bound = session.bind(sources)
    clips = []
    for clip in session.clips:
        if clip.track not in selected:
            continue
        overlap = clip.region.intersect(region)
        if overlap is not None:
            clips.append(replace(subclip(clip, overlap), start=overlap.start-region.start))
    names = {clip.source for clip in clips}
    snapshot = ClipSession(session.sample_rate, region.frames, session.channels,
        tuple(a for a in session.assets if a.name in names),
        tuple(ClipTrack(t.name) for t in session.tracks if t.name in selected),
        tuple(clips))
    return ClipClipboard(snapshot, {name:bound[name] for name in names})


def encode_clipboard(clipboard):
    if type(clipboard) is not ClipClipboard:
        raise SequenceError("expected clip clipboard")
    return create_clip_bundle(clipboard.session, clipboard.sources)


def decode_clipboard(data, *, expected_sha256=None):
    verified = verify_clip_bundle(data, expected_sha256=expected_sha256)
    return ClipClipboard(verified.session, verified.sources)


def clear_region(session, region, *, tracks=None):
    """Remove selected clip intersections without changing the timeline clock."""
    selected = _select(session, tracks)
    _region(session, region)
    taken = {c.name for c in session.clips}
    output = []
    for clip in session.clips:
        overlap = clip.region.intersect(region) if clip.track in selected else None
        if overlap is None:
            output.append(clip)
            continue
        if clip.start < overlap.start:
            output.append(subclip(clip, ClipRegion(clip.start, overlap.start)))
        if overlap.stop < clip.stop:
            name = _fresh(clip.name, taken) if clip.start < overlap.start else clip.name
            output.append(subclip(clip, ClipRegion(overlap.stop, clip.stop), name=name))
    return replace(session, clips=tuple(output))


@dataclass(frozen=True, slots=True)
class CutResult:
    edit: ClipAssetEdit
    clipboard: ClipClipboard


def cut_region(session, sources, region, *, tracks=None):
    clipboard = copy_region(session, sources, region, tracks=tracks)
    updated = clear_region(session, region, tracks=tracks)
    return CutResult(ClipAssetEdit(updated, sources), clipboard)


@dataclass(frozen=True, slots=True)
class PasteResult:
    edit: ClipAssetEdit
    asset_map: Mapping[str, str]
    clip_map: Mapping[str, str]

    def __post_init__(self):
        object.__setattr__(self, "asset_map", MappingProxyType(dict(self.asset_map)))
        object.__setattr__(self, "clip_map", MappingProxyType(dict(self.clip_map)))


def _key(asset):
    return (asset.sha256, asset.sample_rate, asset.channels, asset.frames)


def _name(name, taken):
    if name not in taken:
        taken.add(name)
        return name
    return _fresh(name, taken)


def paste_region(session, sources, clipboard, start, *, track_map=None,
                 replace_region=False, expected_clipboard_sha256=None):
    """Overlay or replace selected tracks using explicit source identity mapping.

    The clipboard must have exactly the destination sample rate and output
    channel count. Pasting never resamples, extends the session, or changes
    destination track processing. Existing source names are reused only if
    the canonical PCM identities match; other collisions receive fresh names.
    """
    if type(session) is not ClipSession or type(clipboard) is not ClipClipboard:
        raise SequenceError("expected destination session and clip clipboard")
    if type(replace_region) is not bool:
        raise SequenceError("replace_region must be Boolean")
    if expected_clipboard_sha256 is not None:
        from .sample_asset_identity import _sha
        _sha(expected_clipboard_sha256)
        if sha256(encode_clipboard(clipboard)).hexdigest() != expected_clipboard_sha256:
            raise AudioIntegrityError("clipboard digest mismatch")
    source = clipboard.session
    if (session.sample_rate, session.channels) != (source.sample_rate, source.channels):
        raise SequenceError("clipboard clock and output channels must match")
    _integer(start, "paste start", 0, session.frames-source.frames)
    input_tracks = {t.name for t in source.tracks}
    output_tracks = {t.name for t in session.tracks}
    if track_map is None:
        track_map = {name:name for name in input_tracks}
    if not isinstance(track_map, Mapping):
        raise SequenceError("expected clipboard track mapping")
    track_map = dict(track_map)
    if set(track_map) != input_tracks:
        raise SequenceError("clipboard track mapping must cover every selected track")
    for name in track_map.values():
        _label(name, "destination track")
        if name not in output_tracks:
            raise SequenceError("unknown destination track")
    if len(set(track_map.values())) != len(track_map):
        raise SequenceError("clipboard track mapping must be one-to-one")
    bound = dict(session.bind(sources))
    destination = session
    if replace_region:
        destination = clear_region(session, ClipRegion(start, start+source.frames),
                                   tracks=tuple(track_map.values()))
    assets = list(destination.assets)
    names = {a.name for a in assets}
    by_key = {}
    for asset in assets:
        by_key.setdefault(_key(asset), asset.name)
    asset_map = {}
    for asset in source.assets:
        key = _key(asset)
        if key in by_key:
            name = by_key[key]
        else:
            name = _name(asset.name, names)
            assets.append(replace(asset, name=name))
            bound[name] = clipboard.sources[asset.name]
            by_key[key] = name
        asset_map[asset.name] = name
    clips = list(destination.clips)
    taken = {c.name for c in clips}
    clip_map = {}
    for clip in source.clips:
        name = _name(clip.name, taken)
        clips.append(replace(clip, name=name, start=start+clip.start,
                             source=asset_map[clip.source], track=track_map[clip.track]))
        clip_map[clip.name] = name
    updated = replace(destination, assets=tuple(assets), clips=tuple(clips))
    return PasteResult(ClipAssetEdit(updated, bound), asset_map, clip_map)
