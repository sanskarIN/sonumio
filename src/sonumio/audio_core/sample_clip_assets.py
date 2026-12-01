"""Non-destructive asset management for verified frame-domain clip sessions.

Operations never alter the original session or the supplied PCM arrays.
The returned session and bindings form a new, independently verified
snapshot. All positions are half-open source frame intervals.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Mapping

from .contracts import AudioBuffer, make_buffer
from .errors import AudioIntegrityError
from .sample_asset_identity import SourceIdentity, _sha
from .sample_clip_model import ClipSession
from .sample_sequence import SequenceError, _label, _integer


@dataclass(frozen=True, slots=True)
class ClipAssetEdit:
    session: ClipSession
    sources: Mapping[str, AudioBuffer]

    def __post_init__(self):
        if type(self.session) is not ClipSession:
            raise SequenceError("expected clip session")
        object.__setattr__(self, "sources", self.session.bind(self.sources))


def _snapshot(session, sources):
    if type(session) is not ClipSession:
        raise SequenceError("expected clip session")
    return dict(session.bind(sources))


def _asset(session, name):
    _label(name, "asset name")
    for item in session.assets:
        if item.name == name:
            return item
    raise SequenceError("unknown clip asset")


def _expect(asset, expected_sha256):
    _sha(expected_sha256)
    if asset.sha256 != expected_sha256:
        raise AudioIntegrityError("clip asset revision changed")


def add_asset(session, sources, name, audio):
    """Import a local immutable PCM buffer without creating a clip."""
    bound = _snapshot(session, sources)
    _label(name, "asset name")
    if name in bound:
        raise SequenceError("asset identity already exists")
    identity = SourceIdentity.from_audio(name, audio)
    updated = replace(session, assets=(*session.assets, identity))
    bound[name] = audio
    return ClipAssetEdit(updated, bound)


def rename_asset(session, sources, name, destination, *, expected_sha256):
    """Rename one identity and every clip reference to it."""
    bound = _snapshot(session, sources)
    identity = _asset(session, name)
    _expect(identity, expected_sha256)
    _label(destination, "destination asset")
    if destination != name and destination in bound:
        raise SequenceError("destination asset identity already exists")
    assets = tuple(replace(item, name=destination) if item.name == name else item
                   for item in session.assets)
    clips = tuple(replace(clip, source=destination) if clip.source == name else clip
                  for clip in session.clips)
    bound[destination] = bound.pop(name)
    return ClipAssetEdit(replace(session, assets=assets, clips=clips), bound)


def remove_asset(session, sources, name, *, expected_sha256, remove_clips=False):
    """Remove an unused asset, or explicitly remove all referencing clips."""
    bound = _snapshot(session, sources)
    identity = _asset(session, name)
    _expect(identity, expected_sha256)
    if type(remove_clips) is not bool:
        raise SequenceError("remove_clips must be Boolean")
    if not remove_clips and any(clip.source == name for clip in session.clips):
        raise SequenceError("asset is in use")
    del bound[name]
    updated = replace(session,
        assets=tuple(item for item in session.assets if item.name != name),
        clips=tuple(clip for clip in session.clips if clip.source != name))
    return ClipAssetEdit(updated, bound)


def prune_unused_assets(session, sources):
    """Discard unreferenced identities without changing the rendered session."""
    bound = _snapshot(session, sources)
    used = {clip.source for clip in session.clips}
    assets = tuple(item for item in session.assets if item.name in used)
    return ClipAssetEdit(replace(session, assets=assets),
                         {name: bound[name] for name in used})


def replace_asset(session, sources, name, audio, *, expected_sha256,
                  accept_changed_pcm=False):
    """Replace source PCM explicitly, retaining all existing frame addresses.

    Clock and channel topology cannot change implicitly; a shorter source
    is accepted only when every existing reference remains valid.
    """
    bound = _snapshot(session, sources)
    old = _asset(session, name)
    _expect(old, expected_sha256)
    if type(accept_changed_pcm) is not bool:
        raise SequenceError("accept_changed_pcm must be Boolean")
    new = SourceIdentity.from_audio(name, audio)
    if (new.sample_rate, new.channels) != (old.sample_rate, old.channels):
        raise SequenceError("replacement must preserve source clock and channels")
    if new.sha256 != old.sha256 and not accept_changed_pcm:
        raise AudioIntegrityError("replacement PCM differs; explicit acceptance required")
    updated = replace(session, assets=tuple(new if item.name == name else item
                                            for item in session.assets))
    bound[name] = audio
    return ClipAssetEdit(updated, bound)


def crop_asset(session, sources, name, start, stop, *, expected_sha256):
    """Crop unused source edges and translate all references exactly.

    Cropping may not intersect any retained reference, including reversed
    clips. Original envelope coordinates remain untouched.
    """
    bound = _snapshot(session, sources)
    old = _asset(session, name)
    _expect(old, expected_sha256)
    _integer(start, "crop start", 0, old.frames - 1)
    _integer(stop, "crop stop", start + 1, old.frames)
    for clip in session.clips:
        if clip.source == name and not (start <= clip.source_start < clip.source_stop <= stop):
            raise SequenceError("crop intersects retained source reference")
    if start == 0 and stop == old.frames:
        return ClipAssetEdit(session, bound)
    audio = make_buffer(bound[name].samples[:, start:stop], old.sample_rate,
                        source_note="non-destructive source crop")
    identity = SourceIdentity.from_audio(name, audio)
    clips = tuple(replace(clip, source_start=clip.source_start-start,
                          source_stop=clip.source_stop-start)
                  if clip.source == name else clip for clip in session.clips)
    updated = replace(session, clips=clips,
                      assets=tuple(identity if item.name == name else item
                                   for item in session.assets))
    bound[name] = audio
    return ClipAssetEdit(updated, bound)


def compact_assets(session, sources, *, padding_frames=0, remove_unused=False):
    """Crop each used asset to its referenced hull plus bounded padding."""
    bound = _snapshot(session, sources)
    _integer(padding_frames, "asset padding", 0, session.frames)
    if type(remove_unused) is not bool:
        raise SequenceError("remove_unused must be Boolean")
    spans = {}
    for clip in session.clips:
        if clip.source in spans:
            start, stop = spans[clip.source]
            spans[clip.source] = (min(start, clip.source_start),
                                  max(stop, clip.source_stop))
        else:
            spans[clip.source] = (clip.source_start, clip.source_stop)
    result = ClipAssetEdit(session, bound)
    for item in session.assets:
        if item.name not in spans:
            continue
        start, stop = spans[item.name]
        result = crop_asset(result.session, result.sources, item.name,
                            max(0, start-padding_frames),
                            min(item.frames, stop+padding_frames),
                            expected_sha256=item.sha256)
    if remove_unused:
        result = prune_unused_assets(result.session, result.sources)
    return result


@dataclass(frozen=True, slots=True)
class DeduplicationResult:
    edit: ClipAssetEdit
    aliases: Mapping[str, str]

    def __post_init__(self):
        object.__setattr__(self, "aliases", MappingProxyType(dict(self.aliases)))


def deduplicate_assets(session, sources):
    """Reuse identical canonical PCM, retaining the first declared identity.

    SourceIdentity hashes include clock, layout and geometry; aliases are
    not inferred from filenames or perceptual similarity.
    """
    bound = _snapshot(session, sources)
    seen = {}
    aliases = {}
    retained = []
    for item in session.assets:
        key = (item.sha256, item.sample_rate, item.channels, item.frames)
        if key in seen:
            aliases[item.name] = seen[key]
        else:
            seen[key] = item.name
            retained.append(item)
    clips = tuple(replace(clip, source=aliases[clip.source])
                  if clip.source in aliases else clip for clip in session.clips)
    updated = replace(session, assets=tuple(retained), clips=clips)
    result = ClipAssetEdit(updated, {item.name: bound[item.name] for item in retained})
    return DeduplicationResult(result, aliases)


def asset_usage(session, sources):
    """Describe exact referenced hulls and union lengths, not audible activity."""
    bound = _snapshot(session, sources)
    references = {item.name: [] for item in session.assets}
    for clip in session.clips:
        references[clip.source].append((clip.source_start, clip.source_stop))
    rows = []
    for item in session.assets:
        spans = sorted(references[item.name])
        merged = []
        for start, stop in spans:
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(stop, merged[-1][1]))
            else:
                merged.append((start, stop))
        used = sum(stop-start for start, stop in merged)
        rows.append({"name": item.name, "sha256": item.sha256,
                     "source_frames": item.frames,
                     "references": len(spans), "used_frames": used,
                     "unused_frames": item.frames-used,
                     "referenced_intervals": [list(span) for span in merged],
                     "source_bytes": bound[item.name].spec.byte_count})
    return {"protocol": "sonumio-clip-asset-usage-v1",
            "assets": rows, "source_pcm_verified": True,
            "total_source_bytes": sum(row["source_bytes"] for row in rows)}
