"""Timeline occupancy and deterministic waveform inspection for clip sessions.

Authored clip coverage, overlap and silence in the rendered signal are
different measurements. The former is computed without rendering. For the
latter this module reuses the bounded, partition-independent waveform meter.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Mapping

from .errors import AudioLimitError
from .sample_clip_model import ClipRegion, ClipSession
from .sample_clip_render import ClipRenderOptions, PreparedClipSession, inspect_clip_render
from .sample_clip_io import VerifiedClipBundle, session_sha256
from .sample_preview_waveform import (
    MAX_TOTAL_BIN_CHANNELS, WaveformAccumulator, WaveformPlan, WaveformReport,
)
from .sample_sequence import SequenceError, _integer
from .sample_sequence_preview import FrameRegion


@dataclass(frozen=True, slots=True)
class Occupancy:
    region: ClipRegion
    coverage_frames: int
    overlap_frames: int
    peak_voices: int
    voice_frames: int
    gaps: tuple[ClipRegion,...]

    def as_dict(self):
        return {**asdict(self),"coverage_fraction":self.coverage_frames/self.region.frames}


def _occupancy(region,spans):
    edges={region.start:0,region.stop:0}
    for span in spans:
        overlap=region.intersect(span)
        if overlap is not None:
            edges[overlap.start]=edges.get(overlap.start,0)+1
            edges[overlap.stop]=edges.get(overlap.stop,0)-1
    active=covered=overlap_frames=voice_frames=peak=0
    gaps=[]
    times=sorted(edges)
    for start,stop in zip(times,times[1:]):
        active+=edges[start]
        frames=stop-start
        if active:
            covered+=frames
            voice_frames+=active*frames
            if active>1:
                overlap_frames+=frames
            peak=max(peak,active)
        elif gaps and gaps[-1].stop==start:
            gaps[-1]=ClipRegion(gaps[-1].start,stop)
        else:
            gaps.append(ClipRegion(start,stop))
    return Occupancy(region,covered,overlap_frames,peak,voice_frames,tuple(gaps))


def inspect_timeline(session,region=None,*,solo_tracks=()):
    if type(session) is not ClipSession:
        raise SequenceError("expected clip session")
    region=session.region if region is None else region
    if type(region) is not ClipRegion or region.stop>session.frames:
        raise SequenceError("invalid timeline inspection region")
    names={track.name for track in session.tracks}
    if (type(solo_tracks) is not tuple or any(type(n) is not str for n in solo_tracks)
            or len(set(solo_tracks))!=len(solo_tracks) or set(solo_tracks)-names):
        raise SequenceError("invalid timeline solo selection")
    authored={name:[] for name in names}
    active=[]
    selected={t.name for t in session.tracks if not t.mute and
              (not solo_tracks or t.name in solo_tracks)}
    for clip in session.clips:
        authored[clip.track].append(clip.region)
        if clip.track in selected:
            active.append(clip.region)
    return {"protocol":"sonumio-clip-timeline-inspection-v1",
            "session_sha256":session_sha256(session),"sample_rate":session.sample_rate,
            "region":asdict(region),"authored":_occupancy(region,[c.region for c in session.clips]).as_dict(),
            "active":_occupancy(region,active).as_dict(),
            "tracks":{name:_occupancy(region,spans).as_dict() for name,spans in sorted(authored.items())},
            "active_tracks":sorted(selected),"source_pcm_verified":False,
            "audible_signal_measured":False}


@dataclass(frozen=True, slots=True)
class ClipWaveforms:
    archive_sha256: str
    session_sha256: str
    master: WaveformReport
    tracks: tuple[tuple[str,WaveformReport],...]

    def as_dict(self,*,include_bins=True):
        return {"protocol":"sonumio-clip-waveforms-v1","archive_sha256":self.archive_sha256,
                "session_sha256":self.session_sha256,"master":self.master.as_dict(include_bins=include_bins),
                "tracks":{n:r.as_dict(include_bins=include_bins) for n,r in self.tracks},
                "track_stage":"post-track/pre-master","source_pcm_verified":True}


def inspect_waveforms(bundle,options,*,bins):
    if type(bundle) is not VerifiedClipBundle or type(options) is not ClipRenderOptions:
        raise SequenceError("expected verified clip bundle and options")
    session=bundle.session
    inspect_clip_render(session,options)
    plan=WaveformPlan(FrameRegion(options.region.start,options.region.stop),bins)
    if bins*(1+len(options.retain_tracks))*session.channels>MAX_TOTAL_BIN_CHANNELS:
        raise AudioLimitError("clip waveform bin-channel budget exceeded")
    prepared=PreparedClipSession(session,bundle.sources,options)
    names=sorted(options.retain_tracks)
    meters={name:WaveformAccumulator(session.sample_rate,session.channels,plan)
            for name in (None,*names)}
    for block in prepared.blocks():
        meters[None].push(block.region.start,block.audio)
        for name in names:
            meters[name].push(block.region.start,block.tracks[name])
    return ClipWaveforms(bundle.archive_sha256,session_sha256(session),
                         meters[None].finish(),tuple((n,meters[n].finish()) for n in names))
