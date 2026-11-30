"""Verified instrument WAV streaming and a lossless bridge to the sequencer.

A flattened project contains rendered PCM, not the original instrument
patch or note automation. This intentionally uses existing sample-project
and mixer contracts rather than extending those formats incompatibly.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import numpy as np

from .contracts import AudioBuffer
from .errors import AudioContractError
from .dither import QuantizationSettings
from .errors import AudioIntegrityError, AudioLimitError
from .sample_instrument_bundle import VerifiedInstrumentBundle
from .sample_instrument_render import MAX_INSTRUMENT_BLOCK
from .sample_mix_thaw import _clock_geometry
from .sample_preview_export import ExportSettings
from .sample_sequence import Pattern, Placement, SequenceError, SequencePlan, Step, TempoMap, TempoPoint, _integer, _label, _number
from .sample_sequence_bundle import VerifiedSampleBundle, create_bundle, verify_bundle, _atomic_publish
from .sample_sequence_preview import FrameRegion
from .sample_sequence_project import MAX_ASSET_BYTES, ProjectTrack, SampleProject, SourceIdentity, _sha
from .sample_sequence_tracks import MAX_TRACKS, PlacementRoute
from .sample_slicer import SampleSlice
from .stream_dither import STREAM_TPDF_VERSION
from .streaming import FramePacket
from .wave_stream import WavPacketResult, WavPacketSpec, WavPacketWriter


@dataclass(frozen=True, slots=True)
class InstrumentWavResult:
    archive_sha256: str
    project_sha256: str
    part: str | None
    region: FrameRegion
    wav: WavPacketResult
    settings: ExportSettings
    effective_peak: float
    overrange_samples: int

    def as_dict(self) -> dict:
        return {"protocol": "sonumio-instrument-wav-v1", "archive_sha256": self.archive_sha256,
                "project_sha256": self.project_sha256, "part": self.part,
                "region": [self.region.start, self.region.stop], "output": str(self.wav.path),
                "wav_sha256": self.wav.wav_sha256, "bytes_written": self.wav.bytes_written,
                "sample_rate": self.wav.sample_rate, "frames": self.wav.frames, "channels": self.wav.channels,
                "bits_per_sample": self.wav.bits_per_sample, "effective_peak": self.effective_peak,
                "effective_overrange_samples": self.overrange_samples,
                "clipping_allowed": self.settings.allow_clipping, "headroom_db": self.settings.headroom_db,
                "dither_seed": self.settings.dither_seed,
                "dither_protocol": STREAM_TPDF_VERSION if self.settings.dither_seed is not None else None,
                "source_verified": True, "model_inference": False, "true_peak_measured": False}


def stream_instrument_wav(path: str | Path, bundle: VerifiedInstrumentBundle, *,
                          region: FrameRegion | None = None, part: str | None = None,
                          block_frames: int = 4096, settings: ExportSettings = ExportSettings(),
                          expected_sha256: str | None = None, overwrite: bool = False) -> InstrumentWavResult:
    if type(bundle) is not VerifiedInstrumentBundle or type(settings) is not ExportSettings:
        raise SequenceError("expected verified instrument bundle and export settings")
    if expected_sha256 is not None:
        _sha(expected_sha256)
    prepared = bundle.prepare()
    retained = () if part is None else (part,)
    region = prepared._preflight(region, block_frames, retained)
    quantizer = QuantizationSettings(bits=settings.bits, dither=settings.dither_seed is not None,
                                     seed=settings.dither_seed, headroom_db=settings.headroom_db)
    spec = WavPacketSpec(prepared.compiled.sample_rate, prepared.compiled.channels, region.frames, quantizer)
    peak = 0.
    count = 0
    gain = 10. ** (settings.headroom_db / 20.)
    with WavPacketWriter(path, spec, overwrite=overwrite) as writer:
        position = region.start
        for block in prepared.iter_blocks(region, block_frames=block_frames, retain_parts=retained):
            packet = block.master if part is None else block.parts[part]
            if packet.start_frame != position:
                raise AudioIntegrityError("instrument export packet is not contiguous")
            effective = np.abs(packet.samples.astype(np.float64)) * gain
            local_peak = float(np.max(effective))
            if local_peak > 1. and not settings.allow_clipping:
                raise AudioContractError("instrument output exceeds normalized PCM")
            peak = max(peak, local_peak)
            count += int(np.count_nonzero(effective > 1.))
            writer.push(FramePacket(packet.sample_rate, packet.start_frame - region.start, packet.samples))
            position = packet.stop_frame
        if position != region.stop or writer.frames_written != region.frames:
            raise AudioIntegrityError("incomplete instrument WAV export")
        wav = writer.finish(expected_sha256=expected_sha256)
    return InstrumentWavResult(bundle.archive_sha256, bundle.project.sha256, part, region, wav, settings, peak, count)


@dataclass(frozen=True, slots=True)
class FlattenTrack:
    name: str
    part: str | None = None
    gain: float = 1.

    def __post_init__(self) -> None:
        _label(self.name, "flattened track name")
        if self.part is not None:
            _label(self.part, "instrument part")
        _number(self.gain, "flattened track gain", 0, 1)


@dataclass(frozen=True, slots=True)
class FlattenPlan:
    archive_sha256: str
    tracks: tuple[FlattenTrack, ...]
    region: FrameRegion | None = None
    block_frames: int = 4096
    master_gain: float = 1.
    milli_bpm: int = 120000
    ppq: int = 9600

    def __post_init__(self) -> None:
        _sha(self.archive_sha256)
        if (type(self.tracks) is not tuple or not 1 <= len(self.tracks) <= MAX_TRACKS
                or any(type(track) is not FlattenTrack for track in self.tracks)):
            raise SequenceError("expected bounded flatten track tuple")
        if len({track.name for track in self.tracks}) != len(self.tracks) or len({track.part for track in self.tracks}) != len(self.tracks):
            raise SequenceError("duplicate flattened track or source part")
        if len(self.tracks) > 1 and any(track.part is None for track in self.tracks):
            raise SequenceError("cannot combine instrument master and its component parts")
        if self.region is not None and type(self.region) is not FrameRegion:
            raise SequenceError("expected frame region")
        _integer(self.block_frames, "flatten block frames", 1, MAX_INSTRUMENT_BLOCK)
        _number(self.master_gain, "flatten master gain", 0, 1)
        TempoMap(self.ppq, (TempoPoint(0, self.milli_bpm),))


@dataclass(frozen=True, slots=True)
class FlattenedInstrument:
    project: SampleProject
    sources: Mapping[str, AudioBuffer]
    instrument_sha256: str
    region: FrameRegion

    def verify_render(self) -> dict:
        # The sequencer casts each track contribution to float32 before
        # mixing; compare against that independently specified arithmetic.
        expected = np.zeros((self.project.channels, self.region.frames), dtype=np.float64)
        for track in sorted(self.project.tracks, key=lambda item: item.name):
            expected += (self.sources[track.source].samples.astype(np.float64) * track.gain).astype(np.float32)
        expected *= self.project.gain
        actual = self.project.render(self.sources).audio.samples
        if not np.array_equal(actual, expected.astype(np.float32)):
            raise AudioIntegrityError("flattened instrument playback differs from PCM sum")
        return {"protocol": "sonumio-instrument-flatten-v1", "source_archive_sha256": self.instrument_sha256,
                "region": [self.region.start, self.region.stop], "frames": self.region.frames,
                "tracks": len(self.project.tracks), "sample_values_verified": True,
                "original_note_structure_preserved": False, "original_instrument_master_reconstructed": False,
                "integer_encoding_applied": False}


def flatten_instrument(bundle: VerifiedInstrumentBundle, plan: FlattenPlan) -> FlattenedInstrument:
    if type(bundle) is not VerifiedInstrumentBundle or type(plan) is not FlattenPlan:
        raise SequenceError("expected verified instrument bundle and flatten plan")
    if bundle.archive_sha256 != plan.archive_sha256:
        raise AudioIntegrityError("flatten plan source archive mismatch")
    prepared = bundle.prepare()
    retained = tuple(track.part for track in plan.tracks if track.part is not None)
    region = prepared._preflight(plan.region, plan.block_frames, retained)
    if region.frames * prepared.compiled.channels * 4 > MAX_ASSET_BYTES:
        raise AudioLimitError("flattened asset exceeds existing sequencer source budget")
    tempo = TempoMap(plan.ppq, (TempoPoint(0, plan.milli_bpm),))
    ticks, tail = _clock_geometry(tempo, prepared.compiled.sample_rate, region.frames)
    rendered = prepared.render(region, block_frames=plan.block_frames, retain_parts=retained)
    assets, sources, tracks, placements, routes = [], {}, [], [], []
    for i, track in enumerate(plan.tracks):
        audio = rendered.audio if track.part is None else rendered.parts[track.part]
        identity = SourceIdentity.from_audio(track.name, audio)
        assets.append(identity)
        sources[identity.name] = audio
        tracks.append(ProjectTrack(track.name, identity.name, (SampleSlice(0, audio.frames),), track.gain))
        placement = Placement(f"placement-{i}", "flattened", 0)
        placements.append(placement)
        routes.append(PlacementRoute(placement.name, track.name))
    pattern = Pattern("flattened", ticks, (Step(0, 0, fade_frames=0),))
    sequence = SequencePlan(tempo, ticks, (pattern,), tuple(placements))
    project = SampleProject(sequence, tuple(assets), tuple(tracks), tuple(routes),
                            prepared.compiled.channels, plan.master_gain, tail)
    result = FlattenedInstrument(project, MappingProxyType(sources), bundle.archive_sha256, region)
    result.verify_render()
    return result


def publish_flattened(path: str | Path, bundle: VerifiedInstrumentBundle, plan: FlattenPlan, *,
                      expected_sha256: str | None = None, overwrite: bool = False) -> VerifiedSampleBundle:
    result = flatten_instrument(bundle, plan)
    data = create_bundle(result.project, result.sources)
    verified = verify_bundle(data, expected_sha256=expected_sha256)
    _atomic_publish(Path(path), data, suffix=".zip", overwrite=overwrite)
    return verified
