"""Bounded mixer WAV output and waveform inspection.

Reuse Sonumio's existing atomic WavPacketWriter and streaming TPDF protocol.
A region's causal warmup does not consume export dither samples. Only the
selected post-fader node is materialized per block; output publication
happens after exact frame coverage, level policy and optional hash checks.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .dither import QuantizationSettings
from .errors import AudioContractError, AudioIntegrityError, AudioLimitError
from .sample_mix_io import MixRecipe
from .sample_mix_render import PreparedMix, inspect_mix
from .sample_preview_export import ExportSettings
from .sample_preview_waveform import WaveformAccumulator, WaveformPlan, WaveformReport, MAX_TOTAL_BIN_CHANNELS
from .sample_sequence import SequenceError
from .sample_sequence_bundle import VerifiedSampleBundle
from .sample_sequence_project import _sha
from .stream_dither import STREAM_TPDF_VERSION
from .streaming import FramePacket
from .wave_stream import WavPacketResult, WavPacketSpec, WavPacketWriter


def _bound(bundle: VerifiedSampleBundle, recipe: MixRecipe) -> None:
    if type(bundle) is not VerifiedSampleBundle or type(recipe) is not MixRecipe:
        raise SequenceError("expected verified bundle and mix recipe")
    if bundle.archive_sha256 != recipe.bundle_sha256:
        raise AudioIntegrityError("stream mix source digest mismatch")


def _selected(bundle: VerifiedSampleBundle, recipe: MixRecipe, node: str | None) -> PreparedMix:
    _bound(bundle, recipe)
    # Validate the original recipe before narrowing its requested output
    # set. The selected node must already be one of the authored outputs.
    inspect_mix(bundle.project, recipe.graph, recipe.options)
    if node is not None and (type(node) is not str or node not in recipe.options.retain_nodes):
        raise SequenceError("streamed node must be declared in recipe retain_nodes")
    options = replace(recipe.options, retain_nodes=() if node is None else (node,))
    return PreparedMix(bundle.project, bundle.sources, recipe.graph, options)


@dataclass(frozen=True, slots=True)
class MixStreamResult:
    bundle_sha256: str
    recipe_sha256: str
    node: str | None
    wav: WavPacketResult
    meter: WaveformReport
    settings: ExportSettings
    effective_peak: float
    effective_overrange_samples: int
    block_count: int

    def as_dict(self) -> dict:
        return {"protocol": "sonumio-causal-mix-stream-v1", "bundle_sha256": self.bundle_sha256,
                "recipe_sha256": self.recipe_sha256, "node": self.node,
                "output": str(self.wav.path), "wav_sha256": self.wav.wav_sha256,
                "bytes_written": self.wav.bytes_written, "sample_rate": self.wav.sample_rate,
                "frames": self.wav.frames, "channels": self.wav.channels,
                "bits_per_sample": self.wav.bits_per_sample, "headroom_db": self.settings.headroom_db,
                "dither_seed": self.settings.dither_seed,
                "dither_protocol": STREAM_TPDF_VERSION if self.settings.dither_seed is not None else None,
                "clipping_allowed": self.settings.allow_clipping, "effective_peak": self.effective_peak,
                "effective_overrange_samples": self.effective_overrange_samples,
                "render_blocks": self.block_count, "waveform": self.meter.as_dict(include_bins=False),
                "source_mutated": False, "true_peak_measured": False,
                "sample_overrange_policy_applied_before_dither": True}


def stream_mix_wav(path: str | Path, bundle: VerifiedSampleBundle, recipe: MixRecipe,
                   settings: ExportSettings = ExportSettings(), *, node: str | None = None,
                   expected_sha256: str | None = None, overwrite: bool = False) -> MixStreamResult:
    if type(settings) is not ExportSettings or type(overwrite) is not bool:
        raise SequenceError("invalid stream mix settings")
    if expected_sha256 is not None:
        _sha(expected_sha256)
    prepared = _selected(bundle, recipe, node)
    project, region = prepared.project, prepared.options.region
    quantization = QuantizationSettings(bits=settings.bits, dither=settings.dither_seed is not None,
                                        seed=settings.dither_seed, headroom_db=settings.headroom_db)
    spec = WavPacketSpec(project.sample_rate, project.channels, region.frames, quantization)
    meter = WaveformAccumulator(project.sample_rate, project.channels, WaveformPlan(region, 1))
    gain = 10 ** (settings.headroom_db / 20)
    overrange = 0
    peak = 0.
    blocks = 0
    with WavPacketWriter(path, spec, overwrite=overwrite) as writer:
        position = region.start
        for block in prepared.blocks():
            if block.region.start != position:
                raise AudioIntegrityError("noncontiguous streamed mix")
            audio = block.audio if node is None else block.nodes[0][1]
            effective = np.abs(audio.samples.astype(np.float64)) * gain
            local_peak = float(np.max(effective))
            if local_peak > 1. and not settings.allow_clipping:
                raise AudioContractError("stream mix exceeds normalized PCM; reduce gain or allow clipping explicitly")
            peak = max(peak, local_peak)
            overrange += int(np.count_nonzero(effective > 1.))
            meter.push(position, audio)
            writer.push(FramePacket(audio.sample_rate, position - region.start, audio.samples))
            position = block.region.stop
            blocks += 1
        if position != region.stop or writer.frames_written != region.frames:
            raise AudioIntegrityError("incomplete streamed mix")
        report = meter.finish()
        wav = writer.finish(expected_sha256=expected_sha256)
    return MixStreamResult(bundle.archive_sha256, recipe.sha256, node, wav, report, settings, peak, overrange, blocks)


@dataclass(frozen=True, slots=True)
class MixWaveforms:
    recipe_sha256: str
    bundle_sha256: str
    master: WaveformReport
    nodes: tuple[tuple[str, WaveformReport], ...]

    def as_dict(self, *, include_bins: bool = True) -> dict:
        return {"protocol": "sonumio-mix-waveforms-v1", "recipe_sha256": self.recipe_sha256,
                "bundle_sha256": self.bundle_sha256, "master": self.master.as_dict(include_bins=include_bins),
                "nodes": {name: report.as_dict(include_bins=include_bins) for name, report in self.nodes},
                "stage": "post-fader", "source_mutated": False, "model_inference": False}


def inspect_mix_waveforms(bundle: VerifiedSampleBundle, recipe: MixRecipe, bins: int) -> MixWaveforms:
    _bound(bundle, recipe)
    project, options = bundle.project, recipe.options
    plan = WaveformPlan(options.region, bins)
    if bins * (1 + len(options.retain_nodes)) * project.channels > MAX_TOTAL_BIN_CHANNELS:
        raise AudioLimitError("mix waveform bin-channel budget exceeded")
    prepared = PreparedMix(project, bundle.sources, recipe.graph, options)
    master = WaveformAccumulator(project.sample_rate, project.channels, plan)
    nodes = {name: WaveformAccumulator(project.sample_rate, project.channels, plan) for name in options.retain_nodes}
    for block in prepared.blocks():
        master.push(block.region.start, block.audio)
        for name, audio in block.nodes:
            nodes[name].push(block.region.start, audio)
    return MixWaveforms(recipe.sha256, bundle.archive_sha256, master.finish(),
                        tuple((name, meter.finish()) for name, meter in nodes.items()))
