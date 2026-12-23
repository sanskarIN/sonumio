"""Opt-in strict streaming WAVE adapter for the procedural score CLI."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .contracts import check_audio
from .errors import AudioContractError
from .hashing import strict_sha256
from .polyphonic_synthesis import MAX_BLOCK, SynthesisError, integer
from .wave_stream import ExactWavStreamSpec, WavPacketWriter


# WavPacketWriter uses the conventional 2**23 integer scale. The original
# score encoder instead uses 2**23-1 before rounding. This exactly
# representable ratio adapts to the existing scale without extra rounding
# at quantizer ties. Do not apply to PCM16 or Float32.
PCM24_LEGACY_GAIN = 8388607 / 8388608
_QUANTIZATION = {
    "pcm16": "signed16-fullscale-round-even",
    "pcm24": "score-symmetric-signed24-round-even",
    "float32": "ieee-binary32-little-endian",
}


def _packet(renderer, block: np.ndarray, frames_so_far: int,
            max_block: int, channels: int, encoding: str) -> np.ndarray:
    if (not isinstance(block, np.ndarray) or block.ndim != 2
            or block.shape[1] != channels or not 1 <= block.shape[0] <= max_block):
        raise SynthesisError("score renderer returned invalid frame-major WAV block")
    if renderer.position != frames_so_far + block.shape[0]:
        raise SynthesisError("score renderer did not advance by its WAV block length")
    channel_first = block.T
    # The PCM24 compatibility gain must not mask an illegal original peak.
    if encoding == "pcm24":
        check_audio(channel_first, allow_overrange=False)
        return channel_first.astype(np.float64, copy=False) * PCM24_LEGACY_GAIN
    return channel_first


def _completed_report(renderer, encoding: str) -> dict:
    settings = renderer.settings
    report = {
        "protocol": "sonumio-polyphonic-render-v1",
        "model_inference": False,
        "sample_rate": settings.sample_rate,
        "channels": settings.channels,
        "frames": renderer.frames,
        "duration_seconds": renderer.frames / settings.sample_rate,
        "seed": settings.seed,
        "gain_mode": settings.gain_mode,
        "mix_gain": renderer.mix_gain,
        "bandlimit_mode": settings.bandlimit_mode,
        "wav_format": encoding,
        "wav_transport": "exact-frame-stream-v1",
        "quantization": _QUANTIZATION[encoding],
        **renderer.stats.summary(),
    }
    reverb_receipt = getattr(renderer, "post_mix_reverb_receipt", None)
    if reverb_receipt is not None:
        report["post_mix_reverb"] = reverb_receipt()
    return report


def stream_score_wav(renderer, destination: Path, *, encoding: str,
                     block_frames: int = 4096, expected_sha256: str | None = None,
                     overwrite: bool = False) -> dict:
    """Publish exact-frame PCM16, legacy-compatible PCM24, or IEEE Float32.

    The renderer yields one bounded frame-major block at a time. This
    adapter changes neither score timing nor the original renderer. All
    renderer checks and the optional digest must pass before publication.
    """
    integer(block_frames, "block_frames", 1, MAX_BLOCK)
    if renderer.position != 0:
        raise SynthesisError("streaming WAV export requires a fresh score renderer")
    try:
        if expected_sha256 is not None:
            strict_sha256(expected_sha256)
        spec = ExactWavStreamSpec(
            renderer.settings.sample_rate, renderer.settings.channels, renderer.frames, encoding,
        )
        with WavPacketWriter(destination, spec, overwrite=overwrite) as writer:
            for block in renderer.blocks(block_frames):
                start = writer.frames_written
                samples = _packet(renderer, block, start, block_frames, spec.channels, encoding)
                writer.push_samples(start, samples)
            if renderer.position != spec.frames or writer.frames_written != spec.frames:
                raise SynthesisError("streaming score did not produce its declared WAV frame count")
            report = _completed_report(renderer, encoding)
            result = writer.finish(expected_sha256=expected_sha256)
    except (AudioContractError, OSError) as exc:
        raise SynthesisError(f"streaming score WAV export failed: {exc}") from exc
    return {
        **report, "bits": result.bits_per_sample, "sha256": result.wav_sha256,
        "bytes_written": result.bytes_written,
    }
