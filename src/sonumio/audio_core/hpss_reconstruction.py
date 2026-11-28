"""Reconstruction audits of *verified* HPSS stem packages.

The archive alone does not prove its claimed recording provenance. This tool
accepts an independently decoded AudioBuffer, verifies its canonical float32
content digest, checks the bundled WAV members, and measures the actual
integer-PCM-recombined residual against the original. No files are extracted
or written. These are numerical diagnostics, not listening-quality scores.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math

import numpy as np

from .contracts import AudioBuffer
from .errors import AudioContractError, AudioIntegrityError, AudioLimitError
from .hashing import digest_audio
from .hpss_bundle import _read_zip, inspect_hpss_bundle, MAX_SAMPLES

MAX_RECONSTRUCTION_SAMPLES = min(MAX_SAMPLES, 3_000_000)


@dataclass(frozen=True, slots=True)
class HpssChannelError:
    channel: int
    source_peak: float
    sum_peak: float
    source_rms: float
    sum_rms: float
    error_peak: float
    error_rms: float
    correlation: float
    relative_error_rms: float
    source_energy: float
    harmonic_energy: float
    percussive_energy: float

    def as_dict(self):
        return asdict(self)


@dataclass(frozen=True, slots=True)
class HpssReconstructionAudit:
    archive_sha256: str
    source_audio_sha256: str
    reconstructed_audio_sha256: str
    channels: int
    frames: int
    sample_rate: int
    output_bits: int
    total_error_peak: float
    total_error_rms: float
    worst_channel_correlation: float
    channel_errors: tuple[HpssChannelError, ...]
    source_matches_pinned_digest: bool = True
    protocol: str = "sonumio-hpss-quantized-reconstruction-audit-v1"

    def as_dict(self):
        result = asdict(self)
        result.update({
            "source_matches_pinned_digest": True,
            "note": "Numerical quantized PCM reassembly only; does not measure listening quality",
            "model_inference": False,
            "perfect_source_separation_claimed": False,
            "license_or_signature_verified": False,
            "source_modified": False,
            "archive_modified": False,
        })
        return result


def _correlation(source: np.ndarray, total: np.ndarray) -> float:
    """Cosine similarity with explicit silent/single-silent conventions."""
    a = float(np.sum(source * source, dtype=np.float64))
    b = float(np.sum(total * total, dtype=np.float64))
    if a == 0 and b == 0:
        return 1.0
    if a == 0 or b == 0:
        return 0.0
    value = float(np.sum(source * total, dtype=np.float64)) / math.sqrt(a*b)
    return float(np.clip(value, -1., 1.))


def audit_hpss_reconstruction(raw: bytes, original: AudioBuffer, *,
                              expected_archive_sha256: str | None = None,
                              maximum_samples: int = MAX_RECONSTRUCTION_SAMPLES,
                              ) -> HpssReconstructionAudit:
    if not isinstance(original, AudioBuffer):
        raise AudioContractError("Expected validated original decoded AudioBuffer")
    if type(maximum_samples) is not int or not 1 <= maximum_samples <= MAX_RECONSTRUCTION_SAMPLES:
        raise AudioContractError("Invalid HPSS audit output sample budget")
    if original.channels * original.frames > maximum_samples:
        raise AudioLimitError("HPSS audit exceeds output sample budget")
    receipt = inspect_hpss_bundle(raw, expected_sha256=expected_archive_sha256)
    if (receipt.sample_rate != original.sample_rate
            or receipt.channels != original.channels
            or receipt.frames != original.frames):
        raise AudioIntegrityError("Source/audio stem clock or geometry differs")
    source_digest = digest_audio(original)
    if source_digest != receipt.source_audio_sha256:
        raise AudioIntegrityError("Source decoded audio does not match package pin")
    _, harmonic_bytes, percussive_bytes = _read_zip(raw)
    from .waveio import decode_wav_bytes
    harmonic = decode_wav_bytes(harmonic_bytes, source_note="verified HPSS harmonic PCM")
    percussive = decode_wav_bytes(percussive_bytes, source_note="verified HPSS percussive PCM")
    for part in (harmonic, percussive):
        if (part.sample_rate != original.sample_rate
                or part.channels != original.channels
                or part.frames != original.frames):
            raise AudioIntegrityError("Decoded HPSS components have incompatible geometry")
    source = original.samples.astype(np.float64)
    h = harmonic.samples.astype(np.float64)
    p = percussive.samples.astype(np.float64)
    combined = h+p
    error = combined-source
    if not np.isfinite(error).all() or not np.isfinite(combined).all():
        raise AudioIntegrityError("Nonfinite values in HPSS quantized reassembly")
    channel_rows = []
    for channel in range(original.channels):
        a = source[channel]
        b = combined[channel]
        delta = error[channel]
        energy = float(np.sum(a*a, dtype=np.float64))
        erms = float(np.sqrt(np.mean(delta*delta, dtype=np.float64)))
        arms = float(np.sqrt(np.mean(a*a, dtype=np.float64)))
        channel_rows.append(HpssChannelError(
            channel=channel,
            source_peak=float(np.max(np.abs(a))),
            sum_peak=float(np.max(np.abs(b))),
            source_rms=arms,
            sum_rms=float(np.sqrt(np.mean(b*b, dtype=np.float64))),
            error_peak=float(np.max(np.abs(delta))),
            error_rms=erms,
            correlation=_correlation(a,b),
            relative_error_rms=erms/max(arms, 1e-12),
            source_energy=energy,
            harmonic_energy=float(np.sum(h[channel]*h[channel], dtype=np.float64)),
            percussive_energy=float(np.sum(p[channel]*p[channel], dtype=np.float64)),
        ))
    # Do not claim bit-identical reconstruction: the two stems have each been
    # quantized separately, with optional independent TPDF dither streams.
    pcm = combined.astype("<f4", copy=False).tobytes(order="C")
    return HpssReconstructionAudit(
        archive_sha256=receipt.archive_sha256,
        source_audio_sha256=source_digest,
        reconstructed_audio_sha256=hashlib.sha256(pcm).hexdigest(),
        channels=original.channels,
        frames=original.frames,
        sample_rate=original.sample_rate,
        output_bits=receipt.bits_per_sample,
        total_error_peak=float(np.max(np.abs(error))),
        total_error_rms=float(np.sqrt(np.mean(error*error, dtype=np.float64))),
        worst_channel_correlation=min(row.correlation for row in channel_rows),
        channel_errors=tuple(channel_rows),
    )
