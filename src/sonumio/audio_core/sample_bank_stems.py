"""Exact-clock source stems captured from the bank's shared render pass.

Before PCM allocation, retaining stems has a separate aggregate budget.
The unquantized master is reconstructed from source-ID ordered float32
stems using the same float64 accumulation protocol as the bank renderer.
Encoded integer WAV stems are independently quantized; their decoded sum
is explicitly measured against the decoded master, not claimed identical.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256

import numpy as np

from .contracts import AudioBuffer, AudioLayout, AudioSpec, make_buffer
from .dither import QuantizationSettings
from .hashing import digest_audio
from .sample_bank import (
    BankRenderPins, BankRenderResult, SampleBank, SourceMixReport,
    MAX_BANK_SOURCES, MAX_BANK_OUTPUT_BYTES, _render_bank, compile_bank,
)
from .sample_bank_project import LoadedProject, project_sha256
from .sample_bank_sequence import Arrangement, SequenceError, SequenceLimitError, identifier, integer
from .sample_bank_sequence_io import canonical_bytes, validate_digest
from .waveio import decode_wav_bytes, encode_wav_bytes

MAX_STEM_PCM_BYTES = 32 * 1024 * 1024
MAX_STEM_WAV_BYTES = MAX_STEM_PCM_BYTES + (MAX_BANK_SOURCES + 1) * 45


def _peak(audio):
    return float(np.max(np.abs(audio.samples)))


def _rms(audio):
    return float(np.sqrt(np.mean(audio.samples.astype(np.float64) ** 2)))


def _error_metrics(value):
    return {
        "peak": float(np.max(np.abs(value))),
        "rms": float(np.sqrt(np.mean(value.astype(np.float64) ** 2))),
    }


@dataclass(frozen=True, slots=True)
class BankStem:
    source_id: str
    audio: AudioBuffer
    trigger_count: int
    peak_polyphony: int

    def __post_init__(self):
        identifier(self.source_id, "stem source ID")
        if not isinstance(self.audio, AudioBuffer):
            raise SequenceError("Expected immutable stem PCM")
        if self.audio.channels not in (1, 2) or self.audio.spec.layout != AudioLayout.for_channels(self.audio.channels):
            raise SequenceError("Stem requires canonical mono or stereo layout")
        integer(self.trigger_count, "stem trigger count", 0, 2048)
        integer(self.peak_polyphony, "stem polyphony", 0, 64)
        if self.peak_polyphony > self.trigger_count:
            raise SequenceError("Stem polyphony exceeds its trigger count")
        if self.trigger_count == 0 and np.any(self.audio.samples):
            raise SequenceError("Inactive stem must be silent")

    @property
    def pcm_sha256(self):
        return digest_audio(self.audio)

    def record(self):
        return {
            "source_id": self.source_id,
            "pcm_sha256": self.pcm_sha256,
            "sample_rate": self.audio.sample_rate,
            "frames": self.audio.frames,
            "channels": self.audio.channels,
            "trigger_count": self.trigger_count,
            "peak_polyphony": self.peak_polyphony,
            "peak": _peak(self.audio),
            "rms": _rms(self.audio),
        }


def reconstruct_master(stems: tuple[BankStem, ...], spec: AudioSpec) -> AudioBuffer:
    """Reassemble compatible immutable stems using deterministic ordered sum."""
    if not isinstance(spec, AudioSpec) or spec.dtype != "float32":
        raise SequenceError("Expected canonical output audio spec")
    if spec.channels not in (1, 2) or spec.layout != AudioLayout.for_channels(spec.channels):
        raise SequenceError("Expected canonical mono or stereo output layout")
    if spec.byte_count > MAX_BANK_OUTPUT_BYTES:
        raise SequenceLimitError("Stem output exceeds bank PCM budget")
    if type(stems) is not tuple or len(stems) > MAX_BANK_SOURCES:
        raise SequenceError("Expected bounded immutable stem tuple")
    if any(type(stem) is not BankStem or stem.audio.spec != spec for stem in stems):
        raise SequenceError("All stems must share the exact output clock and layout")
    if len({stem.source_id for stem in stems}) != len(stems):
        raise SequenceError("Duplicate stem source IDs")
    if (len(stems) + 1) * spec.byte_count > MAX_STEM_PCM_BYTES:
        raise SequenceLimitError("Stem reconstruction exceeds retained PCM budget")
    output = np.zeros((spec.channels, spec.frames), dtype=np.float64)
    for stem in sorted(stems, key=lambda value: value.source_id):
        output += stem.audio.samples
    if not np.isfinite(output).all() or np.max(np.abs(output)) > np.finfo(np.float32).max:
        raise SequenceLimitError("Stem sum exceeds finite PCM range")
    return make_buffer(output.astype(np.float32), spec.sample_rate, layout=spec.layout,
                       source_note="exact source-ordered stem reconstruction")


@dataclass(frozen=True, slots=True)
class BankStemsResult:
    master: BankRenderResult
    stems: tuple[BankStem, ...]
    include_silent: bool

    def receipt(self):
        data = {
            "schema": "sonumio-sample-bank-stems-v1",
            "master": self.master.receipt(),
            "stems": [stem.record() for stem in self.stems],
            "include_silent": self.include_silent,
            "sum_protocol": "source-id-ordered-float64-to-float32-v1",
            "exact_unquantized_reconstruction": True,
            "model_inference": False,
        }
        data["receipt_sha256"] = sha256(canonical_bytes(data)).hexdigest()
        return data


def render_bank_stems(bank: SampleBank, arrangement: Arrangement, *,
                      pins: BankRenderPins | None = None,
                      include_silent: bool = True) -> BankStemsResult:
    if type(include_silent) is not bool:
        raise SequenceError("include_silent must be boolean")
    schedule = compile_bank(bank, arrangement)
    clock = schedule.clock
    spec = AudioSpec(clock.sample_rate, AudioLayout.for_channels(clock.channels), clock.output_frames)
    active = {bank.slices[event.slice_index].source_id for event in clock.triggers}
    count = len(bank.sources) if include_silent else len(active)
    if (count + 1) * spec.byte_count > MAX_STEM_PCM_BYTES:
        raise SequenceLimitError("Retained source stems exceed aggregate PCM budget")
    captured = {}

    def capture(source_id, audio, report: SourceMixReport):
        if source_id in captured or source_id not in active:
            raise RuntimeError("Unexpected duplicate or inactive stem capture")
        if audio.spec != spec:
            # The single-source sampler may preserve custom mono labels.
            # A bank stem always uses the master's explicit standard layout.
            audio = make_buffer(audio.samples, spec.sample_rate, layout=spec.layout,
                                source_note="canonical bank stem")
        stem = BankStem(source_id, audio, report.trigger_count, report.peak_polyphony)
        if stem.pcm_sha256 != report.mixed_pcm_sha256:
            raise RuntimeError("Captured stem disagrees with source mix receipt")
        captured[source_id] = stem

    master = _render_bank(bank, arrangement, pins=pins, capture=capture)
    if set(captured) != active:
        raise RuntimeError("Missing active source stem")
    if include_silent:
        silent = None
        for source in bank.sources:
            if source.id not in captured:
                if silent is None:
                    silent = make_buffer(np.zeros((spec.channels, spec.frames), dtype=np.float32),
                                         spec.sample_rate, layout=spec.layout)
                captured[source.id] = BankStem(source.id, silent, 0, 0)
    stems = tuple(captured[key] for key in sorted(captured))
    reconstructed = reconstruct_master(stems, spec)
    if digest_audio(reconstructed) != master.output_pcm_sha256:
        raise RuntimeError("Stem reconstruction differs from original bank master")
    return BankStemsResult(master, stems, include_silent)


def stem_dither_seed(master_seed: int | None, source_id: str) -> int | None:
    identifier(source_id, "stem source ID")
    if master_seed is None:
        return None
    integer(master_seed, "master dither seed", 0, 2**32 - 1)
    payload = f"sonumio-bank-stem-dither-v1:{master_seed}:{source_id}".encode("ascii")
    return int.from_bytes(sha256(payload).digest()[:4], "big")


@dataclass(frozen=True, slots=True)
class EncodedStem:
    source_id: str | None
    wav: bytes
    decoded: AudioBuffer
    record: dict


def encode_stem(audio: AudioBuffer, settings: QuantizationSettings, *,
                source_id: str | None = None) -> EncodedStem:
    if not isinstance(audio, AudioBuffer) or not isinstance(settings, QuantizationSettings):
        raise SequenceError("Expected PCM buffer and quantization settings")
    if source_id is not None:
        identifier(source_id, "stem source ID")
    if settings.headroom_db != 0:
        raise SequenceError("Stem export requires zero headroom_db; apply gain explicitly before quantization")
    if _peak(audio) > 1:
        raise SequenceError("Stem exceeds normalized PCM range; lower source or master gain")
    wav = encode_wav_bytes(audio, settings=settings)
    decoded = decode_wav_bytes(wav)
    difference = decoded.samples.astype(np.float64) - audio.samples
    record = {
        "role": "master" if source_id is None else "stem",
        "source_id": source_id,
        "sample_rate": audio.sample_rate,
        "channels": audio.channels,
        "frames": audio.frames,
        "bits": settings.bits,
        "dither_seed": settings.seed if settings.dither else None,
        "wav_bytes": len(wav),
        "wav_sha256": sha256(wav).hexdigest(),
        "pre_encoding_pcm_sha256": digest_audio(audio),
        "decoded_pcm_sha256": digest_audio(decoded),
        "quantization_error": _error_metrics(difference),
    }
    return EncodedStem(source_id, wav, decoded, record)


@dataclass(frozen=True, slots=True)
class EncodedStemProject:
    master: EncodedStem
    stems: tuple[EncodedStem, ...]
    receipt: dict


def quantized_reconstruction_error(master: AudioBuffer,
                                   stems: tuple[EncodedStem, ...]) -> dict:
    """Measure decoded stem sum versus decoded master without clipping."""
    if not isinstance(master, AudioBuffer) or type(stems) is not tuple:
        raise SequenceError("Expected decoded master and encoded stem tuple")
    if len(stems) > MAX_BANK_SOURCES or any(type(stem) is not EncodedStem for stem in stems):
        raise SequenceError("Invalid encoded stem collection")
    if any(stem.source_id is None or stem.decoded.spec != master.spec for stem in stems):
        raise SequenceError("Decoded stems must match master geometry and have source IDs")
    if len({stem.source_id for stem in stems}) != len(stems):
        raise SequenceError("Duplicate encoded stem source ID")
    if (len(stems) + 1) * master.spec.byte_count > MAX_STEM_PCM_BYTES:
        raise SequenceLimitError("Decoded stem mix exceeds memory budget")
    total = np.zeros(master.samples.shape, dtype=np.float64)
    for stem in sorted(stems, key=lambda value: value.source_id):
        total += stem.decoded.samples
    difference = total - master.samples
    return {
        "sum_peak": float(np.max(np.abs(total))),
        "sum_exceeds_normalized_range": bool(np.any(np.abs(total) > 1)),
        "difference": _error_metrics(difference),
        "exact_decoded_reconstruction": bool(np.all(difference == 0)),
    }


def render_project_stems(loaded: LoadedProject, *, pins: BankRenderPins | None = None,
                         include_silent: bool = True,
                         expected_master_wav_sha256: str | None = None) -> EncodedStemProject:
    if type(loaded) is not LoadedProject:
        raise SequenceError("Expected LoadedProject")
    if expected_master_wav_sha256 is not None:
        validate_digest(expected_master_wav_sha256)
    result = render_bank_stems(loaded.bank, loaded.project.arrangement,
                               pins=pins, include_silent=include_silent)
    fmt = loaded.project.format
    master = encode_stem(result.master.audio, fmt.settings())
    if expected_master_wav_sha256 is not None and master.record["wav_sha256"] != expected_master_wav_sha256:
        raise SequenceError("Stem project master WAV SHA-256 mismatch")
    encoded = []
    for stem in result.stems:
        seed = stem_dither_seed(fmt.dither_seed, stem.source_id)
        settings = QuantizationSettings(bits=fmt.bits, dither=seed is not None, seed=seed)
        encoded.append(encode_stem(stem.audio, settings, source_id=stem.source_id))
    stems = tuple(encoded)
    if len(master.wav) + sum(len(stem.wav) for stem in stems) > MAX_STEM_WAV_BYTES:
        raise SequenceLimitError("Encoded stem payload exceeds archive budget")
    receipt = {
        "schema": "sonumio-sample-bank-stem-export-v1",
        "project_bytes_sha256": loaded.input_sha256,
        "project_sha256": project_sha256(loaded.project),
        "sources": list(loaded.source_records),
        "format": fmt.record(),
        "render": result.receipt(),
        "master": master.record,
        "stems": [stem.record for stem in stems],
        "decoded_reconstruction": quantized_reconstruction_error(master.decoded, stems),
        "source_audio_verified": True,
        "audio_rendered": True,
    }
    receipt["receipt_sha256"] = sha256(canonical_bytes(receipt)).hexdigest()
    return EncodedStemProject(master, stems, receipt)
