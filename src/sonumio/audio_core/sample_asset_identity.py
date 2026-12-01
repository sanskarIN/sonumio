"""Shared canonical PCM identities and bounded JSON metadata for local audio projects.

This module has no dependency on the sequencer renderer or its slice model.
The existing sample-project API re-exports these names for compatibility.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import struct

import numpy as np

from .contracts import AudioBuffer, AudioLayout, AudioSpec
from .errors import AudioIntegrityError, AudioLimitError
from .sample_sequence import SequenceError, _integer, _label
from .sample_sequence_io import _invalid_constant, _unique_object

PCM_PROTOCOL = "sonumio-canonical-f32le-v1"
MAX_PROJECT_JSON = 6 * 1024 * 1024
MAX_ASSET_BYTES = 24 * 1024 * 1024


def _sha(value: str) -> None:
    if (type(value) is not str or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)):
        raise SequenceError("expected lowercase SHA256")


def _json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("ascii")


def _decode(data: bytes) -> object:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_PROJECT_JSON:
        raise SequenceError("project manifest exceeds byte bounds or is empty")
    try:
        return json.loads(data.decode("utf-8"), object_pairs_hook=_unique_object,
                          parse_constant=_invalid_constant)
    except SequenceError:
        raise
    except (ValueError, RecursionError) as exc:
        raise SequenceError("invalid project JSON") from exc


def _pcm_identity(spec: AudioSpec, payload: bytes) -> str:
    header = _json({"protocol": PCM_PROTOCOL, "sample_rate": spec.sample_rate,
                    "frames": spec.frames, "layout": asdict(spec.layout)})
    digest = hashlib.sha256()
    digest.update(struct.pack("<I", len(header)))
    digest.update(header)
    digest.update(payload)
    return digest.hexdigest()


def pcm_bytes(audio: AudioBuffer) -> bytes:
    """Serialize immutable channel-first PCM independently of host endianness."""
    if not isinstance(audio, AudioBuffer) or audio.channels not in (1, 2):
        raise SequenceError("expected mono or stereo AudioBuffer")
    if audio.spec.byte_count > MAX_ASSET_BYTES:
        raise AudioLimitError("sample asset exceeds portable byte budget")
    return audio.samples.astype("<f4", copy=False).tobytes(order="C")


@dataclass(frozen=True, slots=True)
class SourceIdentity:
    name: str
    sample_rate: int
    frames: int
    channels: int
    sha256: str

    def __post_init__(self) -> None:
        _label(self.name, "source identity")
        _integer(self.channels, "source channels", 1, 2)
        _sha(self.sha256)
        if self.spec.byte_count > MAX_ASSET_BYTES:
            raise AudioLimitError("sample asset exceeds portable byte budget")

    @property
    def spec(self) -> AudioSpec:
        return AudioSpec(self.sample_rate, AudioLayout.for_channels(self.channels), self.frames)

    @classmethod
    def from_audio(cls, name: str, audio: AudioBuffer) -> SourceIdentity:
        payload = pcm_bytes(audio)
        if audio.spec.layout != AudioLayout.for_channels(audio.channels):
            raise SequenceError("portable assets require standard mono/stereo layout")
        return cls(name, audio.sample_rate, audio.frames, audio.channels,
                   _pcm_identity(audio.spec, payload))

    def verify(self, audio: AudioBuffer) -> None:
        actual = self.from_audio(self.name, audio)
        if actual != self:
            raise AudioIntegrityError(f"source identity mismatch: {self.name}")

    def decode(self, payload: bytes) -> AudioBuffer:
        if type(payload) is not bytes or len(payload) != self.spec.byte_count:
            raise AudioIntegrityError(f"source byte count mismatch: {self.name}")
        if _pcm_identity(self.spec, payload) != self.sha256:
            raise AudioIntegrityError(f"source PCM digest mismatch: {self.name}")
        data = np.frombuffer(payload, dtype="<f4").reshape(self.channels, self.frames)
        return AudioBuffer(data.astype(np.float32, copy=False), self.spec,
                           source_note="verified portable sample asset")
