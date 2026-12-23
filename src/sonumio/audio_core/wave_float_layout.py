"""Fixed IEEE binary32 RIFF layout. Private, standard-library only."""
from __future__ import annotations

import struct


FLOAT32_HEADER_BYTES = 58
_FLOAT32_FORMAT_TAG = 3
_UINT32_MAX = (1 << 32) - 1


def float32_header(sample_rate: int, channels: int, frames: int) -> bytes:
    """Header for normalized, little-endian, mono/stereo IEEE Float32 WAVE.

    Include a WAVEFORMATEX fmt payload (cbSize=0) and the non-PCM fact
    chunk. dwSampleLength is frames per channel, not interleaved samples.
    """
    if (type(channels) is not int or channels not in (1, 2)
            or type(sample_rate) is not int or sample_rate <= 0
            or type(frames) is not int or frames <= 0):
        raise ValueError("invalid Float32 WAVE geometry")
    align = 4 * channels
    data_bytes = align * frames
    riff_bytes = FLOAT32_HEADER_BYTES - 8 + data_bytes
    byte_rate = sample_rate * align
    if max(data_bytes, riff_bytes, byte_rate, frames) > _UINT32_MAX:
        raise ValueError("Float32 geometry exceeds classic RIFF field width")
    return (
        b"RIFF" + struct.pack("<I", riff_bytes) + b"WAVE"
        + b"fmt " + struct.pack(
            "<IHHIIHHH", 18, _FLOAT32_FORMAT_TAG, channels, sample_rate,
            byte_rate, align, 32, 0,
        )
        + b"fact" + struct.pack("<II", 4, frames)
        + b"data" + struct.pack("<I", data_bytes)
    )
