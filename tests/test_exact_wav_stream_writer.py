from hashlib import sha256
from io import BytesIO
import struct
import wave

import numpy as np
import pytest

from sonumio.audio_core.errors import AudioContractError, AudioFormatError, AudioIntegrityError, AudioLimitError
from sonumio.audio_core.streaming import FramePacket
from sonumio.audio_core.wave_stream import (
    MAX_STREAM_PACKET_FRAMES, ExactWavStreamResult, ExactWavStreamSpec,
    WavPacketSpec, WavPacketWriter,
)


def publish(destination, samples, encoding, partitions):
    spec = ExactWavStreamSpec(24000, samples.shape[0], samples.shape[1], encoding)
    with WavPacketWriter(destination, spec, overwrite=True) as writer:
        start = 0
        for width in partitions:
            writer.push_samples(start, samples[:, start:start+width])
            start += width
        result = writer.finish()
    return destination.read_bytes(), result


def chunks(blob):
    assert blob[:4] == b"RIFF" and blob[8:12] == b"WAVE"
    assert int.from_bytes(blob[4:8], "little") == len(blob) - 8
    cursor = 12
    out = []
    while cursor < len(blob):
        kind = blob[cursor:cursor+4]
        count = int.from_bytes(blob[cursor+4:cursor+8], "little")
        start = cursor + 8
        end = start + count
        assert end + (count % 2) <= len(blob)
        if count % 2:
            assert blob[end] == 0
        out.append((kind, blob[start:end]))
        cursor = end + (count % 2)
    assert cursor == len(blob)
    return out


@pytest.mark.parametrize(("fmt", "width", "integer_codes"), [
    ("pcm16", 2, [-32768, -16384, 0, 16384, 32767]),
    ("pcm24", 3, [-8388608, -4194304, 0, 4194304, 8388607]),
])
def test_pcm_is_independently_decodable_and_preserves_legacy_endpoint_convention(
        tmp_path, fmt, width, integer_codes):
    signal = np.array([[-1., -.5, 0., .5, 1.]], dtype=np.float64)
    wav, result = publish(tmp_path / "exact.wav", signal, fmt, (2, 3))
    want = b"".join(code.to_bytes(width, "little", signed=True) for code in integer_codes)
    parts = chunks(wav)
    assert [kind for kind, _ in parts] == [b"fmt ", b"data"]
    assert parts[1][1] == want
    assert wav[40:44] == len(want).to_bytes(4, "little")
    assert len(wav) == 44 + len(want) + len(want) % 2
    with wave.open(BytesIO(wav), "rb") as parsed:
        assert (parsed.getframerate(), parsed.getnchannels(), parsed.getsampwidth()) == (24000, 1, width)
        assert parsed.getnframes() == 5
        assert parsed.readframes(5) == want
    assert type(result) is ExactWavStreamResult
    assert (result.encoding, result.frames, result.bits_per_sample, result.bytes_written) == (fmt, 5, width*8, len(wav))
    assert result.wav_sha256 == sha256(wav).hexdigest()


def test_pcm16_ties_to_even_before_integer_packing(tmp_path):
    samples = np.array([[.5 / 32768, 1.5 / 32768, -.5 / 32768, -1.5 / 32768]])
    wav, _ = publish(tmp_path / "ties.wav", samples, "pcm16", (1, 3))
    assert chunks(wav)[1][1] == struct.pack("<hhhh", 0, 2, 0, -2)


def test_float32_interleaving_signed_zero_fact_and_negative_rail(tmp_path):
    samples = np.array([[.25, -0.0, -1.0], [-.5, .125, 1.0]], dtype=np.float32)
    wav, receipt = publish(tmp_path / "float.wav", samples, "float32", (1, 2))
    fmt, fact, payload = chunks(wav)
    assert [fmt[0], fact[0], payload[0]] == [b"fmt ", b"fact", b"data"]
    assert struct.unpack("<HHIIHHH", fmt[1]) == (3, 2, 24000, 192000, 8, 32, 0)
    assert fact[1] == b"\x03\x00\x00\x00"
    assert payload[1] == struct.pack("<ffffff", .25, -.5, -0.0, .125, -1., 1.)
    assert payload[1][8:12] == bytes.fromhex("00000080")
    assert receipt.encoding == "float32" and receipt.wav_sha256 == sha256(wav).hexdigest()


@pytest.mark.parametrize("encoding", ["pcm16", "pcm24", "float32"])
def test_partition_invariance_and_noncontiguous_input(tmp_path, encoding):
    parent = np.array([[.31, .1, -.59, 0., .53, -.19, 1., .11],
                       [-.21, .4, .39, -0., .73, .42, -1., .3]])
    snapshot = parent.copy()
    signal = parent[:, ::2]
    one, _ = publish(tmp_path / "one.wav", signal, encoding, (4,))
    split, _ = publish(tmp_path / "split.wav", signal, encoding, (1, 2, 1))
    assert one == split
    assert np.array_equal(parent, snapshot)


@pytest.mark.parametrize("bad", [
    np.array([[np.nan]]), np.array([[np.inf]]), np.array([[-np.inf]]),
    np.array([[1.00000001]], dtype=np.float64), np.array([[-1.00000001]], dtype=np.float64),
    np.array([[1]], dtype=np.int64), np.array([.5]), np.zeros((1, 0)),
])
def test_raw_input_validation_precedes_float32_narrowing_and_file_write(tmp_path, bad):
    dst = tmp_path / "strict.wav"
    with WavPacketWriter(dst, ExactWavStreamSpec(24000, 1, 1, "float32"), overwrite=True) as writer:
        with pytest.raises(AudioContractError):
            writer.push_samples(0, bad)
        assert writer.frames_written == 0
        assert writer.state == "open"
        assert not dst.exists()
        writer.push_samples(0, np.array([[.5]], dtype=np.float64))
        writer.finish()
    assert chunks(dst.read_bytes())[-1][1] == struct.pack("<f", .5)


def test_legacy_packet_default_remains_permissive_but_exact_packet_rejects(tmp_path):
    packet = FramePacket(24000, 0, np.array([[1.25]], dtype=np.float32))
    legacy = tmp_path / "legacy.wav"
    with WavPacketWriter(legacy, WavPacketSpec(24000, 1, 2), overwrite=True) as writer:
        writer.push(packet)
        result = writer.finish()
    assert (result.frames, result.bits_per_sample) == (1, 16)
    assert not isinstance(result, ExactWavStreamResult)
    assert chunks(legacy.read_bytes())[-1][1] == struct.pack("<h", 32767)
    exact = tmp_path / "exact.wav"
    with WavPacketWriter(exact, ExactWavStreamSpec(24000, 1, 1, "pcm16"), overwrite=True) as writer:
        with pytest.raises(AudioContractError, match="normalized"):
            writer.push(packet)
        assert writer.frames_written == 0
    assert not exact.exists()


def test_frame_count_gap_overlap_and_forged_clock_are_rejected(tmp_path):
    target = tmp_path / "positions.wav"
    valid = np.array([[0.25]])
    with WavPacketWriter(target, ExactWavStreamSpec(24000, 1, 2, "float32"), overwrite=True) as writer:
        with pytest.raises(AudioContractError, match="gap"):
            writer.push_samples(1, valid)
        with pytest.raises(AudioContractError, match="clock"):
            writer.push(FramePacket(48000, 0, valid))
        writer.push_samples(0, valid)
        with pytest.raises(AudioContractError, match="overlap"):
            writer.push_samples(0, valid)
        with pytest.raises(AudioLimitError, match="maximum_frames"):
            writer.push_samples(1, np.repeat(valid, 2, axis=1))
        assert writer.frames_written == 1
        writer.push_samples(1, valid)
        assert writer.finish().frames == 2


def test_short_stream_is_aborted_without_replacing_destination(tmp_path):
    target = tmp_path / "kept.wav"
    target.write_bytes(b"ORIGINAL")
    with WavPacketWriter(target, ExactWavStreamSpec(24000, 1, 2, "pcm24"), overwrite=True) as writer:
        writer.push_samples(0, np.array([[.25]]))
        with pytest.raises(AudioIntegrityError, match="declared frames"):
            writer.finish()
        assert writer.state == "aborted"
    assert target.read_bytes() == b"ORIGINAL"
    assert list(tmp_path.glob("*.partial")) == []


def test_wrong_digest_never_replaces_existing_artifact(tmp_path):
    target = tmp_path / "kept.wav"
    target.write_bytes(b"ORIGINAL")
    with WavPacketWriter(target, ExactWavStreamSpec(24000, 1, 1, "float32"), overwrite=True) as writer:
        writer.push_samples(0, np.array([[.5]]))
        with pytest.raises(AudioIntegrityError, match="SHA256"):
            writer.finish(expected_sha256="0" * 64)
    assert target.read_bytes() == b"ORIGINAL"
    assert list(tmp_path.glob("*.partial")) == []


def test_equal_digest_preserves_explicit_atomic_overwrite(tmp_path):
    source = np.array([[.25], [-.25]], dtype=np.float32)
    old_bytes, receipt = publish(tmp_path / "reference.wav", source, "float32", (1,))
    dst = tmp_path / "rewrite.wav"
    dst.write_bytes(b"ORIGINAL")
    with WavPacketWriter(dst, ExactWavStreamSpec(24000, 2, 1, "float32"), overwrite=True) as writer:
        writer.push_samples(0, source)
        checked = writer.finish(expected_sha256=receipt.wav_sha256)
    assert checked.wav_sha256 == receipt.wav_sha256
    assert dst.read_bytes() == old_bytes


@pytest.mark.parametrize("collision", [False, True])
def test_no_clobber_is_fail_closed_when_hard_link_fails(tmp_path, monkeypatch, collision):
    from sonumio.audio_core import wave_stream

    destination = tmp_path / "race.wav"

    def link(_temporary, chosen):
        assert chosen == destination
        if collision:
            destination.write_bytes(b"OTHER WRITER")
            raise FileExistsError(chosen)
        raise OSError("filesystem has no hard-link support")

    monkeypatch.setattr(wave_stream.os, "link", link)
    with WavPacketWriter(destination, ExactWavStreamSpec(24000, 1, 1, "float32")) as writer:
        writer.push_samples(0, np.array([[0.0]]))
        diagnostic = "requires explicit overwrite" if collision else "unsupported on filesystem"
        with pytest.raises(AudioFormatError, match=diagnostic):
            writer.finish()
    assert list(tmp_path.glob("*.partial")) == []
    if collision:
        assert destination.read_bytes() == b"OTHER WRITER"
    else:
        assert not destination.exists()


def test_packet_and_riff_budgets_before_payload_writing(tmp_path):
    with pytest.raises(AudioLimitError, match="transport byte cap"):
        ExactWavStreamSpec(96000, 2, 20_000_000, "float32")
    spec = ExactWavStreamSpec(24000, 1, MAX_STREAM_PACKET_FRAMES + 1, "pcm16")
    destination = tmp_path / "too much.wav"
    with WavPacketWriter(destination, spec, overwrite=True) as writer:
        with pytest.raises(AudioLimitError, match="65536-frame"):
            writer.push_samples(0, np.zeros((1, MAX_STREAM_PACKET_FRAMES + 1)))
        assert writer.frames_written == 0
    assert not destination.exists()


@pytest.mark.parametrize(("geometry", "error"), [
    ((24000, 4, 1, "float32"), AudioContractError),
    ((24000, 1, 0, "pcm16"), AudioContractError),
    ((24000, True, 1, "float32"), AudioContractError),
    ((24000, 1, True, "pcm24"), AudioContractError),
    ((24000, 1, 1, "pcm32"), AudioFormatError),
    ((24000, 1, 1, None), AudioFormatError),
])
def test_exact_spec_rejects_unsupported_geometry_and_encoding(geometry, error):
    with pytest.raises(error):
        ExactWavStreamSpec(*geometry)


def test_nested_context_is_rejected_without_aborting_outer_writer(tmp_path):
    dst = tmp_path / "nested.wav"
    spec = ExactWavStreamSpec(24000, 1, 2, "pcm16")
    with WavPacketWriter(dst, spec, overwrite=True) as writer:
        writer.push_samples(0, np.array([[0.0]], dtype=np.float64))
        with pytest.raises(AudioContractError, match="already entered"):
            with writer:
                pass
        assert writer.state == "open"
        assert writer.frames_written == 1
        assert not dst.exists()
        writer.push_samples(1, np.array([[0.25]], dtype=np.float64))
        result = writer.finish()
    assert result.frames == 2
    assert result.wav_sha256 == sha256(dst.read_bytes()).hexdigest()
    assert chunks(dst.read_bytes())[-1][1] == struct.pack("<hh", 0, 8192)
    assert not list(tmp_path.glob(".sonumio-stream-*.partial"))


def test_unhandled_nested_writer_context_aborts_without_publication(tmp_path):
    dst = tmp_path / "nested-abort.wav"
    spec = ExactWavStreamSpec(24000, 1, 1, "pcm16")
    writer = WavPacketWriter(dst, spec)
    with pytest.raises(AudioContractError, match="already entered"):
        with writer:
            writer.push_samples(0, np.array([[0.0]], dtype=np.float64))
            with writer:
                pass
    assert writer.state == "aborted"
    assert not dst.exists()
    assert not list(tmp_path.glob(".sonumio-stream-*.partial"))
