"""Packet, digest and DSP regression tests for bounded stereo tail analysis."""
from __future__ import annotations

import hashlib
import json
import math
import wave

import numpy as np
import pytest

from sonumio.audio_core.errors import (
    AudioContractError, AudioIntegrityError, AudioLimitError,
)
from sonumio.audio_core.streaming import FramePacket
from sonumio.audio_core.stereo_band_spectrum import (
    StereoBandLimits, StereoBandPlan, inspect_verified_stereo_bands,
)
from sonumio.audio_core.stereo_tail_diagnostics import (
    MAX_TAIL_FRAMES, TAIL_REPORT_FORMAT, StereoTailAccumulator,
    StereoTailPlan, inspect_verified_stereo_tail,
)
from sonumio.audio_core.stereo_tail_diagnostics_cli import main


def stereo_signal(frames: int, *, final_inversion: int = 0) -> np.ndarray:
    sample = 0.4 * np.sin(2 * np.pi * 1000 * np.arange(frames) / 48000)
    left = sample.astype(np.float32)
    right = left.copy()
    if final_inversion:
        right[-final_inversion:] *= -1
    return np.stack((left, right))


def write_canonical_wav(path, pcm):
    interleaved = np.rint(pcm.T * 30000).astype("<i2")
    with wave.open(str(path), "wb") as out:
        out.setnchannels(2)
        out.setsampwidth(2)
        out.setframerate(48000)
        out.writeframes(interleaved.tobytes())
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("invalid", [0, -1, MAX_TAIL_FRAMES + 1, True, 1.2, "1024"])
def test_tail_configuration_rejects_invalid_lengths(invalid):
    with pytest.raises(AudioContractError):
        StereoTailPlan(tail_frames=invalid)


def test_tail_spectrum_contract_validation():
    with pytest.raises(AudioContractError):
        StereoTailPlan(spectrum=None)
    with pytest.raises(AudioContractError):
        StereoTailAccumulator(44100, 2)
    with pytest.raises(AudioContractError):
        StereoTailAccumulator(48000, 1)
    with pytest.raises(AudioContractError):
        StereoTailAccumulator(48000, 2, expected_frames=0)
    with pytest.raises(AudioContractError):
        StereoTailAccumulator(48000, 2, expected_frames=True)
    with pytest.raises(AudioLimitError):
        StereoTailAccumulator(
            48000, 2, plan=StereoTailPlan(
                tail_frames=MAX_TAIL_FRAMES,
                spectrum=StereoBandPlan(fft_frames=8192, hop_frames=1),
            ),
        )


@pytest.mark.parametrize("packet_frames", [1, 7, 257, 1024, 8192, 16000])
def test_partition_independence(packet_frames):
    pcm = stereo_signal(17531, final_inversion=3200)
    plan = StereoTailPlan(tail_frames=4096)
    acc = StereoTailAccumulator(48000, 2, plan=plan, expected_frames=17531)
    for start in range(0, pcm.shape[1], packet_frames):
        acc.update(FramePacket(48000, start, pcm[:, start:start + packet_frames]))
    report = acc.finish()
    assert report.source_frames == 17531
    assert report.tail_start_frame == 17531 - 4096
    assert report.spectrum.frames == 4096
    assert report.spectrum.source_sha256 is None
    assert not report.as_dict()["source_verified"]
    retained = report.spectrum.bands[2].mono_retention
    assert retained is not None
    assert 0 < retained < 0.5
    if packet_frames == 1:
        test_partition_independence.reference = retained
    else:
        assert math.isclose(retained, test_partition_independence.reference,
                            abs_tol=1e-12)


def test_full_ring_replacement_and_partial_wrap():
    pcm = stereo_signal(2400, final_inversion=400)
    plan = StereoTailPlan(tail_frames=768)
    one = StereoTailAccumulator(48000, 2, plan=plan)
    one.update(FramePacket(48000, 0, pcm))
    two = StereoTailAccumulator(48000, 2, plan=plan)
    for start, stop in ((0, 600), (600, 1200), (1200, 2000), (2000, 2400)):
        two.update(FramePacket(48000, start, pcm[:, start:stop]))
    r1, r2 = one.finish(), two.finish()
    assert r1.tail_start_frame == r2.tail_start_frame == 1632
    assert r1.spectrum.as_dict() == r2.spectrum.as_dict()


def test_short_source_is_padded_once():
    pcm = stereo_signal(80, final_inversion=80)
    acc = StereoTailAccumulator(48000, 2, plan=StereoTailPlan(tail_frames=3000))
    acc.update(FramePacket(48000, 0, pcm))
    report = acc.finish()
    assert report.tail_start_frame == 0
    assert report.spectrum.windows == 1
    assert report.spectrum.short_zero_padded_window
    assert report.spectrum.bands[2].mono_retention is not None
    assert report.spectrum.bands[2].mono_retention < 1e-10


def test_rejects_gaps_overrun_and_invalid_finish():
    pcm = stereo_signal(128)
    acc = StereoTailAccumulator(48000, 2, expected_frames=128)
    with pytest.raises(AudioIntegrityError):
        acc.finish()
    with pytest.raises(AudioContractError):
        acc.update(FramePacket(48000, 1, pcm))
    acc.update(FramePacket(48000, 0, pcm))
    with pytest.raises(AudioLimitError):
        acc.update(FramePacket(48000, 128, pcm))
    acc.finish()
    with pytest.raises(AudioContractError):
        acc.update(FramePacket(48000, 128, pcm))
    with pytest.raises(AudioIntegrityError):
        acc.finish()


def test_incomplete_expected_source_refuses_to_finish():
    acc = StereoTailAccumulator(48000, 2, expected_frames=512)
    acc.update(FramePacket(48000, 0, stereo_signal(511)))
    with pytest.raises(AudioIntegrityError):
        acc.finish()


def test_verified_tail_exposes_local_failure_hidden_by_global_average(tmp_path):
    wav = tmp_path / "localized.wav"
    digest = write_canonical_wav(wav, stereo_signal(48000, final_inversion=4096))
    limits = StereoBandLimits(minimum_mono_retention=0.5,
                              minimum_band_reference_rms=0.01)
    overall = inspect_verified_stereo_bands(wav, limits=limits)
    local = inspect_verified_stereo_tail(
        wav, expected_sha256=digest,
        plan=StereoTailPlan(tail_frames=4096), limits=limits,
        packet_frames=173,
    )
    assert overall.bands[2].mono_retention > 0.8
    assert local.spectrum.bands[2].mono_retention < 1e-8
    assert any(f.band == 2 and f.code == "mono-retention-low"
               for f in local.spectrum.findings)
    assert local.source_sha256 == local.spectrum.source_sha256 == digest
    assert local.tail_start_frame == 48000 - 4096
    record = local.as_dict()
    assert record["protocol"] == TAIL_REPORT_FORMAT
    assert record["source_verified"] and record["spectrum"]["source_verified"]
    json.dumps(record, allow_nan=False)


@pytest.mark.parametrize("packet_frames", [1, 61, 2048, 8192])
def test_wav_packet_partition_has_identical_report(tmp_path, packet_frames):
    wav = tmp_path / "partition.wav"
    write_canonical_wav(wav, stereo_signal(5200, final_inversion=1200))
    out = inspect_verified_stereo_tail(
        wav, plan=StereoTailPlan(tail_frames=2051), packet_frames=packet_frames,
    ).as_dict()
    if packet_frames == 1:
        test_wav_packet_partition_has_identical_report.reference = out
    else:
        assert out == test_wav_packet_partition_has_identical_report.reference


def test_wrong_source_pin_fails_closed(tmp_path):
    wav = tmp_path / "pin.wav"
    write_canonical_wav(wav, stereo_signal(2048))
    with pytest.raises(AudioIntegrityError):
        inspect_verified_stereo_tail(wav, expected_sha256="0" * 64)


def test_malformed_media_fails_closed(tmp_path):
    wav = tmp_path / "invalid.wav"
    wav.write_bytes(b"RIFFinvalid")
    with pytest.raises((AudioContractError, OSError)):
        inspect_verified_stereo_tail(wav)


def test_cli_verified_json_and_warning_code(tmp_path, capsys):
    wav = tmp_path / "tail.wav"
    digest = write_canonical_wav(wav, stereo_signal(8192, final_inversion=4096))
    rc = main([
        str(wav), "--expected-sha256", digest, "--tail-frames", "4096",
        "--min-mono-retention", "0.5", "--min-band-rms", "0.01",
        "--fail-on-warnings",
    ])
    out = capsys.readouterr()
    assert rc == 1
    assert not out.err
    data = json.loads(out.out)
    assert data["source_verified"]
    assert not data["passed"]
    assert data["tail_start_frame"] == 4096


def test_cli_never_publishes_json_for_digest_mismatch(tmp_path, capsys):
    wav = tmp_path / "bad-pin.wav"
    write_canonical_wav(wav, stereo_signal(300))
    assert main([str(wav), "--expected-sha256", "0" * 64]) == 2
    out = capsys.readouterr()
    assert not out.out
    assert "Sonumio stereo tail inspection" in out.err


def test_cli_rejects_unbounded_tail_without_json(tmp_path, capsys):
    wav = tmp_path / "bounds.wav"
    write_canonical_wav(wav, stereo_signal(512))
    assert main([str(wav), "--tail-frames", str(MAX_TAIL_FRAMES + 1)]) == 2
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("invalid", [0, 63, 8193, True, 512.5, "128"])
def test_temporal_block_size_validation(invalid):
    with pytest.raises(AudioContractError):
        StereoTailPlan(temporal_block_frames=invalid)


@pytest.mark.parametrize("invalid", [True, float("inf"), float("nan"), -0.1, 1.1])
def test_temporal_retention_validation(invalid):
    with pytest.raises(AudioContractError):
        StereoTailPlan(minimum_temporal_mono_retention=invalid)


@pytest.mark.parametrize("invalid", [-1, True, float("nan"), float("inf"), 10.01])
def test_temporal_reference_rms_validation(invalid):
    with pytest.raises(AudioContractError):
        StereoTailPlan(minimum_temporal_reference_rms=invalid)


def test_temporal_last_block_catches_short_inversion_hidden_by_hann():
    # The suffix 128 frames are inverted, but the full 4096-frame Welch
    # average remains near unity. A final 256-frame time-domain block
    # is aligned to EOF and detects the localized cancellation.
    pcm = stereo_signal(4096, final_inversion=128)
    plan = StereoTailPlan(
        tail_frames=4096, temporal_block_frames=256,
        minimum_temporal_mono_retention=0.9,
        minimum_temporal_reference_rms=0.01,
    )
    meter = StereoTailAccumulator(48000, 2, plan=plan)
    for start in range(0, 4096, 333):
        meter.update(FramePacket(48000, start, pcm[:, start:start + 333]))
    report = meter.finish()
    assert report.spectrum.bands[2].mono_retention > 0.9
    assert report.temporal_blocks[-1].stop_frame == 4096
    assert report.temporal_blocks[-1].start_frame == 3840
    assert report.temporal_blocks[-1].mono_retention < 0.9
    assert report.temporal_findings[-1].code == "temporal-mono-retention-low"
    assert not report.passed
    assert report.as_dict()["worst_temporal_retention"] < 0.9


def test_temporal_blocks_are_eof_aligned_with_global_frame_offsets():
    pcm = stereo_signal(1200)
    plan = StereoTailPlan(tail_frames=700, temporal_block_frames=256)
    meter = StereoTailAccumulator(48000, 2, plan=plan)
    meter.update(FramePacket(48000, 0, pcm))
    report = meter.finish()
    assert [(b.start_frame, b.stop_frame) for b in report.temporal_blocks] == [
        (500, 688), (688, 944), (944, 1200),
    ]
    assert all(b.usable and b.mono_retention is not None and
               abs(b.mono_retention - 1.0) < 1e-12
               for b in report.temporal_blocks)


def test_silent_temporal_blocks_not_false_positive():
    pcm = np.zeros((2, 512), dtype=np.float32)
    meter = StereoTailAccumulator(
        48000, 2,
        plan=StereoTailPlan(
            tail_frames=512, minimum_temporal_mono_retention=0.99,
        ),
    )
    meter.update(FramePacket(48000, 0, pcm))
    report = meter.finish()
    assert all(not b.usable and b.mono_retention is None
               for b in report.temporal_blocks)
    assert not report.temporal_findings
    assert report.as_dict()["worst_temporal_retention"] is None


def test_temporal_cli_reports_end_aligned_warning(tmp_path, capsys):
    wav = tmp_path / "microtail.wav"
    write_canonical_wav(wav, stereo_signal(8192, final_inversion=128))
    rc = main([
        str(wav), "--tail-frames", "4096",
        "--temporal-block-frames", "256",
        "--min-temporal-retention", "0.9", "--min-temporal-rms", "0.01",
        "--fail-on-warnings",
    ])
    captured = capsys.readouterr()
    assert rc == 1
    data = json.loads(captured.out)
    assert data["source_verified"]
    assert data["temporal_findings"]
    assert data["temporal_findings"][-1]["stop_frame"] == 8192
    assert data["spectrum"]["bands"][2]["mono_retention"] > 0.9
    assert not captured.err
