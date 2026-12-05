"""Packet invariance, numerical evidence, and verified-transport tests."""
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
from sonumio.audio_core.stereo_temporal_timeline import (
    MAX_WINDOWS, FORMAT, StereoTimelinePlan, StereoTimelineAccumulator,
    inspect_verified_stereo_timeline,
)
from sonumio.audio_core.stereo_temporal_timeline_cli import main


def pcm(frames=4096, start=2048, stop=2304):
    t = np.arange(frames, dtype=np.float64) / 48000.
    left = (.4 * np.sin(2 * math.pi * 1000 * t)).astype(np.float32)
    right = left.copy()
    if start is not None:
        right[start:stop] *= -1
    return np.stack((left, right))


def wav(path, samples):
    interleaved = np.rint(samples.T * 30000).astype("<i2").tobytes()
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(2)
        writer.setsampwidth(2)
        writer.setframerate(48000)
        writer.writeframes(interleaved)
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("value", [0, 63, 8193, 256.5, True, "256"])
def test_reject_invalid_window_frames(value):
    with pytest.raises(AudioContractError):
        StereoTimelinePlan(window_frames=value)


@pytest.mark.parametrize("value", [True, float("nan"), float("inf"), -1, 1.01])
def test_reject_invalid_retention(value):
    with pytest.raises(AudioContractError):
        StereoTimelinePlan(minimum_mono_retention=value)


@pytest.mark.parametrize("value", [True, float("nan"), float("inf"), -1, 11])
def test_reject_invalid_reference_rms(value):
    with pytest.raises(AudioContractError):
        StereoTimelinePlan(minimum_reference_rms=value)


@pytest.mark.parametrize("size", [1, 7, 257, 1024, 4096])
def test_packet_independent_exact_window_results(size):
    samples = pcm(frames=4101)
    plan = StereoTimelinePlan(
        window_frames=256, minimum_mono_retention=.9,
        minimum_reference_rms=.01,
    )
    meter = StereoTimelineAccumulator(48000, 2, plan=plan, expected_frames=4101)
    for start in range(0, 4101, size):
        meter.update(FramePacket(48000, start, samples[:, start:start + size]))
    report = meter.finish()
    assert len(report.windows) == 17
    assert (report.windows[-1].start_frame, report.windows[-1].stop_frame) == (4096, 4101)
    assert len(report.findings) == 1
    assert (report.findings[0].start_frame, report.findings[0].stop_frame) == (2048, 2304)
    assert report.windows[8].mono_retention < 1e-9
    if size == 1:
        test_packet_independent_exact_window_results.reference = report.as_dict()
    else:
        assert report.as_dict() == test_packet_independent_exact_window_results.reference
    assert not report.as_dict()["source_verified"]


def test_short_and_partial_windows():
    data = pcm(frames=520, start=None)
    meter = StereoTimelineAccumulator(
        48000, 2, plan=StereoTimelinePlan(window_frames=256),
    )
    meter.update(FramePacket(48000, 0, data))
    result = meter.finish()
    assert [(w.start_frame, w.stop_frame) for w in result.windows] == [
        (0, 256), (256, 512), (512, 520),
    ]
    assert all(w.mono_retention == 1.0 for w in result.windows)
    assert result.passed


def test_quiet_and_silent_windows_not_false_positive():
    data = np.zeros((2, 512), dtype=np.float32)
    data[:, 200:220] = 1e-7
    meter = StereoTimelineAccumulator(
        48000, 2, plan=StereoTimelinePlan(
            window_frames=256, minimum_mono_retention=.99,
            minimum_reference_rms=.01,
        ),
    )
    meter.update(FramePacket(48000, 0, data))
    result = meter.finish()
    assert not result.findings and result.passed
    assert result.as_dict()["worst_usable_mono_retention"] is None


def test_strict_packet_contract_capacity_and_finalization():
    for rate, channels in ((44100, 2), (48000, 1)):
        with pytest.raises(AudioContractError):
            StereoTimelineAccumulator(rate, channels)
    with pytest.raises(AudioContractError):
        StereoTimelineAccumulator(48000, 2, expected_frames=True)
    with pytest.raises(AudioLimitError):
        StereoTimelineAccumulator(
            48000, 2, plan=StereoTimelinePlan(window_frames=64),
            expected_frames=64 * (MAX_WINDOWS + 1),
        )
    meter = StereoTimelineAccumulator(48000, 2, expected_frames=512)
    with pytest.raises(AudioIntegrityError):
        meter.finish()
    with pytest.raises(AudioContractError):
        meter.update(FramePacket(48000, 1, pcm(100)))
    meter.update(FramePacket(48000, 0, pcm(300)))
    with pytest.raises(AudioIntegrityError):
        meter.finish()
    with pytest.raises(AudioLimitError):
        meter.update(FramePacket(48000, 300, pcm(300)))
    meter.update(FramePacket(48000, 300, pcm(212)))
    assert meter.finish().frames == 512
    with pytest.raises(AudioContractError):
        meter.update(FramePacket(48000, 512, pcm(10)))
    with pytest.raises(AudioIntegrityError):
        meter.finish()


@pytest.mark.parametrize("packet_size", [1, 61, 1024])
def test_verified_wav_packet_size_identity(tmp_path, packet_size):
    source = tmp_path / "source.wav"
    digest = wav(source, pcm(3207, start=1500, stop=1700))
    report = inspect_verified_stereo_timeline(
        source, expected_sha256=digest,
        plan=StereoTimelinePlan(
            window_frames=256, minimum_mono_retention=.8,
            minimum_reference_rms=.01,
        ), packet_frames=packet_size,
    )
    assert report.source_sha256 == digest
    assert report.as_dict()["protocol"] == FORMAT
    if packet_size == 1:
        test_verified_wav_packet_size_identity.reference = report.as_dict()
    else:
        assert report.as_dict() == test_verified_wav_packet_size_identity.reference


def test_file_authentication_failure_never_prints_json(tmp_path, capsys):
    source = tmp_path / "source.wav"
    wav(source, pcm(2048, start=None))
    with pytest.raises(AudioIntegrityError):
        inspect_verified_stereo_timeline(source, expected_sha256="0" * 64)
    assert main([str(source), "--expected-sha256", "0" * 64]) == 2
    assert not capsys.readouterr().out
    source.write_bytes(b"RIFFinvalid")
    assert main([str(source)]) == 2
    assert not capsys.readouterr().out


def test_cli_localized_middle_failure_and_verified_hash(tmp_path, capsys):
    source = tmp_path / "middle.wav"
    digest = wav(source, pcm())
    status = main([
        str(source), "--expected-sha256", digest, "--window-frames", "256",
        "--min-mono-retention", ".9", "--min-reference-rms", ".01",
        "--fail-on-warnings",
    ])
    output = capsys.readouterr()
    assert status == 1 and not output.err
    data = json.loads(output.out)
    assert data["source_sha256"] == digest and data["source_verified"]
    assert data["findings"][0]["start_frame"] == 2048
    assert data["worst_usable_mono_retention"] < 1e-9
    assert not data["passed"]


def test_unverified_in_memory_meter_never_claims_file_identity():
    meter = StereoTimelineAccumulator(48000, 2)
    meter.update(FramePacket(48000, 0, pcm(1024, start=None)))
    report = meter.finish()
    assert report.source_sha256 is None
    assert not report.as_dict()["source_verified"]


def test_preflight_parameter_validation_before_missing_file():
    with pytest.raises(AudioContractError):
        inspect_verified_stereo_timeline("missing.wav", plan=object())
    for invalid in (0, True, 65_537):
        with pytest.raises(AudioContractError):
            inspect_verified_stereo_timeline("missing.wav", packet_frames=invalid)
