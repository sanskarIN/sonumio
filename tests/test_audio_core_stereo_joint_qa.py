"""Single-pass source identity, numerical parity and CLI regression oracles."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import math
import wave

import numpy as np
import pytest

import sonumio.audio_core.stereo_joint_qa as module
from sonumio.audio_core.errors import AudioContractError, AudioIntegrityError
from sonumio.audio_core.stereo_band_spectrum import (
    StereoBandPlan, StereoBandLimits, inspect_verified_stereo_bands,
)
from sonumio.audio_core.stereo_tail_diagnostics import (
    StereoTailPlan, inspect_verified_stereo_tail,
)
from sonumio.audio_core.stereo_joint_qa import (
    JOINT_REPORT_FORMAT, StereoJointReport, inspect_verified_stereo_qa,
)
from sonumio.audio_core.stereo_joint_qa_cli import main


def make_signal(frames=24000, inverse_tail=1024):
    t = np.arange(frames, dtype=np.float64) / 48000.0
    left = (0.32 * np.sin(2 * np.pi * 1000.0 * t)).astype(np.float32)
    right = left.copy()
    if inverse_tail:
        right[-inverse_tail:] *= -1
    return np.stack((left, right))


def write_wav(path, samples):
    raw = np.rint(samples.T * 30000.0).astype("<i2").tobytes()
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(2)
        writer.setsampwidth(2)
        writer.setframerate(48000)
        writer.writeframes(raw)
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("packet_frames", [1, 19, 257, 1024, 8192])
def test_joint_matches_two_independent_verified_readers(tmp_path, packet_frames):
    path = tmp_path / "source.wav"
    digest = write_wav(path, make_signal(5203, inverse_tail=711))
    whole_plan = StereoBandPlan(fft_frames=512, hop_frames=128)
    tail_plan = StereoTailPlan(
        tail_frames=1500, spectrum=StereoBandPlan(
            fft_frames=512, hop_frames=128, include_partial_tail=True,
        ), temporal_block_frames=128,
        minimum_temporal_mono_retention=0.95,
        minimum_temporal_reference_rms=0.01,
    )
    whole_limits = StereoBandLimits(minimum_mono_retention=0.4)
    tail_limits = StereoBandLimits(minimum_mono_retention=0.4)
    separate_whole = inspect_verified_stereo_bands(
        path, expected_sha256=digest, plan=whole_plan, limits=whole_limits,
        packet_frames=257,
    )
    separate_tail = inspect_verified_stereo_tail(
        path, expected_sha256=digest, plan=tail_plan, limits=tail_limits,
        packet_frames=227,
    )
    joint = inspect_verified_stereo_qa(
        path, expected_sha256=digest, packet_frames=packet_frames,
        whole_plan=whole_plan, whole_limits=whole_limits,
        tail_plan=tail_plan, tail_limits=tail_limits,
    )
    assert joint.source_sha256 == digest
    assert joint.source_frames == 5203
    assert joint.whole.as_dict() == separate_whole.as_dict()
    assert joint.tail.as_dict() == separate_tail.as_dict()
    assert joint.passed == (separate_whole.passed and separate_tail.passed)
    data = joint.as_dict()
    assert data["source_verified"] and data["protocol"] == JOINT_REPORT_FORMAT
    assert data["whole"]["source_sha256"] == digest
    assert data["tail"]["source_sha256"] == digest
    assert not data["model_inference"]
    json.dumps(data, allow_nan=False)


def test_combined_report_reads_wav_only_once(tmp_path, monkeypatch):
    path = tmp_path / "once.wav"
    digest = write_wav(path, make_signal(2000))
    original = module.WavPacketReader
    created = []

    def counting_reader(*args, **kwargs):
        created.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "WavPacketReader", counting_reader)
    report = inspect_verified_stereo_qa(
        path, expected_sha256=digest,
        tail_plan=StereoTailPlan(tail_frames=1000),
    )
    assert len(created) == 1
    assert report.source_sha256 == digest
    assert created[0][1]["expected_sha256"] == digest


def test_end_aligned_warning_does_not_require_whole_failure(tmp_path):
    path = tmp_path / "end.wav"
    write_wav(path, make_signal(24000, inverse_tail=128))
    result = inspect_verified_stereo_qa(
        path, tail_plan=StereoTailPlan(
            tail_frames=4096, temporal_block_frames=256,
            minimum_temporal_mono_retention=0.9,
            minimum_temporal_reference_rms=0.01,
        ),
    )
    assert result.whole.passed
    assert result.tail.temporal_findings
    assert result.tail.temporal_findings[-1].stop_frame == 24000
    assert not result.passed


def test_joint_refuses_mismatched_component_sha(tmp_path):
    path = tmp_path / "source.wav"
    write_wav(path, make_signal(1024))
    report = inspect_verified_stereo_qa(path)
    with pytest.raises(AudioIntegrityError):
        replace(report, source_sha256="0" * 64)
    with pytest.raises(AudioIntegrityError):
        replace(
            report, tail=replace(report.tail, source_sha256="0" * 64),
        )
    with pytest.raises(AudioIntegrityError):
        replace(
            report, whole=replace(report.whole, frames=500),
        )


@pytest.mark.parametrize("arguments", [
    {"packet_frames": 0},
    {"packet_frames": True},
    {"whole_plan": StereoTailPlan()},
    {"tail_plan": StereoBandPlan()},
    {"whole_limits": None},
    {"tail_limits": True},
])
def test_invalid_joint_policy_rejected_before_reader(arguments):
    with pytest.raises(AudioContractError):
        inspect_verified_stereo_qa("missing.wav", **arguments)


def test_wrong_source_hash_fails_without_json(tmp_path, capsys):
    path = tmp_path / "source.wav"
    write_wav(path, make_signal(2048))
    assert main([str(path), "--expected-sha256", "0" * 64]) == 2
    out = capsys.readouterr()
    assert out.out == ""
    assert "joint stereo QA" in out.err


def test_malformed_media_fails_without_json(tmp_path, capsys):
    path = tmp_path / "broken.wav"
    path.write_bytes(b"RIFFbroken")
    assert main([str(path)]) == 2
    assert not capsys.readouterr().out


def test_cli_combined_report_and_warning_exit(tmp_path, capsys):
    path = tmp_path / "source.wav"
    digest = write_wav(path, make_signal(4096, inverse_tail=128))
    assert main([
        str(path), "--expected-sha256", digest,
        "--tail-frames", "2048", "--temporal-block-frames", "256",
        "--min-temporal-retention", "0.9", "--min-temporal-rms", "0.01",
        "--fail-on-warnings",
    ]) == 1
    io = capsys.readouterr()
    record = json.loads(io.out)
    assert not io.err
    assert record["source_sha256"] == digest
    assert record["whole"]["passed"]
    assert record["tail"]["temporal_findings"]
    assert not record["passed"]


def test_cli_success_and_bound_rejection(tmp_path, capsys):
    path = tmp_path / "source.wav"
    write_wav(path, make_signal(1024, inverse_tail=0))
    assert main([str(path)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["passed"]
    assert main([str(path), "--tail-frames", "192001"]) == 2
    assert capsys.readouterr().out == ""


def test_short_excerpt_and_short_full_file_have_same_digest(tmp_path):
    path = tmp_path / "short.wav"
    digest = write_wav(path, make_signal(80, inverse_tail=80))
    result = inspect_verified_stereo_qa(path)
    assert result.whole.short_zero_padded_window
    assert result.tail.spectrum.short_zero_padded_window
    assert result.source_sha256 == digest
    assert result.tail.tail_start_frame == 0
    assert result.whole.source_sha256 == result.tail.source_sha256 == digest
