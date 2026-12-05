"""Regression coverage: three verified stereo reports with a single WAV read."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import wave

import numpy as np
import pytest

import sonumio.audio_core.stereo_joint_qa as module
from sonumio.audio_core.errors import AudioContractError, AudioIntegrityError
from sonumio.audio_core.stereo_joint_qa import inspect_verified_stereo_qa
from sonumio.audio_core.stereo_joint_qa_cli import main
from sonumio.audio_core.stereo_temporal_timeline import (
    StereoTimelinePlan, inspect_verified_stereo_timeline,
)
from sonumio.audio_core.stereo_tail_diagnostics import StereoTailPlan


def write_source(path, *, frames=8192, start=3072, stop=3328):
    t = np.arange(frames, dtype=np.float64) / 48000.
    left = (.36 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    right = left.copy()
    right[start:stop] *= -1
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(2)
        writer.setsampwidth(2)
        writer.setframerate(48000)
        writer.writeframes(
            np.rint(np.stack((left, right)).T * 30000).astype("<i2").tobytes()
        )
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("packet_frames", [1, 31, 257, 8192])
def test_joint_timeline_equals_independent_verified_analysis(tmp_path, packet_frames):
    src = tmp_path / "middle.wav"
    digest = write_source(src)
    plan = StereoTimelinePlan(
        window_frames=256, minimum_mono_retention=.9,
        minimum_reference_rms=.01,
    )
    independent = inspect_verified_stereo_timeline(
        src, expected_sha256=digest, plan=plan, packet_frames=211,
    )
    joint = inspect_verified_stereo_qa(
        src, expected_sha256=digest, packet_frames=packet_frames,
        timeline_plan=plan, tail_plan=StereoTailPlan(tail_frames=2048),
    )
    assert joint.timeline.as_dict() == independent.as_dict()
    assert joint.source_sha256 == joint.timeline.source_sha256 == digest
    assert joint.whole.passed and joint.tail.passed
    assert not joint.timeline.passed and not joint.passed
    record = joint.as_dict()
    assert record["timeline"]["findings"][0]["start_frame"] == 3072
    assert record["timeline"]["windows"][12]["mono_retention"] < 1e-9
    assert record["tail"]["passed"] and record["whole"]["passed"]
    assert not record["passed"]


def test_joint_default_schema_unchanged_when_timeline_not_requested(tmp_path):
    src = tmp_path / "default.wav"
    write_source(src)
    result = inspect_verified_stereo_qa(src)
    assert result.timeline is None
    assert "timeline" not in result.as_dict()


def test_one_reader_while_three_analyses_are_enabled(tmp_path, monkeypatch):
    src = tmp_path / "single.wav"
    digest = write_source(src)
    original = module.WavPacketReader
    calls = []

    def counted(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "WavPacketReader", counted)
    result = inspect_verified_stereo_qa(
        src, expected_sha256=digest,
        timeline_plan=StereoTimelinePlan(window_frames=256),
    )
    assert len(calls) == 1
    assert result.source_sha256 == result.timeline.source_sha256 == digest


def test_joint_validates_timeline_verified_identity(tmp_path):
    src = tmp_path / "identity.wav"
    write_source(src)
    result = inspect_verified_stereo_qa(
        src, timeline_plan=StereoTimelinePlan(window_frames=256),
    )
    with pytest.raises(AudioIntegrityError):
        replace(result, timeline=replace(result.timeline, source_sha256="0" * 64))
    with pytest.raises(AudioIntegrityError):
        replace(result, timeline=replace(result.timeline, frames=1024))


@pytest.mark.parametrize("bad", [True, 5, "timeline", object()])
def test_bad_timeline_plan_fails_before_file_open(bad):
    with pytest.raises(AudioContractError):
        inspect_verified_stereo_qa("does-not-exist.wav", timeline_plan=bad)


def test_joint_cli_timeline_opt_in_failure(tmp_path, capsys):
    src = tmp_path / "middle.wav"
    digest = write_source(src)
    status = main([
        str(src), "--expected-sha256", digest, "--tail-frames", "2048",
        "--include-timeline", "--timeline-window-frames", "256",
        "--min-timeline-retention", "0.9", "--min-timeline-rms", "0.01",
        "--fail-on-warnings",
    ])
    captured = capsys.readouterr()
    assert status == 1 and not captured.err
    record = json.loads(captured.out)
    assert record["source_sha256"] == record["timeline"]["source_sha256"] == digest
    assert record["whole"]["passed"] and record["tail"]["passed"]
    assert record["timeline"]["findings"] and not record["passed"]


def test_joint_cli_rejects_unused_gate_and_bad_digest_without_json(tmp_path, capsys):
    src = tmp_path / "source.wav"
    write_source(src)
    assert main([str(src), "--min-timeline-retention", ".9"]) == 2
    assert capsys.readouterr().out == ""
    assert main([str(src), "--include-timeline", "--expected-sha256", "0" * 64]) == 2
    assert capsys.readouterr().out == ""
