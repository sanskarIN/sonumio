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
    one_packet = StereoTimelineAccumulator(
        48000, 2, plan=plan, expected_frames=4101,
    )
    one_packet.update(FramePacket(48000, 0, samples))
    assert report.as_dict() == one_packet.finish().as_dict()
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
    reference = inspect_verified_stereo_timeline(
        source, expected_sha256=digest,
        plan=StereoTimelinePlan(
            window_frames=256, minimum_mono_retention=.8,
            minimum_reference_rms=.01,
        ), packet_frames=8192,
    )
    assert report.as_dict() == reference.as_dict()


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


@pytest.mark.parametrize("frames,window_frames", [
    (257, 64), (4097, 256), (12287, 1024), (3000, 512),
])
def test_seeded_independent_vector_norm_oracle(frames, window_frames):
    """Check every window against a distinct L2-norm numerical formulation.

    Includes silence, anti-phase, correlated samples and uncorrelated noise.
    Never uses a WAV source or a learned model.
    """
    rng = np.random.default_rng(20261205 + frames)
    values = rng.normal(0., 0.2, size=(2, frames)).astype(np.float32)
    values[:, :min(frames, 64)] = 0
    values[1, 512:min(frames, 1024)] = -values[0, 512:min(frames, 1024)]
    values[1, 1024:min(frames, 1536)] = values[0, 1024:min(frames, 1536)]
    values[1, -min(frames, 80):] *= .3

    plan = StereoTimelinePlan(
        window_frames=window_frames,
        minimum_mono_retention=.4,
        minimum_reference_rms=.01,
    )
    meter = StereoTimelineAccumulator(
        48000, 2, plan=plan, expected_frames=frames,
    )
    # Deliberately irregular partitioning that cuts most analysis windows.
    position = 0
    while position < frames:
        take = min(int(rng.integers(1, 127)), frames - position)
        meter.update(FramePacket(48000, position, values[:, position:position + take]))
        position += take
    report = meter.finish()
    assert report.frames == frames
    assert len(report.windows) == (frames + window_frames - 1) // window_frames
    expected_findings = []
    for index, window in enumerate(report.windows):
        start, stop = index * window_frames, min(frames, (index + 1) * window_frames)
        left = values[0, start:stop].astype(np.float64)
        right = values[1, start:stop].astype(np.float64)
        norm = math.hypot(float(np.linalg.norm(left)), float(np.linalg.norm(right)))
        reference_rms = norm / math.sqrt(2 * (stop - start))
        mid_rms = float(np.linalg.norm(left + right)) / (2 * math.sqrt(stop - start))
        side_rms = float(np.linalg.norm(left - right)) / (2 * math.sqrt(stop - start))
        retention = mid_rms / reference_rms if reference_rms else None
        usable = reference_rms >= .01
        assert (window.start_frame, window.stop_frame) == (start, stop)
        assert math.isclose(window.reference_rms, reference_rms, rel_tol=3e-13)
        assert math.isclose(window.mid_rms, mid_rms, rel_tol=3e-13, abs_tol=1e-16)
        assert math.isclose(window.side_rms, side_rms, rel_tol=3e-13, abs_tol=1e-16)
        assert window.usable == usable
        if retention is None:
            assert window.mono_retention is None
        else:
            assert math.isclose(window.mono_retention, min(1., retention),
                                rel_tol=3e-13, abs_tol=1e-16)
        if usable and retention is not None and retention < .4:
            expected_findings.append((start, stop))
    assert [(finding.start_frame, finding.stop_frame)
            for finding in report.findings] == expected_findings
    assert report.as_dict()["source_verified"] is False


def test_adaptive_windows_preserve_short_reports_and_require_boolean(tmp_path):
    path = tmp_path / "short.wav"
    digest = wav(path, pcm())
    fixed = inspect_verified_stereo_timeline(path, expected_sha256=digest)
    automatic = inspect_verified_stereo_timeline(
        path, expected_sha256=digest, adaptive_window=True,
    )
    assert automatic == fixed
    with pytest.raises(AudioContractError, match="must be a boolean"):
        inspect_verified_stereo_timeline("missing.wav", adaptive_window=1)


def test_cli_adaptive_and_fixed_windows_are_exclusive(capsys):
    with pytest.raises(SystemExit) as failure:
        main(["missing.wav", "--window-frames", "2048", "--adaptive-window"])
    assert failure.value.code == 2
    output = capsys.readouterr()
    assert not output.out
    assert "not allowed" in output.err


def test_verified_five_minute_mix_adapts_with_no_dropped_tail(tmp_path, capsys):
    source = tmp_path / "long mix.wav"
    rate = 48_000
    frames = 300 * rate
    out_of_phase_frames = 4096
    with wave.open(str(source), "wb") as writer:
        writer.setparams((2, 2, rate, frames, "NONE", "not compressed"))
        one_second = b"\x00\x20\x00\x20" * rate
        for _ in range(299):
            writer.writeframesraw(one_second)
        writer.writeframesraw(one_second[:(rate - out_of_phase_frames) * 4])
        writer.writeframesraw(b"\x00\x20\x00\xe0" * out_of_phase_frames)
    with source.open("rb") as reader:
        digest = hashlib.file_digest(reader, "sha256").hexdigest()

    assert main([str(source)]) == 2
    failure = capsys.readouterr()
    assert not failure.out and "capacity exceeded" in failure.err

    command = [
        str(source), "--adaptive-window", "--expected-sha256", digest,
        "--min-mono-retention", ".9", "--fail-on-warnings",
    ]
    assert main(command) == 1
    output = capsys.readouterr()
    assert not output.err
    data = json.loads(output.out)
    assert data["source_verified"] and data["source_sha256"] == digest
    assert data["frames"] == frames
    assert data["window_frames"] == 3516
    assert data["window_count"] == 4096
    assert data["windows"][0]["start_frame"] == 0
    assert data["windows"][-1]["stop_frame"] == frames
    assert data["findings"][-1]["stop_frame"] == frames
    assert data["findings"][-1]["measured"] == 0.0

    assert main(command + ["--packet-frames", "65536"]) == 1
    assert capsys.readouterr().out == output.out
    fixed = [option for option in command if option != "--adaptive-window"]
    assert main(fixed + ["--window-frames", "3516"]) == 1
    assert capsys.readouterr().out == output.out

    wrong_hash = [("0" * 64 if option == digest else option) for option in command]
    assert main(wrong_hash) == 2
    failure = capsys.readouterr()
    assert not failure.out and "SHA256 mismatch" in failure.err
