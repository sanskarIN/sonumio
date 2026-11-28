"""Command-level integration of local, SHA-verified HPSS package workflows."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from sonumio.audio_core.contracts import make_buffer
from sonumio.audio_core.dither import QuantizationSettings
from sonumio.audio_core.hpss_bundle import inspect_hpss_bundle
from sonumio.audio_core.hpss_bundle_cli import main as standalone_main
from sonumio.audio_core.waveio import encode_wav_bytes
from sonumio.cli import main as sonumio_main


def recording(tmp_path, *, name="voice.wav", frames=2048):
    values = np.arange(frames)
    wave = .13 * np.sin(2*np.pi*660*values/16000)
    wave[500] += .45
    buffer = make_buffer(wave.astype(np.float32), 16000)
    raw = encode_wav_bytes(buffer, settings=QuantizationSettings(bits=16))
    source = tmp_path / name
    source.write_bytes(raw)
    return source, hashlib.sha256(raw).hexdigest()


def args(source, target):
    return ["hpss-export", "--source", str(source), "--output", str(target),
            "--n-fft", "256", "--hop-frames", "64",
            "--harmonic-median-frames", "7", "--percussive-median-bins", "7"]


def test_standalone_end_to_end_source_and_bundle_receipts(tmp_path, capsys):
    source, pin = recording(tmp_path)
    output = tmp_path / "stems.zip"
    command = args(source, output) + ["--source-sha256", pin]
    original = source.read_bytes()
    assert standalone_main(command) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["input_source_sha256"] == pin
    assert receipt["archive"]["archive_bytes"] == len(output.read_bytes())
    assert receipt["archive"]["protocol"] == "sonumio-complementary-hpss-package-v1"
    assert receipt["archive"]["signature_verified"] is False
    assert source.read_bytes() == original
    assert not list(tmp_path.glob("*.partial"))
    archive_pin = hashlib.sha256(output.read_bytes()).hexdigest()
    assert standalone_main(["hpss-verify", "--source", str(output),
                            "--expected-sha256", archive_pin]) == 0
    verify = json.loads(capsys.readouterr().out)
    assert verify["archive"]["archive_sha256"] == archive_pin
    assert verify["files_extracted"] == 0
    assert inspect_hpss_bundle(output.read_bytes()).archive_sha256 == archive_pin


def test_top_level_command_registration_and_replay(tmp_path, capsys):
    source, pin = recording(tmp_path)
    output = tmp_path / "sound.zip"
    cmd = args(source, output) + ["--source-sha256", pin,
                                  "--output-bits", "24", "--dither-seed", "9"]
    assert sonumio_main(cmd) == 0
    first = output.read_bytes()
    capsys.readouterr()
    assert sonumio_main(cmd) == 2
    assert capsys.readouterr().out == ""
    assert output.read_bytes() == first
    assert sonumio_main(cmd + ["--overwrite"]) == 0
    capsys.readouterr()
    assert output.read_bytes() == first


def test_bad_source_digest_fails_before_destination_creation(tmp_path, capsys):
    source, _ = recording(tmp_path)
    output = tmp_path / "will-not-exist.zip"
    assert standalone_main(args(source, output) + ["--source-sha256", "0"*64]) == 2
    assert capsys.readouterr().out == ""
    assert not output.exists()


def test_bad_output_digest_fails_without_publishing(tmp_path, capsys):
    source, pin = recording(tmp_path)
    output = tmp_path / "will-not-exist.zip"
    assert standalone_main(args(source, output) + ["--source-sha256", pin,
                     "--expected-output-sha256", "0"*64]) == 2
    assert capsys.readouterr().out == ""
    assert not output.exists()


@pytest.mark.parametrize("invalid", [
    ["--n-fft", "32"], ["--hop-frames", "0"],
    ["--harmonic-median-frames", "4"],
    ["--percussive-median-bins", "128"],
    ["--mask-power", "nan"], ["--mask-power", "9"],
    ["--maximum-archive-bytes", "1024"],
])
def test_invalid_dsp_or_budget_inputs_fail_closed(tmp_path, capsys, invalid):
    source, _ = recording(tmp_path)
    output = tmp_path / "invalid.zip"
    assert standalone_main(args(source, output) + invalid) == 2
    assert capsys.readouterr().out == ""
    assert not output.exists()


def test_no_input_destination_alias_even_with_overwrite(tmp_path, capsys):
    source, pin = recording(tmp_path)
    original = source.read_bytes()
    assert standalone_main(args(source, source) + ["--source-sha256", pin,
                                                  "--overwrite"]) == 2
    assert capsys.readouterr().out == ""
    assert source.read_bytes() == original


def test_bad_zip_digest_does_not_extract(tmp_path, capsys):
    source, _ = recording(tmp_path)
    archive = tmp_path / "stems.zip"
    assert standalone_main(args(source, archive)) == 0
    capsys.readouterr()
    assert standalone_main(["hpss-verify", "--source", str(archive),
                            "--expected-sha256", "0"*64]) == 2
    assert capsys.readouterr().out == ""
    assert sorted(item.name for item in tmp_path.iterdir()) == ["stems.zip", "voice.wav"]


def test_invalid_output_extension_is_rejected(tmp_path, capsys):
    source, _ = recording(tmp_path)
    output = tmp_path / "stems.wav"
    assert standalone_main(args(source, output)) == 2
    assert not output.exists()
    assert capsys.readouterr().out == ""


def test_optional_parent_creation(tmp_path, capsys):
    source, _ = recording(tmp_path)
    output = tmp_path / "nested" / "archive.zip"
    assert standalone_main(args(source, output)) == 2
    assert not output.parent.exists()
    capsys.readouterr()
    assert standalone_main(args(source, output) + ["--create-parent"]) == 0
    assert output.exists()


def test_verify_missing_archive_fails_without_traceback(tmp_path, capsys):
    missing = tmp_path / "missing.zip"
    assert standalone_main(["hpss-verify", "--source", str(missing)]) == 2
    stdout, stderr = capsys.readouterr()
    assert stdout == ""
    assert "Sonumio HPSS:" in stderr


def test_audit_compares_original_verified_wav_without_writing(tmp_path, capsys):
    source, pin = recording(tmp_path)
    output = tmp_path / "stems.zip"
    assert standalone_main(args(source, output)) == 0
    capsys.readouterr()
    package_pin = hashlib.sha256(output.read_bytes()).hexdigest()
    cmd = ["hpss-audit", "--source", str(source),
           "--source-sha256", pin, "--archive", str(output),
           "--archive-sha256", package_pin]
    assert standalone_main(cmd) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["input_source_sha256"] == pin
    assert receipt["analysis"]["source_matches_pinned_digest"] is True
    assert receipt["analysis"]["channels"] == 1
    assert receipt["analysis"]["total_error_rms"] < .001
    assert receipt["analysis"]["worst_channel_correlation"] > .999
    assert receipt["files_extracted"] == 0
    assert receipt["audio_written"] is False
    assert sorted(item.name for item in tmp_path.iterdir()) == ["stems.zip", "voice.wav"]
    assert sonumio_main(cmd) == 0
    assert json.loads(capsys.readouterr().out) == receipt


def test_audit_rejects_invalid_source_digest(tmp_path, capsys):
    source, _ = recording(tmp_path)
    output = tmp_path / "stems.zip"
    assert standalone_main(args(source, output)) == 0
    capsys.readouterr()
    assert standalone_main(["hpss-audit", "--source", str(source),
         "--source-sha256", "0"*64, "--archive", str(output)]) == 2
    assert capsys.readouterr().out == ""


def test_audit_rejects_wrong_zip_digest_without_extraction(tmp_path, capsys):
    source, pin = recording(tmp_path)
    output = tmp_path / "stems.zip"
    assert standalone_main(args(source, output)) == 0
    capsys.readouterr()
    assert standalone_main(["hpss-audit", "--source", str(source),
         "--source-sha256", pin, "--archive", str(output),
         "--archive-sha256", "0"*64]) == 2
    assert capsys.readouterr().out == ""
    assert len(list(tmp_path.iterdir())) == 2
