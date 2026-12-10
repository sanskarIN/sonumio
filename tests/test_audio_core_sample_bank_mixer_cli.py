"""CLI template, inspect, render and verification contracts."""
import json

from sonumio.audio_core.sample_bank_mixer_cli import main
from sonumio.audio_core.sample_bank_mixer_io import parse_mix_plan
from test_audio_core_sample_bank_mixer_wav import mix_files
from test_audio_core_sample_bank_project import project_files


def test_cli_complete_remix_workflow(mix_files, tmp_path, capsys):
    plan_path, archive = mix_files
    assert main(["template", str(archive), "--bits", "24"]) == 0
    plan = parse_mix_plan(capsys.readouterr().out.encode())
    assert plan.format.bits == 24
    assert main(["inspect", str(plan_path), str(archive)]) == 0
    inspect = json.loads(capsys.readouterr().out)
    assert not inspect["audio_rendered"]
    output = tmp_path / "nested" / "mix.wav"
    assert main(["render", str(plan_path), str(archive), str(output), "--create-parent"]) == 0
    render = json.loads(capsys.readouterr().out)
    assert main(["verify", str(plan_path), str(archive), str(output),
                 "--expected-wav-sha256", render["wav_sha256"]]) == 0
    assert json.loads(capsys.readouterr().out) == render


def test_cli_bad_pin_no_stdout_or_destination(mix_files, tmp_path, capsys):
    plan_path, archive = mix_files
    output = tmp_path / "mix.wav"
    assert main(["render", str(plan_path), str(archive), str(output),
                 "--expected-wav-sha256", "0"*64]) == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert "SHA-256" in captured.err
    assert not output.exists()


def test_cli_bad_archive_no_template(tmp_path, capsys):
    archive = tmp_path / "fake.zip"
    archive.write_bytes(b"not a ZIP")
    assert main(["template", str(archive)]) == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert captured.err
