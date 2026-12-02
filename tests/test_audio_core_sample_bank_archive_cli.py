"""Project archive CLI integration."""
import json

from sonumio.audio_core.sample_bank_archive_cli import main
from test_audio_core_sample_bank_project import project_files


def test_cli_create_and_verify(project_files, tmp_path, capsys):
    _, path, sources = project_files
    target = tmp_path / "bundle.zip"
    args = ["create", str(path), str(target)]
    for key, value in sources.items():
        args.extend(["--source", f"{key}={value}"])
    assert main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert main(["verify", str(target), "--expected-archive-sha256",
                 result["archive_sha256"]]) == 0
    assert json.loads(capsys.readouterr().out) == result
    assert result["replay_verified"]


def test_cli_bad_archive_no_json(tmp_path, capsys):
    target = tmp_path / "bad.zip"
    target.write_bytes(b"not zip")
    assert main(["verify", str(target)]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "sample-bank-archive:" in captured.err
