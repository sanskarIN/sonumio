"""Rendered stem archive CLI distinguishes integrity from original replay."""
import json

from sonumio.audio_core.sample_bank_stem_archive_cli import main
from test_audio_core_sample_bank_project import project_files


def test_create_verify_and_replay(project_files, tmp_path, capsys):
    _, path, sources = project_files
    target = tmp_path / "stems.zip"
    bindings = [value for key, item in sources.items() for value in ("--source", f"{key}={item}")]
    assert main(["create", str(path), str(target), *bindings]) == 0
    created = json.loads(capsys.readouterr().out)
    assert created["original_source_replay_verified"]
    assert main(["verify", str(target)]) == 0
    assert not json.loads(capsys.readouterr().out)["original_source_replay_verified"]
    assert main(["verify", str(target), "--project", str(path), *bindings,
                 "--expected-archive-sha256", created["archive_sha256"]]) == 0
    assert json.loads(capsys.readouterr().out) == created


def test_replay_requires_project(tmp_path, capsys):
    assert main(["verify", str(tmp_path / "missing.zip"), "--source", "a=x.wav"]) == 2
    result = capsys.readouterr()
    assert result.out == ""
    assert "project" in result.err
