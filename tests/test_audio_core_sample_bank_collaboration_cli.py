"""CLI comparison and merge status contracts."""
import json

from sonumio.audio_core.sample_bank_collaboration_cli import main
from sonumio.audio_core.sample_bank_edit import set_source_gain, set_output
from sonumio.audio_core.sample_bank_project import encode_project, parse_project
from test_audio_core_sample_bank_project import project_files


def test_cli_diff_and_clean_merge(project_files, tmp_path, capsys):
    base, path, _ = project_files
    left, right = tmp_path / "left.json", tmp_path / "right.json"
    left.write_bytes(encode_project(set_source_gain(base, "a", .5)))
    right.write_bytes(encode_project(set_output(base, gain=.5)))
    assert main(["diff", str(path), str(left)]) == 0
    assert json.loads(capsys.readouterr().out)["change_count"] == 1
    assert main(["merge", str(path), str(left), str(right), "--project-only"]) == 0
    merged = parse_project(capsys.readouterr().out.encode())
    assert merged.arrangement.gain == .5
    assert merged.sources[0].gain == .5
    assert parse_project(path.read_bytes()) == base


def test_cli_conflicts_never_emit_partial_project(project_files, tmp_path, capsys):
    base, path, _ = project_files
    left, right = tmp_path / "left.json", tmp_path / "right.json"
    left.write_bytes(encode_project(set_source_gain(base, "a", .2)))
    right.write_bytes(encode_project(set_source_gain(base, "a", .7)))
    command = ["merge", str(path), str(left), str(right)]
    assert main(command) == 3
    assert json.loads(capsys.readouterr().out)["conflict_count"] == 1
    assert main([*command, "--project-only"]) == 3
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "conflicts" in captured.err
