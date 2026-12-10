"""CLI preview must never modify a project or emit partial JSON."""
import json

from sonumio.audio_core.sample_bank_edit import (
    ProjectCommand, ProjectTransaction, encode_transaction,
)
from sonumio.audio_core.sample_bank_edit_cli import main
from sonumio.audio_core.sample_bank_project import parse_project, project_sha256
from test_audio_core_sample_bank_project import project_files


def test_receipt_and_edited_project_output(project_files, tmp_path, capsys):
    project, path, _ = project_files
    raw = path.read_bytes()
    transaction = ProjectTransaction(project_sha256(project),
                                     (ProjectCommand.create({"op": "reorder", "order": [1, 0]}),))
    edits = tmp_path / "edit.json"
    edits.write_bytes(encode_transaction(transaction))
    assert main([str(path), str(edits)]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["changed"]
    assert main([str(path), str(edits), "--project-only"]) == 0
    updated = parse_project(capsys.readouterr().out.encode())
    assert project_sha256(updated) == receipt["project_sha256"]
    assert path.read_bytes() == raw


def test_bad_transaction_returns_no_stdout(project_files, tmp_path, capsys):
    project, path, _ = project_files
    edits = tmp_path / "edit.json"
    tx = ProjectTransaction("0"*64, (ProjectCommand.create({"op": "reorder", "order": [1, 0]}),))
    edits.write_bytes(encode_transaction(tx))
    assert main([str(path), str(edits)]) == 2
    output = capsys.readouterr()
    assert output.out == ""
    assert "Stale" in output.err
