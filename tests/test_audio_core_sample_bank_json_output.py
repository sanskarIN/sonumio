"""Atomic document publication and authoring CLI integration."""
from hashlib import sha256
import json
import os
from pathlib import Path

import pytest

from sonumio.audio_core.errors import AudioContractError
from sonumio.audio_core.sample_bank_json_output import publish_json_document
from sonumio.audio_core.sample_bank_prepare_cli import main as prepare
from sonumio.audio_core.sample_bank_project import parse_project, project_sha256
from sonumio.audio_core.sample_bank_edit import ProjectCommand, ProjectTransaction, encode_transaction
from sonumio.audio_core.sample_bank_edit_cli import main as edit
from sonumio.audio_core.sample_bank_mixer_cli import main as mix
from sonumio.audio_core.sample_bank_mixer_io import parse_mix_plan, mix_plan_sha256
from sonumio.audio_core.sample_bank_mix_edit import MixEdit, encode_mix_edit
from sonumio.audio_core.sample_bank_mix_edit_cli import main as mix_edit
from sonumio.audio_core.sample_bank_mix_collaboration_cli import main as collaborate
from sonumio.audio_core.sample_bank_sequence import SequenceError
from sonumio.audio_core.sample_bank_sequence_io import canonical_bytes
from test_audio_core_sample_bank_prepare import preparation
from test_audio_core_sample_bank_project import project_files
from test_audio_core_sample_bank_mixer_wav import mix_files

ERRORS = (AudioContractError, SequenceError, OSError)


def test_publish_exact_bytes_and_no_clobber(tmp_path):
    raw = canonical_bytes({"schema": "test", "gain": .5})
    target = tmp_path / "nested" / "out.json"
    digest = sha256(raw).hexdigest()
    report = publish_json_document(raw, target, expected_sha256=digest, create_parent=True)
    assert target.read_bytes() == raw
    assert report["document_sha256"] == digest and report["published"]
    claimed = report.pop("receipt_sha256")
    assert claimed == sha256(canonical_bytes(report)).hexdigest()
    with pytest.raises(ERRORS):
        publish_json_document(raw, target)
    new = canonical_bytes({"schema": "test", "gain": .25})
    with pytest.raises(ERRORS, match="SHA-256"):
        publish_json_document(new, target, overwrite=True, expected_sha256=digest)
    assert target.read_bytes() == raw
    publish_json_document(new, target, overwrite=True)
    assert target.read_bytes() == new
    assert not list(target.parent.glob("*.partial"))


@pytest.mark.parametrize("raw", [b"", b'{"gain":1e999}', b'{"a":1,"a":2}', b'{"a": 1}',
                                 b'[]\n', b'\xff', b'{"a":1}\n\n'])
def test_invalid_output_is_never_published(tmp_path, raw):
    target = tmp_path / "absent" / "out.json"
    with pytest.raises(ERRORS):
        publish_json_document(raw, target, create_parent=True)
    assert not target.parent.exists()


def test_digest_and_extension_preflight_precede_directory_creation(tmp_path):
    raw = canonical_bytes({"a": 1})
    target = tmp_path / "absent" / "out.json"
    with pytest.raises(ERRORS):
        publish_json_document(raw, target, expected_sha256="0"*64, create_parent=True)
    with pytest.raises(ERRORS):
        publish_json_document(raw, target.with_suffix(".wav"), create_parent=True)
    assert not target.parent.exists()


def test_input_aliases_and_symlinks_rejected(tmp_path):
    raw = canonical_bytes({"a": 1})
    source = tmp_path / "source.json"
    source.write_bytes(b"previous")
    with pytest.raises(ERRORS, match="differ"):
        publish_json_document(raw, source, inputs=(source,), overwrite=True)
    alias = tmp_path / "alias.json"
    try:
        os.link(source, alias)
    except OSError:
        pytest.skip("Hard links unavailable")
    with pytest.raises(ERRORS, match="aliases"):
        publish_json_document(raw, alias, inputs=(source,), overwrite=True)
    assert source.read_bytes() == b"previous"
    symlink = tmp_path / "link.json"
    try:
        symlink.symlink_to(source)
    except OSError:
        pytest.skip("Symlinks unavailable")
    with pytest.raises(ERRORS):
        publish_json_document(raw, symlink, overwrite=True)
    assert source.read_bytes() == b"previous"


def test_prepare_writes_project_without_shell_redirection(preparation, tmp_path, capsys):
    _, arrangement, _, sources = preparation
    target = tmp_path / "project-out.json"
    args = [str(arrangement)]
    for key, path in sources.items():
        args += ["--source", f"{key}={path}", "--slice", f"{key}:0:100"]
    assert prepare([*args, "--output-json", str(target)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["document_sha256"] == sha256(target.read_bytes()).hexdigest()
    assert len(parse_project(target.read_bytes()).sources) == 2
    original = arrangement.read_bytes()
    assert prepare([*args, "--output-json", str(arrangement), "--overwrite"]) == 2
    assert arrangement.read_bytes() == original
    assert not capsys.readouterr().out


def test_project_edit_file_output(project_files, tmp_path, capsys):
    project, source, _ = project_files
    command = ProjectCommand.create({"op": "source_gain", "source_id": "a", "gain": .5})
    transaction = ProjectTransaction(project_sha256(project), (command,))
    edit_file = tmp_path / "edit.json"
    edit_file.write_bytes(encode_transaction(transaction))
    target = tmp_path / "edited.json"
    assert edit([str(source), str(edit_file), "--project-only", "--output-json", str(target)]) == 0
    assert json.loads(capsys.readouterr().out)["published"]
    assert parse_project(target.read_bytes()).sources[0].gain == .5
    assert parse_project(source.read_bytes()).sources[0].gain == 1


def test_mix_template_and_edit_atomic_documents(mix_files, tmp_path, capsys):
    plan_path, archive = mix_files
    target = tmp_path / "template.json"
    assert mix(["template", str(archive), "--output-json", str(target)]) == 0
    assert json.loads(capsys.readouterr().out)["published"]
    plan = parse_mix_plan(target.read_bytes())
    command = MixEdit.create(mix_plan_sha256(plan), [{"op": "format", "format": {"bits": 24}}])
    transaction = tmp_path / "mix-edit.json"
    transaction.write_bytes(encode_mix_edit(command))
    edited = tmp_path / "mix-edited.json"
    assert mix_edit(["edit", str(target), str(transaction), "--output-json", str(edited)]) == 0
    assert json.loads(capsys.readouterr().out)["published"]
    assert parse_mix_plan(edited.read_bytes()).format.bits == 24
    assert parse_mix_plan(target.read_bytes()).format.bits == 16


def test_collaboration_conflict_preserves_destination(mix_files, tmp_path, capsys):
    from dataclasses import replace
    from sonumio.audio_core.sample_bank_mixer_io import encode_mix_plan
    plan_path, _ = mix_files
    plan = parse_mix_plan(plan_path.read_bytes())
    bus = plan.buses[0]
    paths = []
    for name, gain in (("left", .25), ("right", .5)):
        path = tmp_path / (name+".json")
        path.write_bytes(encode_mix_plan(replace(plan, buses=(replace(
            bus, control=replace(bus.control, gain=gain)),))))
        paths.append(path)
    target = tmp_path / "merge.json"
    target.write_bytes(b"previous")
    assert collaborate(["merge", str(plan_path), *map(str, paths),
                        "--output-json", str(target), "--overwrite"]) == 3
    result = capsys.readouterr()
    assert not json.loads(result.out)["merged"]
    assert "no output" in result.err
    assert target.read_bytes() == b"previous"


def test_stdout_pin_and_flags_without_destination(mix_files, capsys):
    _, archive = mix_files
    assert mix(["template", str(archive), "--expected-output-sha256", "0"*64]) == 2
    assert not capsys.readouterr().out
    assert mix(["template", str(archive), "--overwrite"]) == 2
    assert not capsys.readouterr().out
