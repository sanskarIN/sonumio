"""Command line project workflow; no partial JSON on failure."""
import json
import pytest

from sonumio.audio_core.sample_bank_project_cli import main, parse_bindings
from sonumio.audio_core.sample_bank_sequence import SequenceError
from test_audio_core_sample_bank_project import project_files


def args(path, sources):
    result = [str(path)]
    for key, value in sources.items():
        result.extend(["--source", f"{key}={value}"])
    return result


def test_cli_inspect_render_verify(project_files, tmp_path, capsys):
    _, path, sources = project_files
    target = tmp_path / "mix.wav"
    assert main(["inspect", *args(path, sources)]) == 0
    inspection = json.loads(capsys.readouterr().out)
    assert inspection["audio_rendered"] is False
    assert main(["render", str(path), str(target), *args(path, sources)[1:]]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["audio_rendered"] is True
    assert main(["verify", str(path), str(target), *args(path, sources)[1:],
                 "--expected-wav-sha256", receipt["wav_sha256"]]) == 0
    assert json.loads(capsys.readouterr().out) == receipt


def test_cli_bad_source_pin_fails_closed(project_files, tmp_path, capsys):
    _, path, sources = project_files
    target = tmp_path / "mix.wav"
    assert main(["render", str(path), str(target), *args(path, sources)[1:],
                 "--expected-bank-sha256", "0"*64]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "SHA-256 mismatch" in captured.err
    assert not target.exists()


@pytest.mark.parametrize("bad", [[], ["missing"], ["a="], ["=file"], ["a=x", "a=y"],
                                 ["../a=x"], ["a=\x00"], ["a=x"]*17])
def test_binding_parser_rejects_invalid_input(bad):
    with pytest.raises(SequenceError):
        parse_bindings(bad)


def test_binding_parser_preserves_equals_inside_path():
    assert str(parse_bindings(["a=some=name.wav"])["a"]) == "some=name.wav"
