"""Installed command-family dispatch without duplicated parser contracts."""
import importlib

import pytest

from sonumio.cli import main as root_main
from sonumio.sample_bank_cli import main, _COMMANDS


def test_root_help_lists_sample_bank(capsys):
    with pytest.raises(SystemExit) as exc:
        root_main(["--help"])
    assert exc.value.code == 0
    assert "sample-bank" in capsys.readouterr().out


def test_family_help_and_missing_command(capsys):
    assert root_main(["sample-bank", "--help"]) == 0
    output = capsys.readouterr().out
    for name in _COMMANDS:
        assert name in output
    assert main([]) == 2


@pytest.mark.parametrize("command", tuple(_COMMANDS))
def test_all_commands_delegate_help(command, capsys):
    with pytest.raises(SystemExit) as exc:
        root_main(["sample-bank", command, "--help"])
    assert exc.value.code == 0
    assert "usage:" in capsys.readouterr().out


def test_unknown_family_command_fails(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["unknown"])
    assert exc.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def test_delegation_keeps_exit_status_and_arguments(monkeypatch):
    module = importlib.import_module("sonumio.audio_core.sample_bank_mixer_cli")
    calls = []
    def delegate(argv):
        calls.append(argv)
        return 3
    monkeypatch.setattr(module, "main", delegate)
    assert root_main(["sample-bank", "mix", "verify", "a.json", "b.zip", "out.wav"]) == 3
    assert calls == [["verify", "a.json", "b.zip", "out.wav"]]
