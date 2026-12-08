"""Cross-PR checks for the December 2 v0.0.4 audio-QA integration candidate.

This test intentionally exercises an integrated checkout. Standalone feature
PRs need not include this test, and a green feature PR is not merge approval.
"""
from __future__ import annotations

import importlib
import json
from pathlib import Path
import tomllib

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _scripts() -> dict[str, str]:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["scripts"]


def test_source_only_release_candidate_versions_match():
    from sonumio import __version__

    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    web = json.loads((ROOT / "web" / "package.json").read_text(encoding="utf-8"))
    assert project["version"] == __version__ == web["version"] == "0.0.4"
    assert web["private"] is True


@pytest.mark.parametrize("script", [
    "sonumio", "sonumio-sample-bank", "sonumio-wav-lra",
    "sonumio-wav-delivery-audit", "sonumio-wav-delivery-batch",
    "sonumio-wav-compare", "sonumio-wav-compare-batch",
    "sonumio-wav-align", "sonumio-audio-report",
    "sonumio-wav-stereo", "sonumio-wav-stereo-compare",
    "sonumio-wav-stereo-compare-batch", "sonumio-wav-stereo-bands",
])
def test_all_integrated_console_scripts_resolve(script):
    module_name, function_name = _scripts()[script].split(":")
    entrypoint = getattr(importlib.import_module(module_name), function_name)
    assert callable(entrypoint)


def test_all_console_scripts_are_distinct():
    scripts = _scripts()
    assert len(scripts) == len(set(scripts))
    assert all(value.count(":") == 1 for value in scripts.values())


def test_original_and_sample_bank_sequence_apis_coexist():
    from sonumio.audio_core.sample_sequence import SequencePlan
    from sonumio.audio_core.sample_bank_sequence import Arrangement
    assert SequencePlan is not Arrangement
    assert SequencePlan.__module__ != Arrangement.__module__


def test_peak_estimator_available_in_combined_cli(capsys):
    from sonumio.cli import main
    with pytest.raises(SystemExit) as error:
        main(["wav-inspect", "--help"])
    assert error.value.code == 0
    help_message = capsys.readouterr().out
    assert "--finite-sinc-peak" in help_message
    assert "--max-estimated-peak" in help_message


def test_sample_bank_command_available_in_combined_cli(capsys):
    from sonumio.cli import main
    with pytest.raises(SystemExit) as error:
        main(["--help"])
    assert error.value.code == 0
    assert "sample-bank" in capsys.readouterr().out


@pytest.mark.parametrize("module", [
    "sonumio.audio_core.sample_mix_quality",
    "sonumio.audio_core.sample_instrument_quality",
    "sonumio.audio_core.k_weighted_loudness",
    "sonumio.audio_core.loudness_range",
    "sonumio.audio_core.delivery_audit",
    "sonumio.audio_core.delivery_batch",
    "sonumio.audio_core.delivery_compare",
    "sonumio.audio_core.delivery_compare_batch",
    "sonumio.audio_core.release_alignment",
    "sonumio.audio_core.delivery_report_html",
    "sonumio.audio_core.stereo_delivery",
    "sonumio.audio_core.stereo_compare",
    "sonumio.audio_core.stereo_band_spectrum",
    "sonumio.audio_core.sample_bank",
])
def test_integrated_audio_modules_can_import(module):
    assert importlib.import_module(module) is not None
