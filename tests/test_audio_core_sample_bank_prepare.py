"""Verified source capture and path-free project preparation regression tests."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import pytest

from sonumio.audio_core.errors import AudioContractError
from sonumio.audio_core.sample_bank import BankSlice
from sonumio.audio_core.sample_bank_prepare import (
    SourceCapture, capture_sources, parse_capture_slots, prepare_bank, prepare_bank_file,
)
from sonumio.audio_core.sample_bank_prepare_cli import main
from sonumio.audio_core.sample_bank_project import (
    ExportFormat, inspect_project, load_project, parse_project, render_project,
)
from sonumio.audio_core.sample_bank_sequence import SequenceError
from sonumio.audio_core.sample_bank_sequence_io import canonical_bytes, arrangement_record
from sonumio.audio_core.sample_slicer import SampleSlice
from test_audio_core_sample_bank_project import project_files, write_source

ERRORS = (SequenceError, AudioContractError)


@pytest.fixture
def preparation(project_files, tmp_path):
    project, _, paths = project_files
    arrangement = tmp_path / "arrangement.json"
    arrangement.write_bytes(canonical_bytes(arrangement_record(project.arrangement)))
    sources = tuple(SourceCapture(key, path) for key, path in paths.items())
    return project, arrangement, sources, paths


def test_prepare_pins_actual_pcm_and_matches_loaded_inspection(preparation, tmp_path):
    project, arrangement, sources, paths = preparation
    result = prepare_bank_file(arrangement, sources, project.slices)
    document = tmp_path / "prepared.json"
    document.write_bytes(result.document)
    loaded = load_project(document, bindings=paths)
    assert all(item.pcm_sha256 is not None for item in loaded.project.sources)
    assert [item.wav_sha256 for item in loaded.project.sources] == [
        sha256(paths[item.id].read_bytes()).hexdigest() for item in loaded.project.sources
    ]
    assert result.inspection == inspect_project(loaded)
    assert result.receipt()["files_modified"] is False
    assert not result.inspection["audio_rendered"]
    assert str(tmp_path).encode() not in result.document
    assert render_project(loaded).receipt["audio_rendered"]


def test_capture_order_and_packet_size_do_not_change_document(preparation):
    project, arrangement, sources, _ = preparation
    a = prepare_bank_file(arrangement, sources, project.slices, packet_frames=1)
    b = prepare_bank_file(arrangement, sources[::-1], project.slices, packet_frames=17)
    assert a.document == b.document
    assert a.receipt() == b.receipt()


def test_digest_pins_and_gains(preparation):
    project, arrangement, sources, paths = preparation
    pins = [f"{key}={sha256(path.read_bytes()).hexdigest()}" for key, path in paths.items()]
    captures = capture_sources(paths, gains=["a=0.5"], pins=pins)
    result = prepare_bank_file(arrangement, captures, project.slices,
                               expected_arrangement_sha256=sha256(arrangement.read_bytes()).hexdigest(),
                               format=ExportFormat(24, 7))
    assert result.project.sources[0].gain == .5
    assert result.project.format == ExportFormat(24, 7)
    with pytest.raises(ERRORS):
        prepare_bank_file(arrangement, captures, project.slices, expected_arrangement_sha256="0"*64)
    with pytest.raises(ERRORS):
        prepare_bank_file(arrangement, (replace(sources[0], expected_wav_sha256="0"*64), sources[1]),
                          project.slices)


def test_rejects_mismatched_rate_and_invalid_geometry(preparation):
    project, arrangement, sources, paths = preparation
    bad = (BankSlice("a", SampleSlice(0, 101)), project.slices[1])
    with pytest.raises(ERRORS, match="exceeds"):
        prepare_bank_file(arrangement, sources, bad)
    write_source(paths["b"], .125, rate=16000)
    with pytest.raises(ERRORS, match="sample rate"):
        prepare_bank_file(arrangement, sources, project.slices)


def test_validate_references_before_opening_sources(preparation):
    project, arrangement, sources, _ = preparation
    nonexistent = replace(sources[0], path=Path("unavailable.wav"))
    with pytest.raises(ERRORS, match="bindings"):
        prepare_bank_file(arrangement, (nonexistent,), project.slices)
    with pytest.raises(ERRORS, match="Duplicate"):
        prepare_bank_file(arrangement, (nonexistent, nonexistent), project.slices)
    with pytest.raises(ERRORS, match="undeclared"):
        prepare_bank_file(arrangement, (nonexistent,), (project.slices[0],))


def test_stereo_source_cannot_be_silently_downmixed(preparation):
    project, arrangement, sources, paths = preparation
    write_source(paths["a"], .25, channels=2)
    with pytest.raises(ERRORS):
        prepare_bank_file(arrangement, sources, project.slices)


@pytest.mark.parametrize("values", [
    [], ["a"], ["a:0"], ["a:-1:2"], ["a:0:0"], ["a:01:2"],
    ["a:0:999999999"], ["../a:0:2"], ["a:0:2:\x00"], ["a:0:2:"+"x"*81],
])
def test_slice_syntax_failures(values):
    with pytest.raises(ERRORS):
        parse_capture_slots(values)


def test_slice_order_and_label_preserved():
    result = parse_capture_slots(["b:2:8:hello:world", "a:0:3"])
    assert result == (BankSlice("b", SampleSlice(2, 8, "hello:world")),
                      BankSlice("a", SampleSlice(0, 3)))


@pytest.mark.parametrize("gains,pins", [
    (["a=1", "a=0"], []), (["missing=1"], []), (["a=nan"], []),
    (["a=1.01"], []), ([], ["a=invalid"]), ([], ["x="+"a"*64]),
])
def test_assignment_validation(preparation, gains, pins):
    _, _, _, paths = preparation
    with pytest.raises(ERRORS):
        capture_sources(paths, gains=gains, pins=pins)


def test_cli_document_receipt_and_failure(preparation, capsys):
    _, arrangement, _, paths = preparation
    args = [str(arrangement)]
    for key, path in paths.items():
        args.extend(["--source", f"{key}={path}", "--slice", f"{key}:0:100"])
    assert main(args) == 0
    project_bytes = capsys.readouterr().out.encode("ascii")
    assert len(parse_project(project_bytes).sources) == 2
    assert main([*args, "--receipt"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["project_bytes_sha256"] == sha256(project_bytes).hexdigest()
    digest = report.pop("receipt_sha256")
    assert digest == sha256(canonical_bytes(report)).hexdigest()
    assert main([*args, "--expected-source", "a="+"0"*64]) == 2
    captured = capsys.readouterr()
    assert not captured.out and captured.err
