from hashlib import sha256
import json
import os

import pytest

from sonumio.audio_core.sample_bank_sequence import Arrangement, Pattern, Placement, Step, TempoMap, TempoPoint, SequenceError, SequenceLimitError
from sonumio.audio_core.sample_bank_sequence_io import encode_arrangement, MAX_JSON_BYTES
from sonumio.audio_core.sample_bank_sequence_cli import compile_file, read_plan_bytes, parse_slice_lengths, main


@pytest.fixture
def local_plan(tmp_path):
    path = tmp_path / "plan.json"
    plan = Arrangement(TempoMap(480, (TempoPoint(0, 500000),)), 480,
                       (Pattern("beat", 480, (Step("x", 0, 0),)),), (Placement("a", "beat", 0),))
    path.write_bytes(encode_arrangement(plan))
    return path


def options():
    return dict(sample_rate=8000, source_channels=1, slice_lengths=(20,))


def test_file_capture_and_both_pins(local_plan):
    raw = sha256(local_plan.read_bytes()).hexdigest()
    first = compile_file(local_plan, **options())
    second = compile_file(local_plan, **options(), expected_sha256=raw,
                          expected_schedule_sha256=first["schedule_sha256"])
    assert second["input_bytes_sha256"] == raw
    assert second["schedule_sha256_pinned"]
    assert second["input_sha256_pinned"]
    assert not second["source_audio_verified"]
    assert not second["audio_rendered"]
    assert first["schedule"] == second["schedule"]


def test_raw_digest_changes_with_whitespace_not_canonical_schedule(local_plan):
    first = compile_file(local_plan, **options())
    local_plan.write_bytes(b"  " + local_plan.read_bytes())
    second = compile_file(local_plan, **options())
    assert second["input_bytes_sha256"] != first["input_bytes_sha256"]
    assert second["canonical_arrangement_sha256"] == first["canonical_arrangement_sha256"]
    assert second["schedule_sha256"] == first["schedule_sha256"]


@pytest.mark.parametrize("kwargs", [{"expected_sha256": "0" * 64}, {"expected_schedule_sha256": "0" * 64},
    {"expected_sha256": "X" * 64}, {"expected_schedule_sha256": ""}])
def test_wrong_digest_rejected(local_plan, kwargs):
    with pytest.raises(SequenceError):
        compile_file(local_plan, **options(), **kwargs)


def test_nonfile_and_size_rejection(tmp_path):
    with pytest.raises(SequenceError):
        read_plan_bytes(tmp_path)
    with pytest.raises(SequenceError):
        read_plan_bytes(tmp_path / "missing")
    file = tmp_path / "big.json"
    file.write_bytes(b"")
    with pytest.raises(SequenceLimitError):
        read_plan_bytes(file)
    with file.open("wb") as stream:
        stream.truncate(MAX_JSON_BYTES + 1)
    with pytest.raises(SequenceLimitError):
        read_plan_bytes(file)


def test_symlink_rejected(local_plan, tmp_path):
    link = tmp_path / "link.json"
    try:
        link.symlink_to(local_plan)
    except OSError:
        pytest.skip("Symlinks unavailable")
    with pytest.raises(SequenceError):
        read_plan_bytes(link)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX FIFO only")
def test_fifo_rejected_without_open(tmp_path):
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    with pytest.raises(SequenceError):
        read_plan_bytes(fifo)


@pytest.mark.parametrize("bad", ["", "1,", "1,,2", "-1", "0", "1.0", "01", "+2", "1, 2", "１", "9" * 40, "1," * 1024 + "1"])
def test_invalid_slice_arguments(bad):
    with pytest.raises(SequenceError):
        parse_slice_lengths(bad)


def test_cli_success_and_failure_have_disjoint_streams(local_plan, capsys):
    args = [str(local_plan), "--sample-rate", "8000", "--source-channels", "1", "--slice-frames", "20"]
    assert main(args) == 0
    captured = capsys.readouterr()
    assert not captured.err
    assert json.loads(captured.out)["schedule"]["output_frames"] == 4000
    assert main(args + ["--expected-sha256", "0" * 64]) == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert "SHA-256 mismatch" in captured.err
