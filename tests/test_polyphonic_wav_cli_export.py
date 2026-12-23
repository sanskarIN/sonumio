"""Explicit export checks through the advertised score renderer."""
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import wave

import pytest

from sonumio.audio_core.sample_instrument_cli import main


ROOT = Path(__file__).resolve().parents[1]


def score(channels=1):
    return {
        "format": "sonumio-polyphonic-score-v1",
        "settings": {"sample_rate": 24000, "channels": channels, "polyphony": 2},
        "duration_frames": 5001,
        "notes": [
            {"identity": "one", "start": 61, "stop": 1038, "key": 60,
             "instrument": "sine", "velocity": 103, "pan": -.4},
            {"identity": "two", "start": 421, "stop": 1739, "key": 67,
             "instrument": "sine", "velocity": 83, "pan": .67},
        ],
    }


def write_score(path, document):
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def call_cli(*args):
    env = os.environ | {
        "PYTHONPATH": str(ROOT / "src"), "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    return subprocess.run(
        [sys.executable, "-B", "-m", "sonumio.audio_core.sample_instrument_cli", *map(str, args)],
        cwd=ROOT, env=env, capture_output=True, check=False, text=True, timeout=30,
    )


def wav_chunks(raw):
    assert raw[:4] == b"RIFF" and raw[8:12] == b"WAVE"
    assert int.from_bytes(raw[4:8], "little") == len(raw) - 8
    offset = 12
    chunks = []
    while offset < len(raw):
        tag = raw[offset:offset+4]
        size = int.from_bytes(raw[offset+4:offset+8], "little")
        end = offset + 8 + size
        assert end + (size & 1) <= len(raw)
        if size & 1:
            assert raw[end] == 0
        chunks.append((tag, raw[offset+8:end]))
        offset = end + (size & 1)
    assert offset == len(raw)
    return chunks


@pytest.mark.parametrize(("kind", "channels", "tag", "bits"), [
    ("pcm16", 2, 1, 16),
    ("pcm24", 1, 1, 24),
    ("float32", 2, 3, 32),
])
def test_public_cli_stream_format_headers_frames_and_hash(tmp_path, kind, channels, tag, bits):
    source = write_score(tmp_path / "two voices.json", score(channels))
    target = tmp_path / "explicit format.wav"
    done = call_cli("synthesize", source, "--output", target, "--overwrite",
                    "--block-frames", 209, "--wav-format", kind)
    assert done.returncode == 0, done.stderr
    receipt = json.loads(done.stdout)
    raw = target.read_bytes()
    assert receipt["sha256"] == sha256(raw).hexdigest()
    assert receipt["score_sha256"] == sha256(source.read_bytes()).hexdigest()
    assert receipt["bytes_written"] == len(raw)
    assert (receipt["sample_rate"], receipt["channels"], receipt["bits"], receipt["frames"]) == (
        24000, channels, bits, 5001,
    )
    assert receipt["wav_format"] == kind and receipt["wav_transport"] == "exact-frame-stream-v1"
    assert receipt["clipping"] == 0
    chunks = wav_chunks(raw)
    assert chunks[0][0] == b"fmt " and chunks[-1][0] == b"data"
    align = channels * bits // 8
    expected = (tag, channels, 24000, 24000 * align, align, bits)
    assert struct.unpack("<HHIIHH", chunks[0][1][:16]) == expected
    data = chunks[-1][1]
    assert len(data) == 5001 * align
    if kind == "float32":
        assert len(chunks[0][1]) == 18 and chunks[0][1][-2:] == b"\0\0"
        assert chunks[1] == (b"fact", struct.pack("<I", 5001))
        assert len(chunks) == 3
        samples = tuple(x[0] for x in struct.iter_unpack("<f", data))
        assert any(v != 0 for v in samples)
        assert all(math.isfinite(v) and abs(v) <= 1 for v in samples)
    else:
        assert len(chunks[0][1]) == 16 and len(chunks) == 2
        with wave.open(BytesIO(raw), "rb") as reader:
            assert reader.getnframes() == 5001
            assert reader.readframes(5001) == data
    assert not list(tmp_path.glob(".sonumio-stream-*.partial"))


def test_explicit_pcm24_equals_legacy_default_wav_bytes(tmp_path):
    source = write_score(tmp_path / "score.json", score())
    default, explicit = tmp_path / "old.wav", tmp_path / "streaming.wav"
    a = call_cli("synthesize", source, "--output", default, "--overwrite", "--block-frames", 77)
    b = call_cli("synthesize", source, "--output", explicit, "--overwrite", "--block-frames", 605,
                 "--wav-format", "pcm24")
    assert a.returncode == b.returncode == 0, (a.stderr, b.stderr)
    assert default.read_bytes() == explicit.read_bytes()
    old, new = json.loads(a.stdout), json.loads(b.stdout)
    assert old["sha256"] == new["sha256"]
    assert "wav_format" not in old and "wav_transport" not in old
    assert new["quantization"] == "score-symmetric-signed24-round-even"


def test_explicit_float32_partition_preserves_bytes_and_score_receipt(tmp_path):
    fixture = ROOT / "examples/polyphonic_reverb_bus.json"
    small, large = tmp_path / "small.wav", tmp_path / "large.wav"
    a = call_cli("synthesize", fixture, "--output", small, "--overwrite",
                 "--block-frames", 137, "--wav-format", "float32")
    b = call_cli("synthesize", fixture, "--output", large, "--overwrite",
                 "--block-frames", 1021, "--wav-format", "float32")
    assert a.returncode == b.returncode == 0, (a.stderr, b.stderr)
    assert small.read_bytes() == large.read_bytes()
    assert json.loads(a.stdout)["post_mix_reverb"] == json.loads(b.stdout)["post_mix_reverb"]


@pytest.mark.parametrize("failure", ["corrupt-json", "wrong-digest", "short-tail"])
def test_cli_stream_failure_keeps_destination_and_removes_scratch(tmp_path, failure):
    plan = tmp_path / "input.json"
    target = tmp_path / "protected.wav"
    target.write_bytes(b"ORIGINAL")
    opts = ["--overwrite", "--wav-format", "float32", "--block-frames", "907"]
    if failure == "corrupt-json":
        plan.write_bytes(b'{"format":"sonumio-polyphonic-score-v1","notes":[;')
    elif failure == "wrong-digest":
        write_score(plan, score())
        opts += ["--expected-output-sha256", "0" * 64]
    else:
        document = score(channels=2)
        document.pop("duration_frames")
        document["reverb_bus"] = {
            "wet": 1, "rt60_seconds": 1.2, "comb_delays_seconds": [.2],
            "diffuser_delays_seconds": [], "tail_frames": 1,
        }
        write_score(plan, document)
    done = call_cli("synthesize", plan, "--output", target, *opts)
    assert done.returncode == 2, done.stderr
    assert not done.stdout
    assert {"corrupt-json": "invalid score JSON", "wrong-digest": "SHA256 mismatch",
            "short-tail": "tail_frames exhausted"}[failure] in done.stderr
    assert target.read_bytes() == b"ORIGINAL"
    assert not list(tmp_path.glob(".sonumio-stream-*.partial"))


def test_public_cli_no_link_support_fails_without_overwrite_fallback(tmp_path, monkeypatch, capsys):
    from sonumio.audio_core import wave_stream

    source = write_score(tmp_path / "score.json", score())
    dest = tmp_path / "no-link.wav"
    def no_link(*_args):
        raise OSError("test filesystem has no hard links")

    def never_replace(*_args):
        pytest.fail("no-clobber mode must not fall through to replacement")

    monkeypatch.setattr(wave_stream.os, "link", no_link)
    monkeypatch.setattr(wave_stream.os, "replace", never_replace)
    code = main(["synthesize", str(source), "--output", str(dest), "--wav-format", "pcm16"])
    captured = capsys.readouterr()
    assert code == 2 and not dest.exists()
    assert "Atomic no-clobber WAV output unsupported" in captured.err
    assert not captured.out
    assert not list(tmp_path.glob(".sonumio-stream-*.partial"))


def test_only_json_score_command_advertises_wave_option():
    score_help = call_cli("synthesize", "--help")
    midi_help = call_cli("synthesize-midi", "--help")
    assert score_help.returncode == midi_help.returncode == 0
    assert "--wav-format" in score_help.stdout
    assert "--wav-format" not in midi_help.stdout
