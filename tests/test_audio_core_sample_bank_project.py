"""End-to-end PCM project loading, render pins and safe publication."""
from dataclasses import replace
from hashlib import sha256
import json
import os

import numpy as np
import pytest

from sonumio.audio_core.contracts import make_buffer
from sonumio.audio_core.dither import QuantizationSettings
from sonumio.audio_core.errors import AudioContractError
from sonumio.audio_core.sample_bank import BankRenderPins, BankSlice
from sonumio.audio_core.sample_bank_project import (
    BankProject, ExportFormat, FileSource, encode_project, export_project,
    inspect_project, load_project, parse_project, project_sha256,
    render_project, verify_project_wav,
)
from sonumio.audio_core.sample_bank_sequence import (
    Arrangement, Pattern, Placement, Step, TempoMap, TempoPoint, SequenceError,
)
from sonumio.audio_core.sample_slicer import SampleSlice
from sonumio.audio_core.waveio import encode_wav_bytes, decode_wav_bytes
from sonumio.audio_core.hashing import digest_audio

ERRORS = (SequenceError, AudioContractError)


def write_source(path, value, *, rate=8000, channels=1, frames=100):
    audio = make_buffer(np.full((channels, frames), value, dtype=np.float32), rate)
    raw = encode_wav_bytes(audio, settings=QuantizationSettings(bits=16))
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


@pytest.fixture
def project_files(tmp_path):
    sources = {"a": tmp_path / "one.wav", "b": tmp_path / "two.wav"}
    a = write_source(sources["a"], .25)
    b = write_source(sources["b"], .125)
    arrangement = Arrangement(
        TempoMap(480, (TempoPoint(0, 500000),)), 480,
        (Pattern("p", 480, (Step("a", 0, 0, fade_frames=0),
                           Step("b", 0, 1, fade_frames=0))),),
        (Placement("x", "p", 0),), channels=1, gain=1,
    )
    project = BankProject(8000, (FileSource("a", a), FileSource("b", b)),
                          (BankSlice("a", SampleSlice(0, 100)),
                           BankSlice("b", SampleSlice(0, 100))), arrangement)
    path = tmp_path / "project.json"
    path.write_bytes(encode_project(project))
    return project, path, sources


def test_project_roundtrip_and_source_order(project_files):
    project, path, _ = project_files
    decoded = parse_project(path.read_bytes())
    assert decoded == project
    assert project_sha256(project) == project_sha256(replace(project, sources=project.sources[::-1]))
    assert encode_project(decoded) == path.read_bytes()


@pytest.mark.parametrize("mutation", [
    lambda root: root.update(schema="wrong"),
    lambda root: root.update(path="outside.wav"),
    lambda root: root["sources"][0].update(path="outside.wav"),
    lambda root: root["sources"][0].update(wav_sha256="bad"),
    lambda root: root["sources"][0].update(id="b"),
    lambda root: root["sources"][0].update(gain=True),
    lambda root: root["slices"][0].update(source_id="absent"),
    lambda root: root["slices"][0].update(start_frame=100),
    lambda root: root["arrangement"]["patterns"][0]["steps"][0].update(slice_index=99),
    lambda root: root["format"].update(bits=12),
    lambda root: root["format"].update(dither_seed=-1),
])
def test_invalid_project_data(project_files, mutation):
    _, path, _ = project_files
    root = json.loads(path.read_bytes())
    mutation(root)
    with pytest.raises(ERRORS):
        parse_project(json.dumps(root).encode())


@pytest.mark.parametrize("data", [b"", b"null", b'{"schema":1,"schema":2}', b"["*17+b"]"*17,
                                  b'{"sample_rate":NaN}', b"\xff"])
def test_malformed_json(data):
    with pytest.raises(ERRORS):
        parse_project(data)


def test_inspection_and_render_report_distinction(project_files):
    _, path, sources = project_files
    loaded = load_project(path, bindings=sources)
    info = inspect_project(loaded)
    result = render_project(loaded)
    assert info["source_audio_verified"] and not info["audio_rendered"]
    assert result.receipt["audio_rendered"]
    assert info["schedule_sha256"] == result.receipt["render"]["schedule_sha256"]
    assert info["bank_sha256"] == result.receipt["render"]["bank_sha256"]
    assert info["project_sha256"] == result.receipt["project_sha256"]
    pcm = decode_wav_bytes(result.wav)
    np.testing.assert_array_equal(pcm.samples[0, :100], .375)
    np.testing.assert_array_equal(pcm.samples[0, 100:], 0)
    assert result.receipt["decoded_output_pcm_sha256"] == digest_audio(pcm)
    assert result.receipt["wav_sha256"] == sha256(result.wav).hexdigest()


def test_packetization_does_not_change_project_receipt(project_files):
    _, path, sources = project_files
    a = render_project(load_project(path, bindings=sources, packet_frames=1))
    b = render_project(load_project(path, bindings=sources, packet_frames=31))
    assert a == b


def test_digest_pins_replay_and_receipt_hash(project_files, tmp_path):
    _, path, sources = project_files
    target = tmp_path / "mix.wav"
    receipt = export_project(path, target, bindings=sources)
    inner = receipt["render"]
    pins = BankRenderPins(inner["bank_sha256"], inner["arrangement_sha256"],
                          inner["schedule_sha256"], inner["output_pcm_sha256"])
    again = verify_project_wav(path, target, bindings=sources, pins=pins,
                               expected_sha256=receipt["project_bytes_sha256"],
                               expected_wav_sha256=receipt["wav_sha256"])
    assert receipt == again
    from sonumio.audio_core.sample_bank_sequence_io import canonical_bytes
    unsigned = dict(receipt)
    claimed = unsigned.pop("receipt_sha256")
    assert claimed == sha256(canonical_bytes(unsigned)).hexdigest()


@pytest.mark.parametrize("field", ["bank", "arrangement", "schedule", "output_pcm"])
def test_pin_failure_leaves_no_output(project_files, tmp_path, field):
    _, path, sources = project_files
    target = tmp_path / "absent" / "mix.wav"
    with pytest.raises(ERRORS, match="SHA-256 mismatch"):
        export_project(path, target, bindings=sources,
                       pins=replace(BankRenderPins(), **{field: "0"*64}), create_parent=True)
    assert not target.parent.exists()


def test_output_wav_pin_failure_preserves_existing_file(project_files, tmp_path):
    _, path, sources = project_files
    target = tmp_path / "mix.wav"
    target.write_bytes(b"existing")
    with pytest.raises(ERRORS, match="SHA-256 mismatch"):
        export_project(path, target, bindings=sources, overwrite=True, expected_wav_sha256="0"*64)
    assert target.read_bytes() == b"existing"


def test_no_clobber_and_explicit_overwrite(project_files, tmp_path):
    _, path, sources = project_files
    target = tmp_path / "mix.wav"
    target.write_bytes(b"existing")
    with pytest.raises(ERRORS):
        export_project(path, target, bindings=sources)
    assert target.read_bytes() == b"existing"
    receipt = export_project(path, target, bindings=sources, overwrite=True)
    assert sha256(target.read_bytes()).hexdigest() == receipt["wav_sha256"]
    assert not list(tmp_path.glob("*.partial"))


def test_source_hash_mismatch_and_binding_validation(project_files):
    _, path, sources = project_files
    with pytest.raises(ERRORS):
        load_project(path, bindings={"a": sources["a"]})
    with pytest.raises(ERRORS):
        load_project(path, bindings={**sources, "extra": sources["a"]})
    write_source(sources["a"], .75)
    with pytest.raises(ERRORS):
        load_project(path, bindings=sources)


def test_pinned_source_pcm_and_sample_clock(project_files):
    project, path, sources = project_files
    updated = replace(project, sources=(replace(project.sources[0], pcm_sha256="0"*64),
                                        project.sources[1]))
    path.write_bytes(encode_project(updated))
    with pytest.raises(ERRORS, match="PCM SHA-256"):
        load_project(path, bindings=sources)
    digest = write_source(sources["a"], .25, rate=16000)
    updated = replace(project, sources=(replace(project.sources[0], wav_sha256=digest),
                                        project.sources[1]))
    path.write_bytes(encode_project(updated))
    with pytest.raises(ERRORS, match="sample rate"):
        load_project(path, bindings=sources)


def test_output_must_not_overwrite_source(project_files, tmp_path):
    _, path, sources = project_files
    original = sources["a"].read_bytes()
    with pytest.raises(ERRORS, match="differ"):
        export_project(path, sources["a"], bindings=sources, overwrite=True)
    assert sources["a"].read_bytes() == original
    alias = tmp_path / "alias.wav"
    try:
        os.link(sources["a"], alias)
    except OSError:
        pytest.skip("Hard links unavailable")
    with pytest.raises(ERRORS, match="aliases"):
        export_project(path, alias, bindings=sources, overwrite=True)
    assert alias.read_bytes() == original


def test_overrange_rejected_not_silently_clipped(project_files, tmp_path):
    project, path, sources = project_files
    a = write_source(sources["a"], .75)
    b = write_source(sources["b"], .75)
    path.write_bytes(encode_project(replace(project, sources=(FileSource("a", a), FileSource("b", b)))))
    target = tmp_path / "mix.wav"
    with pytest.raises(ERRORS, match="normalized"):
        export_project(path, target, bindings=sources)
    assert not target.exists()


@pytest.mark.parametrize("bits", [8, 16, 24, 32])
def test_export_quantization_and_seed(project_files, bits):
    project, path, sources = project_files
    path.write_bytes(encode_project(replace(project, format=ExportFormat(bits, 41))))
    loaded = load_project(path, bindings=sources)
    first = render_project(loaded)
    assert first == render_project(loaded)
    assert first.receipt["format"] == {"bits": bits, "dither_seed": 41}
    assert decode_wav_bytes(first.wav).frames == 4000


def test_replay_rejects_modified_wav(project_files, tmp_path):
    _, path, sources = project_files
    target = tmp_path / "mix.wav"
    export_project(path, target, bindings=sources)
    damaged = bytearray(target.read_bytes())
    damaged[-1] ^= 1
    target.write_bytes(damaged)
    with pytest.raises(ERRORS, match="Existing WAV"):
        verify_project_wav(path, target, bindings=sources)
