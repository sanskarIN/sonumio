"""Archive-bound remix file workflow and independent replay tests."""
from dataclasses import replace
from hashlib import sha256
import json
import os

import numpy as np
import pytest

from sonumio.audio_core.errors import AudioContractError
from sonumio.audio_core.hashing import digest_audio
from sonumio.audio_core.sample_bank_mixer import MixControl
from sonumio.audio_core.sample_bank_mixer_io import encode_mix_plan, mix_plan_sha256, parse_mix_plan
from sonumio.audio_core.sample_bank_mixer_wav import (
    LoadedMixProject, export_mix_project, identity_mix_plan,
    inspect_mix_project, load_mix_project, render_mix_project,
    template_mix_plan, verify_mix_project_wav,
)
from sonumio.audio_core.sample_bank_project import ExportFormat, load_project
from sonumio.audio_core.sample_bank_stem_archive import create_stem_archive_bytes, read_stem_archive_file
from sonumio.audio_core.sample_bank_sequence import SequenceError
from sonumio.audio_core.waveio import decode_wav_bytes
from test_audio_core_sample_bank_project import project_files

ERRORS = (AudioContractError, SequenceError, OSError)


@pytest.fixture
def mix_files(project_files, tmp_path):
    _, path, sources = project_files
    loaded = load_project(path, bindings=sources)
    archive_path = tmp_path / "stems.zip"
    archive_path.write_bytes(create_stem_archive_bytes(loaded))
    plan_path = tmp_path / "mix.json"
    plan_path.write_bytes(template_mix_plan(archive_path))
    return plan_path, archive_path


def update_plan(path, transform):
    plan = parse_mix_plan(path.read_bytes())
    updated = transform(plan)
    path.write_bytes(encode_mix_plan(updated))
    return updated


def test_template_is_bound_to_archive_and_every_decoded_stem(mix_files):
    plan_path, archive_path = mix_files
    archive = read_stem_archive_file(archive_path)
    plan = parse_mix_plan(plan_path.read_bytes())
    assert plan.archive_sha256 == sha256(archive_path.read_bytes()).hexdigest()
    assert plan == identity_mix_plan(archive)
    assert {track.source_id: track.pcm_sha256 for track in plan.tracks} == {
        stem.source_id: digest_audio(stem.decoded) for stem in archive.stems
    }


def test_inspect_reports_preflight_not_render(mix_files):
    loaded = load_mix_project(*mix_files)
    report = inspect_mix_project(loaded)
    assert report["archive_pcm_verified"]
    assert not report["audio_rendered"]
    assert not report["original_source_replay_verified"]
    assert not report["archive_signature_verified"]
    assert report["compiled"]["bus_order"] == ("master",)
    assert report["plan_bytes_sha256"] == sha256(mix_files[0].read_bytes()).hexdigest()


def test_identity_mix_matches_decoded_stem_sum(mix_files):
    loaded = load_mix_project(*mix_files)
    result = render_mix_project(loaded)
    output = decode_wav_bytes(result.wav)
    expected = sum(stem.decoded.samples.astype(np.float64) for stem in loaded.archive.stems)
    assert np.allclose(output.samples, expected, atol=2 / 32768)
    assert result.receipt["audio_rendered"]
    assert result.receipt["decoded_output_pcm_sha256"] == digest_audio(output)
    assert not result.receipt["original_source_replay_verified"]


def test_remix_applies_track_controls(mix_files):
    plan_path, archive_path = mix_files
    update_plan(plan_path, lambda plan: replace(
        plan, tracks=tuple(replace(track, control=MixControl(gain=.5))
                           for track in plan.tracks),
    ))
    loaded = load_mix_project(plan_path, archive_path)
    output = decode_wav_bytes(render_mix_project(loaded).wav)
    expected = sum(stem.decoded.samples.astype(np.float64) for stem in loaded.archive.stems) * .5
    assert np.allclose(output.samples, expected, atol=2 / 32768)


@pytest.mark.parametrize("bits", [8, 16, 24, 32])
def test_export_format_and_reproducible_dither(mix_files, bits):
    plan_path, archive_path = mix_files
    update_plan(plan_path, lambda plan: replace(plan, format=ExportFormat(bits, 123)))
    loaded = load_mix_project(plan_path, archive_path)
    left = render_mix_project(loaded)
    right = render_mix_project(loaded)
    assert left == right
    assert left.receipt["encoding"]["bits"] == bits
    assert left.receipt["encoding"]["dither_seed"] == 123


def test_archive_pin_is_mandatory(mix_files):
    plan_path, archive_path = mix_files
    update_plan(plan_path, lambda plan: replace(plan, archive_sha256=None))
    with pytest.raises(ERRORS, match="archive SHA-256 pin"):
        load_mix_project(plan_path, archive_path)


def test_wrong_archive_pin_rejected(mix_files):
    plan_path, archive_path = mix_files
    update_plan(plan_path, lambda plan: replace(plan, archive_sha256="0"*64))
    with pytest.raises(ERRORS):
        load_mix_project(plan_path, archive_path)


def test_input_pcm_pin_rejected(mix_files):
    plan_path, archive_path = mix_files
    update_plan(plan_path, lambda plan: replace(
        plan, tracks=(replace(plan.tracks[0], pcm_sha256="1"*64), *plan.tracks[1:]),
    ))
    with pytest.raises(ERRORS):
        load_mix_project(plan_path, archive_path)


def test_geometry_mismatch_rejected(mix_files):
    plan_path, archive_path = mix_files
    update_plan(plan_path, lambda plan: replace(plan, frames=plan.frames + 1))
    with pytest.raises(ERRORS, match="geometry"):
        load_mix_project(plan_path, archive_path)


@pytest.mark.parametrize("pin", [
    "expected_plan_bytes_sha256", "expected_plan_sha256", "expected_archive_sha256",
])
def test_external_wrong_input_pins(mix_files, pin):
    with pytest.raises(ERRORS):
        load_mix_project(*mix_files, **{pin: "0"*64})


@pytest.mark.parametrize("pin", ["expected_output_pcm_sha256", "expected_wav_sha256"])
def test_wrong_output_pins_do_not_publish(mix_files, tmp_path, pin):
    destination = tmp_path / "remix.wav"
    with pytest.raises(ERRORS):
        export_mix_project(*mix_files, destination, **{pin: "0"*64})
    assert not destination.exists()


def test_export_and_independent_verify(mix_files, tmp_path):
    plan_path, archive_path = mix_files
    plan = parse_mix_plan(plan_path.read_bytes())
    destination = tmp_path / "remix.wav"
    receipt = export_mix_project(
        plan_path, archive_path, destination,
        expected_plan_bytes_sha256=sha256(plan_path.read_bytes()).hexdigest(),
        expected_plan_sha256=mix_plan_sha256(plan),
        expected_archive_sha256=plan.archive_sha256,
    )
    assert receipt == verify_mix_project_wav(
        plan_path, archive_path, destination,
        expected_wav_sha256=receipt["wav_sha256"],
        expected_output_pcm_sha256=receipt["render"]["output_pcm_sha256"],
    )
    assert sha256(destination.read_bytes()).hexdigest() == receipt["wav_sha256"]
    destination.write_bytes(destination.read_bytes() + b"x")
    with pytest.raises(ERRORS):
        verify_mix_project_wav(plan_path, archive_path, destination)


def test_no_clobber_and_failed_pin_preserve_existing(mix_files, tmp_path):
    destination = tmp_path / "remix.wav"
    destination.write_bytes(b"existing")
    with pytest.raises(ERRORS):
        export_mix_project(*mix_files, destination)
    assert destination.read_bytes() == b"existing"
    with pytest.raises(ERRORS):
        export_mix_project(*mix_files, destination, overwrite=True, expected_wav_sha256="0"*64)
    assert destination.read_bytes() == b"existing"
    export_mix_project(*mix_files, destination, overwrite=True)
    assert destination.read_bytes().startswith(b"RIFF")


def test_output_hardlink_to_archive_rejected(mix_files, tmp_path):
    destination = tmp_path / "alias.wav"
    try:
        os.link(mix_files[1], destination)
    except OSError:
        pytest.skip("Hard links not supported")
    with pytest.raises(ERRORS, match="aliases"):
        export_mix_project(*mix_files, destination, overwrite=True)
    assert mix_files[1].read_bytes().startswith(b"PK")


def test_loaded_mix_constructor_rechecks_pins(mix_files):
    loaded = load_mix_project(*mix_files)
    with pytest.raises(ERRORS):
        LoadedMixProject(replace(loaded.plan, archive_sha256=None),
                         loaded.archive, loaded.input_sha256)


def test_receipt_hash_binds_every_field(mix_files):
    from sonumio.audio_core.sample_bank_sequence_io import canonical_bytes
    receipt = render_mix_project(load_mix_project(*mix_files)).receipt
    claimed = receipt.pop("receipt_sha256")
    assert claimed == sha256(canonical_bytes(receipt)).hexdigest()
