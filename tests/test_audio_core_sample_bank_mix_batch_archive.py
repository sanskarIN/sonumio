"""Canonical batch transport, replay forgery detection and safe publication."""
from dataclasses import replace
from hashlib import sha256
import io
import json
import os
import zipfile

import pytest

from sonumio.audio_core.errors import AudioContractError
from sonumio.audio_core.sample_bank_mix_batch import MixQualityGate, encode_mix_batch
from sonumio.audio_core.sample_bank_mix_batch_archive import (
    BATCH, RECEIPT, _encode, create_mix_batch_archive, export_mix_batch_archive,
    read_mix_batch_archive, verify_mix_batch_archive,
)
from sonumio.audio_core.sample_bank_mix_batch_cli import main
from sonumio.audio_core.sample_bank_sequence import SequenceError
from sonumio.audio_core.sample_bank_sequence_io import canonical_bytes
from test_audio_core_sample_bank_mix_batch import batch_setup
from test_audio_core_sample_bank_mixer_wav import mix_files
from test_audio_core_sample_bank_project import project_files

ERRORS = (SequenceError, AudioContractError, OSError)


@pytest.fixture
def archive_setup(batch_setup, mix_files, tmp_path):
    batch, stems = batch_setup
    batch_path = tmp_path / "batch.json"
    batch_path.write_bytes(encode_mix_batch(batch))
    return batch, stems, batch_path, mix_files[1]


def members(raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def repack(data, *, receipt=None):
    return _encode(data[BATCH],
                   {key[6:-4]: value for key, value in data.items() if key.startswith("mixes/")},
                   data[RECEIPT] if receipt is None else receipt)


def test_canonical_zip_and_independent_replay(archive_setup):
    batch, stems, _, _ = archive_setup
    raw = create_mix_batch_archive(batch, stems)
    assert raw == create_mix_batch_archive(batch, stems)
    assert list(members(raw)) == [BATCH, "mixes/baseline.wav", "mixes/mute.wav",
                                  "mixes/quiet.wav", RECEIPT]
    report = verify_mix_batch_archive(raw, stems, expected_sha256=sha256(raw).hexdigest())
    assert report.as_dict()["independent_mix_replay_verified"]
    assert not report.as_dict()["signature_verified"]
    assert report.receipt["all_quality_gates_passed"]


def test_changed_pcm_even_with_canonical_zip_fails_replay(archive_setup):
    batch, stems, _, _ = archive_setup
    data = members(create_mix_batch_archive(batch, stems))
    changed = bytearray(data["mixes/quiet.wav"])
    changed[-1] ^= 1
    data["mixes/quiet.wav"] = bytes(changed)
    with pytest.raises(ERRORS, match="WAV independent replay"):
        verify_mix_batch_archive(repack(data), stems)


def test_forged_receipt_with_fresh_hash_fails_replay(archive_setup):
    batch, stems, _, _ = archive_setup
    data = members(create_mix_batch_archive(batch, stems))
    receipt = json.loads(data[RECEIPT])
    receipt["all_quality_gates_passed"] = False
    receipt.pop("receipt_sha256")
    receipt["receipt_sha256"] = sha256(canonical_bytes(receipt)).hexdigest()
    with pytest.raises(ERRORS, match="receipt independent replay"):
        verify_mix_batch_archive(repack(data, receipt=canonical_bytes(receipt)), stems)


def test_reject_extra_member_and_compressed_members(archive_setup):
    batch, stems, _, _ = archive_setup
    data = members(create_mix_batch_archive(batch, stems))
    for compression, extra in ((zipfile.ZIP_DEFLATED, False), (zipfile.ZIP_STORED, True)):
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w", compression=compression) as archive:
            for name, raw in data.items():
                archive.writestr(name, raw)
            if extra:
                archive.writestr("extra.txt", b"extra")
        with pytest.raises(ERRORS):
            verify_mix_batch_archive(output.getvalue(), stems)


def test_export_and_verify_file_with_pins(archive_setup, tmp_path):
    _, _, batch_path, stems_path = archive_setup
    target = tmp_path / "renders.zip"
    result = export_mix_batch_archive(batch_path, stems_path, target,
                                     expected_batch_bytes_sha256=sha256(batch_path.read_bytes()).hexdigest())
    assert result.as_dict() == read_mix_batch_archive(
        target, stems_path, expected_sha256=result.archive_sha256,
    ).as_dict()
    with pytest.raises(ERRORS):
        read_mix_batch_archive(target, stems_path, expected_sha256="0"*64)


def test_no_clobber_and_quality_gate_failure(archive_setup, tmp_path):
    batch, _, batch_path, stems_path = archive_setup
    target = tmp_path / "renders.zip"
    target.write_bytes(b"previous")
    with pytest.raises(ERRORS):
        export_mix_batch_archive(batch_path, stems_path, target)
    assert target.read_bytes() == b"previous"
    batch_path.write_bytes(encode_mix_batch(replace(batch, baseline_quality=MixQualityGate(max_peak=.001))))
    with pytest.raises(ERRORS):
        export_mix_batch_archive(batch_path, stems_path, target, overwrite=True)
    assert target.read_bytes() == b"previous"


def test_reject_hardlink_alias(archive_setup, tmp_path):
    _, _, batch_path, stems_path = archive_setup
    target = tmp_path / "alias.zip"
    try:
        os.link(stems_path, target)
    except OSError:
        pytest.skip("Hard links not supported")
    with pytest.raises(ERRORS, match="aliases"):
        export_mix_batch_archive(batch_path, stems_path, target, overwrite=True)


def test_cli_inspect_create_verify(archive_setup, tmp_path, capsys):
    _, _, batch_path, stems_path = archive_setup
    target = tmp_path / "new" / "batch.zip"
    assert main(["inspect", str(batch_path), str(stems_path)]) == 0
    assert not json.loads(capsys.readouterr().out)["audio_rendered"]
    assert main(["create", str(batch_path), str(stems_path), str(target), "--create-parent"]) == 0
    created = json.loads(capsys.readouterr().out)
    assert main(["verify", str(stems_path), str(target),
                 "--expected-archive-sha256", created["archive_sha256"]]) == 0
    assert json.loads(capsys.readouterr().out) == created
    assert main(["verify", str(stems_path), str(target),
                 "--expected-archive-sha256", "0"*64]) == 2
    assert not capsys.readouterr().out
