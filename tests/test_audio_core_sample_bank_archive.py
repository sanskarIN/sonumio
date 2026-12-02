"""Replay integrity and hostile ZIP geometry regression tests."""
from hashlib import sha256
import io
import json
import os
import struct
import zipfile

import pytest

from sonumio.audio_core.errors import AudioContractError
from sonumio.audio_core.sample_bank_archive import (
    PROJECT, MIX, RECEIPT, create_archive_bytes, verify_archive_bytes,
    read_archive_file, export_archive, capture_archive_inputs, _encode_archive,
)
from sonumio.audio_core.sample_bank_project import load_project, render_project
from sonumio.audio_core.sample_bank_sequence import SequenceError
from sonumio.audio_core.sample_bank_sequence_io import canonical_bytes
from test_audio_core_sample_bank_project import project_files

ERRORS = (SequenceError, AudioContractError)


@pytest.fixture
def archive_inputs(project_files):
    _, path, sources = project_files
    return path.read_bytes(), {key: value.read_bytes() for key, value in sources.items()}


@pytest.fixture
def valid_archive(archive_inputs):
    return create_archive_bytes(*archive_inputs)


def members(raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        return [(name, archive.read(name)) for name in archive.namelist()]


def repack(items, *, compression=zipfile.ZIP_STORED, comment=b""):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=compression) as archive:
        for name, data in items:
            archive.writestr(name, data)
        archive.comment = comment
    return stream.getvalue()


def canonical_modified(raw, *, mix=None, receipt=None, source=None):
    files = dict(members(raw))
    sources = {name[len("sources/"):-4]: data
               for name, data in files.items() if name.startswith("sources/")}
    if source is not None:
        sources["a"] = source
    return _encode_archive(files[PROJECT], sources,
                           files[MIX] if mix is None else mix,
                           files[RECEIPT] if receipt is None else receipt)


def test_exact_replay_and_file_project_receipt(project_files, valid_archive):
    _, path, sources = project_files
    report = verify_archive_bytes(valid_archive)
    direct = render_project(load_project(path, bindings=sources))
    assert report.receipt == direct.receipt
    assert report.archive_sha256 == sha256(valid_archive).hexdigest()
    assert report.as_dict()["replay_verified"]
    assert report.as_dict()["signature_verified"] is False
    assert report.as_dict()["source_members"] == 2
    files = dict(members(valid_archive))
    assert files[MIX] == direct.wav
    assert files[PROJECT] == path.read_bytes()
    assert list(files) == [PROJECT, "sources/a.wav", "sources/b.wav", MIX, RECEIPT]


def test_deterministic_archive_and_reordered_source_map(archive_inputs):
    project, sources = archive_inputs
    first = create_archive_bytes(project, sources)
    second = create_archive_bytes(project, dict(reversed(list(sources.items()))))
    assert first == second


def test_external_digest_pin(valid_archive):
    digest = sha256(valid_archive).hexdigest()
    assert verify_archive_bytes(valid_archive, expected_sha256=digest).archive_sha256 == digest
    with pytest.raises(ERRORS, match="SHA-256"):
        verify_archive_bytes(valid_archive, expected_sha256="0"*64)


@pytest.mark.parametrize("alter", [
    lambda items: items[::-1],
    lambda items: items + [("unlisted.wav", b"x")],
    lambda items: [(name if name != "sources/a.wav" else "../escape.wav", data)
                   for name, data in items],
    lambda items: items[:-1],
])
def test_reject_unexpected_members(valid_archive, alter):
    with pytest.raises(ERRORS):
        verify_archive_bytes(repack(alter(members(valid_archive))))


def test_duplicate_names_rejected(valid_archive):
    items = members(valid_archive)
    with pytest.warns(UserWarning):
        raw = repack(items + [items[1]])
    with pytest.raises(ERRORS):
        verify_archive_bytes(raw)


@pytest.mark.parametrize("kind", ["compression", "comment", "alternate_metadata"])
def test_reject_noncanonical_zip(valid_archive, kind):
    items = members(valid_archive)
    if kind == "compression":
        raw = repack(items, compression=zipfile.ZIP_DEFLATED)
    elif kind == "comment":
        raw = repack(items, comment=b"alternate")
    else:
        raw = repack(items)
    with pytest.raises(ERRORS):
        verify_archive_bytes(raw)


@pytest.mark.parametrize("raw", [b"", b"PK\x03\x04", b"\x00"*100, bytearray(100)])
def test_invalid_archive_type_or_geometry(raw):
    with pytest.raises(ERRORS):
        verify_archive_bytes(raw)


@pytest.mark.parametrize("kind", ["truncated", "trailing", "oversized_directory", "multi_disk"])
def test_end_directory_validation(valid_archive, kind):
    if kind == "truncated":
        raw = valid_archive[:-1]
    elif kind == "trailing":
        raw = valid_archive + b"x"
    else:
        value = bytearray(valid_archive)
        if kind == "oversized_directory":
            struct.pack_into("<I", value, len(value)-10, 1000000)
        else:
            struct.pack_into("<H", value, len(value)-18, 1)
        raw = bytes(value)
    with pytest.raises(ERRORS):
        verify_archive_bytes(raw)


def test_reject_mutated_source_even_with_canonical_container(valid_archive):
    source = bytearray(dict(members(valid_archive))["sources/a.wav"])
    source[-1] ^= 1
    changed = canonical_modified(valid_archive, source=bytes(source))
    with pytest.raises(ERRORS, match="source WAV SHA-256"):
        verify_archive_bytes(changed)


def test_reject_mutated_mix_even_with_canonical_container(valid_archive):
    mix = bytearray(dict(members(valid_archive))[MIX])
    mix[-1] ^= 1
    changed = canonical_modified(valid_archive, mix=bytes(mix))
    with pytest.raises(ERRORS, match="WAV replay mismatch"):
        verify_archive_bytes(changed)


def test_reject_self_consistent_but_forged_receipt(valid_archive):
    receipt = json.loads(dict(members(valid_archive))[RECEIPT])
    receipt["render"]["output_peak"] = 0
    receipt.pop("receipt_sha256")
    receipt["receipt_sha256"] = sha256(canonical_bytes(receipt)).hexdigest()
    changed = canonical_modified(valid_archive, receipt=canonical_bytes(receipt))
    with pytest.raises(ERRORS, match="receipt replay mismatch"):
        verify_archive_bytes(changed)


def test_capture_and_atomic_export(project_files, tmp_path, valid_archive):
    _, path, sources = project_files
    captured = capture_archive_inputs(path, bindings=sources)
    assert create_archive_bytes(*captured) == valid_archive
    target = tmp_path / "mix.zip"
    report = export_archive(path, target, bindings=sources,
                            expected_archive_sha256=sha256(valid_archive).hexdigest())
    assert target.read_bytes() == valid_archive
    assert read_archive_file(target).as_dict() == report.as_dict()
    assert not list(tmp_path.glob("*.partial"))


def test_no_clobber_and_digest_mismatch_preserve_existing(project_files, tmp_path):
    _, path, sources = project_files
    target = tmp_path / "mix.zip"
    target.write_bytes(b"existing")
    with pytest.raises(ERRORS):
        export_archive(path, target, bindings=sources)
    with pytest.raises(ERRORS):
        export_archive(path, target, bindings=sources, overwrite=True,
                       expected_archive_sha256="0"*64)
    assert target.read_bytes() == b"existing"
    export_archive(path, target, bindings=sources, overwrite=True)
    assert target.read_bytes().startswith(b"PK")


def test_wrong_digest_does_not_create_parent(project_files, tmp_path):
    _, path, sources = project_files
    target = tmp_path / "missing" / "mix.zip"
    with pytest.raises(ERRORS, match="SHA-256"):
        export_archive(path, target, bindings=sources, create_parent=True,
                       expected_archive_sha256="0"*64)
    assert not target.parent.exists()


def test_hardlink_alias_refused(project_files, tmp_path):
    _, path, sources = project_files
    target = tmp_path / "alias.zip"
    original = sources["a"].read_bytes()
    try:
        os.link(sources["a"], target)
    except OSError:
        pytest.skip("Hard links unavailable")
    with pytest.raises(ERRORS, match="aliases"):
        export_archive(path, target, bindings=sources, overwrite=True)
    assert sources["a"].read_bytes() == original
