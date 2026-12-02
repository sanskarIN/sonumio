"""Stem archive member integrity, independent replay, and safe publication."""
from dataclasses import replace
from hashlib import sha256
import io
import json
import zipfile

import pytest

from sonumio.audio_core.errors import AudioContractError
from sonumio.audio_core.sample_bank_project import ExportFormat, encode_project, load_project
from sonumio.audio_core.sample_bank_stem_archive import (
    MANIFEST, MASTER, _encode, _manifest_bytes, create_stem_archive_bytes,
    export_stem_archive, read_stem_archive_file, verify_stem_archive_bytes,
)
from sonumio.audio_core.sample_bank_sequence import SequenceError
from sonumio.audio_core.sample_bank_sequence_io import canonical_bytes
from test_audio_core_sample_bank_project import project_files

ERRORS = (SequenceError, AudioContractError)


@pytest.fixture
def loaded(project_files):
    _, path, sources = project_files
    return load_project(path, bindings=sources)


@pytest.fixture
def bundle(loaded):
    return create_stem_archive_bytes(loaded)


def read_members(raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def rehash(receipt):
    receipt.pop("receipt_sha256")
    receipt["receipt_sha256"] = sha256(canonical_bytes(receipt)).hexdigest()


def modified(bundle, change, *, mutate_wav=False):
    members = read_members(bundle)
    receipt = json.loads(members[MANIFEST])["receipt"]
    change(receipt)
    rehash(receipt)
    stems = {name[len("stems/"):-4]: raw for name, raw in members.items() if name.startswith("stems/")}
    if mutate_wav:
        changed = bytearray(stems["a"])
        changed[-1] ^= 1
        stems["a"] = bytes(changed)
    return _encode(_manifest_bytes(receipt), members[MASTER], stems)


def test_structural_and_replay_claims_are_distinct(loaded, bundle):
    structural = verify_stem_archive_bytes(bundle)
    report = structural.as_dict()
    assert report["member_pcm_verified"] and report["decoded_reconstruction_verified"]
    assert report["original_source_replay_verified"] is False
    assert report["signature_verified"] is False
    replay = verify_stem_archive_bytes(bundle, loaded=loaded,
                                       expected_sha256=sha256(bundle).hexdigest())
    assert replay.replay_verified
    assert replay.receipt == structural.receipt
    assert [stem.source_id for stem in replay.stems] == ["a", "b"]
    assert list(read_members(bundle)) == [MANIFEST, MASTER, "stems/a.wav", "stems/b.wav"]
    assert create_stem_archive_bytes(loaded) == bundle


def test_active_only_empty_project_has_two_members(project_files):
    project, path, sources = project_files
    project = replace(project, arrangement=replace(project.arrangement, placements=()))
    path.write_bytes(encode_project(project))
    loaded = load_project(path, bindings=sources)
    bundle = create_stem_archive_bytes(loaded, include_silent=False)
    result = verify_stem_archive_bytes(bundle, loaded=loaded)
    assert result.stems == ()
    assert list(read_members(bundle)) == [MANIFEST, MASTER]
    assert result.receipt["render"]["include_silent"] is False


@pytest.mark.parametrize("bits", [8, 16, 24, 32])
def test_all_quantization_formats_replay(project_files, bits):
    project, path, sources = project_files
    path.write_bytes(encode_project(replace(project, format=ExportFormat(bits, 17))))
    loaded = load_project(path, bindings=sources)
    bundle = create_stem_archive_bytes(loaded)
    assert verify_stem_archive_bytes(bundle, loaded=loaded).replay_verified


def test_manifest_forgery_cannot_claim_replay(loaded, bundle):
    # Quantization pre-encoding error cannot be reconstructed from decoded
    # integer PCM alone. Structural verification must distinguish this claim.
    forged = modified(bundle, lambda receipt: receipt["master"].update(
        quantization_error={"peak": .1, "rms": .01}))
    assert not verify_stem_archive_bytes(forged).replay_verified
    with pytest.raises(ERRORS, match="replay mismatch"):
        verify_stem_archive_bytes(forged, loaded=loaded)


@pytest.mark.parametrize("change", [
    lambda receipt: receipt["stems"][0].update(wav_sha256="0"*64),
    lambda receipt: receipt["stems"][0].update(decoded_pcm_sha256="0"*64),
    lambda receipt: receipt["stems"][0].update(frames=1),
    lambda receipt: receipt["stems"][0].update(dither_seed=123),
    lambda receipt: receipt["stems"][0].update(role="master"),
    lambda receipt: receipt["stems"][0].update(quantization_error={"peak": 0, "rms": 1}),
    lambda receipt: receipt["decoded_reconstruction"].update(sum_peak=0),
    lambda receipt: receipt["render"].update(exact_unquantized_reconstruction=False),
    lambda receipt: receipt.update(project_sha256="wrong"),
])
def test_manifest_and_geometry_tampering_rejected(bundle, change):
    with pytest.raises(ERRORS):
        verify_stem_archive_bytes(modified(bundle, change))


def test_modified_wav_rejected_even_in_canonical_archive(bundle):
    raw = modified(bundle, lambda receipt: None, mutate_wav=True)
    with pytest.raises(ERRORS, match="WAV SHA-256"):
        verify_stem_archive_bytes(raw)


def test_archive_digest_pin(bundle):
    with pytest.raises(ERRORS, match="archive SHA-256"):
        verify_stem_archive_bytes(bundle, expected_sha256="0"*64)


@pytest.mark.parametrize("variant", ["compressed", "extra", "reordered", "comment", "attributes"])
def test_noncanonical_zip_rejected(bundle, variant):
    members = list(read_members(bundle).items())
    if variant == "extra":
        members.append(("unexpected.wav", b"x"))
    if variant == "reordered":
        members[0], members[1] = members[1], members[0]
    stream = io.BytesIO()
    compression = zipfile.ZIP_DEFLATED if variant == "compressed" else zipfile.ZIP_STORED
    with zipfile.ZipFile(stream, "w", compression=compression) as archive:
        for name, data in members:
            archive.writestr(name, data)
        if variant == "comment":
            archive.comment = b"unapproved"
    with pytest.raises(ERRORS):
        verify_stem_archive_bytes(stream.getvalue())


def test_atomic_export_and_verified_file(project_files, tmp_path):
    _, path, sources = project_files
    target = tmp_path / "stems.zip"
    result = export_stem_archive(path, target, bindings=sources)
    assert result.replay_verified
    assert read_stem_archive_file(target).archive_sha256 == result.archive_sha256
    assert not list(tmp_path.glob("*.partial"))
    with pytest.raises(ERRORS):
        export_stem_archive(path, target, bindings=sources)


def test_pin_failure_preserves_target(project_files, tmp_path):
    _, path, sources = project_files
    target = tmp_path / "existing.zip"
    target.write_bytes(b"existing")
    with pytest.raises(ERRORS):
        export_stem_archive(path, target, bindings=sources, overwrite=True,
                            expected_archive_sha256="0"*64)
    assert target.read_bytes() == b"existing"
