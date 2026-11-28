"""End-to-end fidelity, determinism and hostile-input tests for HPSS stem ZIPs."""
from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import zipfile

import numpy as np
import pytest

from sonumio.audio_core.contracts import make_buffer
from sonumio.audio_core.errors import (
    AudioContractError, AudioFormatError, AudioIntegrityError, AudioLimitError,
)
from sonumio.audio_core.hashing import canonical_json_bytes, digest_audio
from sonumio.audio_core.hpss import HpssSettings
from sonumio.audio_core.hpss_bundle import (
    FORMAT, MEMBERS, HpssBundleOptions, _canonical_zip, create_hpss_bundle,
    inspect_hpss_bundle, publish_hpss_bundle,
)
from sonumio.audio_core.waveio import inspect_wav_bytes


def mixture(*, rate=16000, frames=2048, channels=1):
    x = np.arange(frames)
    wave = (.13*np.sin(2*np.pi*500*x/rate)).astype(np.float32)
    for f, gain in ((.2,.6), (.5,-.8), (.7,.5)):
        wave[round((frames-1)*f)] += gain
    return make_buffer(np.repeat(wave[None, :], channels, axis=0), rate)


def options(*, bits=16, seed=None, **hpss):
    args = dict(n_fft=256, hop_frames=64,
                harmonic_median_frames=7, percussive_median_bins=7)
    args.update(hpss)
    return HpssBundleOptions(HpssSettings(**args), bits, seed)


def members(raw):
    with zipfile.ZipFile(BytesIO(raw), "r") as bundle:
        return tuple(bundle.read(name) for name in MEMBERS)


@pytest.mark.parametrize("bits", [8, 16, 24, 32])
@pytest.mark.parametrize("channels", [1, 2])
def test_original_hpss_stems_have_identical_wav_clock(bits, channels):
    audio = mixture(channels=channels)
    original = audio.samples.copy()
    raw, receipt = create_hpss_bundle(audio, options(bits=bits))
    manifest, harmonic, percussive = members(raw)
    data = json.loads(manifest)
    assert len(raw) == receipt.archive_bytes
    assert receipt.archive_sha256 == sha256(raw).hexdigest()
    assert receipt.source_audio_sha256 == digest_audio(audio)
    assert receipt.reconstruction_peak_error < 5e-6
    assert data["protocol"] == FORMAT
    assert data["source_audio_sha256"] == digest_audio(audio)
    assert data["output_bits"] == bits
    assert [row["name"] for row in data["members"]] == list(MEMBERS[1:])
    for wav in (harmonic, percussive):
        meta, _ = inspect_wav_bytes(wav)
        assert meta.sample_rate == audio.sample_rate
        assert meta.channels == channels
        assert meta.frames == audio.frames
        assert meta.bits_per_sample == bits
    np.testing.assert_array_equal(audio.samples, original)
    assert not audio.samples.flags.writeable
    assert inspect_hpss_bundle(raw) == receipt
    assert receipt.as_dict()["perfect_source_separation_claimed"] is False


@pytest.mark.parametrize("frames", [129, 256, 512, 8192])
def test_short_and_long_recordings_share_a_clock(frames):
    audio = mixture(frames=frames)
    raw, receipt = create_hpss_bundle(audio, options())
    assert receipt.frames == frames
    assert inspect_hpss_bundle(raw).frames == frames


@pytest.mark.parametrize("seed", [None, 0, 1, 123456789, 2**32-1])
def test_two_replays_are_byte_identical_for_one_runtime(seed):
    source = mixture()
    a, a_report = create_hpss_bundle(source, options(bits=24, seed=seed))
    b, b_report = create_hpss_bundle(source, options(bits=24, seed=seed))
    assert a == b
    assert a_report == b_report
    assert all(x in a for x in (b"manifest.json", b"harmonic.wav", b"percussive.wav"))


def test_unique_seed_derivation_prevents_identical_dither_streams():
    audio = make_buffer(np.zeros(2048, dtype=np.float32), 16000)
    raw, _ = create_hpss_bundle(audio, options(bits=16, seed=42))
    _, a, b = members(raw)
    assert a != b


def test_digest_pin_enforced_before_member_inspection():
    raw, receipt = create_hpss_bundle(mixture(), options())
    assert inspect_hpss_bundle(raw, expected_sha256=receipt.archive_sha256) == receipt
    with pytest.raises(AudioIntegrityError):
        inspect_hpss_bundle(raw, expected_sha256="0"*64)
    with pytest.raises(AudioContractError):
        inspect_hpss_bundle(raw, expected_sha256="not-a-digest")


def test_member_hash_mismatch_even_when_zip_crc_is_valid():
    raw, _ = create_hpss_bundle(mixture(), options())
    manifest, harmonic, percussive = members(raw)
    corrupt = _canonical_zip(manifest, harmonic[:-1] + bytes((harmonic[-1]^1,)), percussive)
    with pytest.raises(AudioIntegrityError):
        inspect_hpss_bundle(corrupt)


def test_missing_member_and_noncanonical_member_order_rejected():
    raw, _ = create_hpss_bundle(mixture(), options())
    manifest, harmonic, percussive = members(raw)
    variants = (
        (("manifest.json", manifest), ("harmonic.wav", harmonic)),
        (("percussive.wav", percussive), ("harmonic.wav", harmonic),
         ("manifest.json", manifest)),
        (("manifest.json", manifest), ("harmonic.wav", harmonic),
         ("other.wav", percussive)),
    )
    for entries in variants:
        mem = BytesIO()
        with zipfile.ZipFile(mem, "w", compression=zipfile.ZIP_STORED) as z:
            for name, data in entries:
                z.writestr(name, data)
        with pytest.raises(AudioFormatError):
            inspect_hpss_bundle(mem.getvalue())


def test_compression_and_zip_comment_are_forbidden():
    raw, _ = create_hpss_bundle(mixture(), options())
    payload = members(raw)
    for compressed, comment in ((zipfile.ZIP_DEFLATED,b""),
                                (zipfile.ZIP_STORED,b"marker")):
        mem = BytesIO()
        with zipfile.ZipFile(mem, "w", compression=compressed) as z:
            for name, value in zip(MEMBERS, payload):
                z.writestr(name, value)
            z.comment = comment
        with pytest.raises(AudioFormatError):
            inspect_hpss_bundle(mem.getvalue())


def test_trailing_bytes_are_not_silently_accepted():
    raw, _ = create_hpss_bundle(mixture(), options())
    with pytest.raises(AudioIntegrityError):
        inspect_hpss_bundle(raw + b"junk")


def test_canonical_manifest_rejects_semantic_tamper():
    raw, _ = create_hpss_bundle(mixture(), options())
    manifest, harmonic, percussive = members(raw)
    data = json.loads(manifest)
    data["sample_rate"] = 22050
    forged = _canonical_zip(canonical_json_bytes(data), harmonic, percussive)
    with pytest.raises(AudioIntegrityError):
        inspect_hpss_bundle(forged)


def test_rejects_duplicate_manifest_json_keys():
    raw, _ = create_hpss_bundle(mixture(), options())
    manifest, harmonic, percussive = members(raw)
    duplicate = b'{"protocol":"duplicate",' + manifest[1:]
    forged = _canonical_zip(duplicate, harmonic, percussive)
    with pytest.raises(AudioContractError):
        inspect_hpss_bundle(forged)


@pytest.mark.parametrize("bad", [
    {"output_bits": 12}, {"output_bits": True}, {"dither_seed": -1},
    {"dither_seed": 2**32}, {"maximum_archive_bytes": 1},
    {"maximum_archive_bytes": 64*1024*1024+1},
])
def test_invalid_bundle_settings_rejected(bad):
    with pytest.raises(AudioContractError):
        HpssBundleOptions(**bad)


def test_budget_rejects_audio_before_fft_allocation():
    with pytest.raises(AudioLimitError):
        create_hpss_bundle(mixture(), replace(options(), maximum_archive_bytes=1024))


def test_overwrite_and_no_clobber_publish_enforced(tmp_path):
    raw, receipt = create_hpss_bundle(mixture(), options())
    output = tmp_path / "stems.zip"
    result = publish_hpss_bundle(raw, output)
    assert result == receipt
    assert output.read_bytes() == raw
    with pytest.raises(AudioFormatError):
        publish_hpss_bundle(raw, output)
    assert output.read_bytes() == raw
    assert publish_hpss_bundle(raw, output, overwrite=True) == receipt
    assert output.read_bytes() == raw
    assert not list(tmp_path.glob("*.partial"))


def test_parent_missing_without_explicit_creation(tmp_path):
    raw, _ = create_hpss_bundle(mixture(), options())
    output = tmp_path / "new" / "stems.zip"
    with pytest.raises(AudioFormatError):
        publish_hpss_bundle(raw, output)
    assert not output.parent.exists()
    publish_hpss_bundle(raw, output, create_parent=True)
    assert output.is_file()


def test_source_path_is_not_replaced_by_output(tmp_path):
    raw, _ = create_hpss_bundle(mixture(), options())
    output = tmp_path / "source.zip"
    output.write_bytes(b"source")
    with pytest.raises((AudioFormatError, AudioContractError)):
        publish_hpss_bundle(raw, output, source_path=output, overwrite=True)
    assert output.read_bytes() == b"source"


def test_symlink_output_is_never_followed(tmp_path):
    raw, _ = create_hpss_bundle(mixture(), options())
    outside = tmp_path / "external.zip"
    outside.write_bytes(b"untouched")
    target = tmp_path / "package.zip"
    try:
        target.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("Symlinks unavailable on this test platform")
    with pytest.raises(AudioFormatError):
        publish_hpss_bundle(raw, target, overwrite=True)
    assert outside.read_bytes() == b"untouched"
