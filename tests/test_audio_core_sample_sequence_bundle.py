from hashlib import sha256
from io import BytesIO
import json
import stat
import zipfile

import numpy as np
import pytest

from sonumio.audio_core.errors import AudioFormatError, AudioIntegrityError, AudioLimitError
from sonumio.audio_core.sample_sequence_bundle import (
    MANIFEST, create_bundle, publish_bundle, read_bundle, verify_bundle,
)
from sonumio.audio_core.sample_sequence_project import encode_project, pcm_bytes
from test_audio_core_sample_sequence_project import project_fixture


def member(name, *, compression=zipfile.ZIP_STORED, mode=stat.S_IFREG | 0o600):
    info = zipfile.ZipInfo(name)
    info.create_system = 3
    info.external_attr = mode << 16
    info.compress_type = compression
    return info


def archive(entries, *, comment=b""):
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w") as handle:
        for name, payload in entries:
            handle.writestr(member(name) if isinstance(name, str) else name, payload)
        handle.comment = comment
    return buffer.getvalue()


def valid_entries():
    project, sources = project_fixture()
    return [(MANIFEST, encode_project(project)),
            ("pcm/000.f32le", pcm_bytes(sources["one"])),
            ("pcm/001.f32le", pcm_bytes(sources["two"]))]


def test_exact_archive_roundtrip_render_and_immutability():
    project, sources = project_fixture()
    data = create_bundle(project, sources)
    assert data == create_bundle(project, sources)
    digest = sha256(data).hexdigest()
    checked = verify_bundle(data, expected_sha256=digest)
    assert checked.archive_sha256 == digest
    assert checked.archive_bytes == len(data)
    assert checked.project == project
    assert checked.summary()["source_pcm_verified"] is True
    assert checked.summary()["rights_verified"] is False
    for name, audio in sources.items():
        np.testing.assert_array_equal(checked.sources[name].samples, audio.samples)
    with pytest.raises(TypeError):
        checked.sources["new"] = sources["one"]
    np.testing.assert_array_equal(checked.render().audio.samples, project.render(sources).audio.samples)


def test_archive_digest_external_guard():
    project, sources = project_fixture()
    with pytest.raises(AudioIntegrityError, match="archive digest"):
        verify_bundle(create_bundle(project, sources), expected_sha256="0" * 64)


@pytest.mark.parametrize("modify", [
    lambda e: e[:-1],
    lambda e: e + [("../escape", b"x")],
    lambda e: e + [("unexpected", b"x")],
    lambda e: [(member(MANIFEST, compression=zipfile.ZIP_DEFLATED), e[0][1])] + e[1:],
    lambda e: [(member(MANIFEST, mode=stat.S_IFLNK | 0o777), e[0][1])] + e[1:],
    lambda e: [(MANIFEST, json.dumps(json.loads(e[0][1]), indent=2).encode())] + e[1:],
    lambda e: [(MANIFEST, b"{}"), *e[1:]],
])
def test_reject_unexpected_archive_structure(modify):
    from sonumio.audio_core.sample_sequence import SequenceError
    with pytest.raises((AudioFormatError, SequenceError)):
        verify_bundle(archive(modify(valid_entries())))


def test_duplicate_members_and_comment():
    entries = valid_entries()
    with pytest.warns(UserWarning, match="Duplicate name"):
        data = archive(entries + [entries[0]])
    with pytest.raises(AudioFormatError, match="metadata"):
        verify_bundle(data)
    with pytest.raises(AudioFormatError, match="comments"):
        verify_bundle(archive(entries, comment=b"hidden"))


def test_changed_pcm_with_recomputed_zip_crc():
    entries = valid_entries()
    path, data = entries[1]
    entries[1] = path, bytes([data[0] ^ 1]) + data[1:]
    with pytest.raises(AudioIntegrityError, match="PCM digest"):
        verify_bundle(archive(entries))


def test_geometry_rejected_before_pcm_decode(monkeypatch):
    from sonumio.audio_core.sample_sequence_project import SourceIdentity
    entries = valid_entries()
    entries[2] = entries[2][0], entries[2][1][:-1]
    def forbidden(*args):
        raise AssertionError("must verify all sizes before decoding")
    monkeypatch.setattr(SourceIdentity, "decode", forbidden)
    with pytest.raises(AudioIntegrityError, match="geometry"):
        verify_bundle(archive(entries))


def test_bad_zip_and_size_budget(monkeypatch):
    from sonumio.audio_core import sample_sequence_bundle as module
    with pytest.raises(AudioFormatError, match="invalid portable archive"):
        verify_bundle(b"not zip")
    with pytest.raises(AudioLimitError):
        verify_bundle(b"")
    monkeypatch.setattr(module, "MAX_BUNDLE_BYTES", 8)
    with pytest.raises(AudioLimitError):
        verify_bundle(b"x" * 9)
    project, sources = project_fixture()
    with pytest.raises(AudioLimitError):
        create_bundle(project, sources)


def test_atomic_publication_and_overwrite(tmp_path):
    project, sources = project_fixture()
    dest = tmp_path / "project.zip"
    published = publish_bundle(dest, project, sources)
    before = dest.read_bytes()
    assert published.bytes_written == len(before)
    assert read_bundle(dest, expected_sha256=published.sha256).project == project
    with pytest.raises(FileExistsError):
        publish_bundle(dest, project, sources)
    assert dest.read_bytes() == before
    with pytest.raises(AudioIntegrityError):
        publish_bundle(dest, project, sources, overwrite=True, expected_sha256="0" * 64)
    assert dest.read_bytes() == before
    publish_bundle(dest, project, sources, overwrite=True)
    assert dest.read_bytes() == before
    assert list(tmp_path.iterdir()) == [dest]


def test_failed_publication_cleans_temporary(tmp_path, monkeypatch):
    from sonumio.audio_core import sample_archive_transport as module
    project, sources = project_fixture()
    def fail(*args):
        raise OSError("filesystem error")
    monkeypatch.setattr(module.os, "link", fail)
    with pytest.raises(OSError, match="filesystem error"):
        publish_bundle(tmp_path / "project.zip", project, sources)
    assert list(tmp_path.iterdir()) == []


def test_destination_symlink_and_extension(tmp_path):
    project, sources = project_fixture()
    dest = tmp_path / "real.zip"
    dest.write_bytes(b"original")
    link = tmp_path / "link.zip"
    link.symlink_to(dest)
    with pytest.raises(AudioFormatError, match="non-symlink"):
        publish_bundle(link, project, sources, overwrite=True)
    with pytest.raises(AudioFormatError, match=".zip"):
        publish_bundle(tmp_path / "wrong.wav", project, sources)
    assert dest.read_bytes() == b"original"


@pytest.mark.parametrize("mutation", [lambda data: b"hidden" + data,
                                     lambda data: data + b"hidden",
                                     lambda data: data[:14] + b"\0\0" + data[16:]])
def test_reject_hidden_data_or_local_crc_mismatch(mutation):
    project, sources = project_fixture()
    with pytest.raises(AudioFormatError):
        verify_bundle(mutation(create_bundle(project, sources)))


def test_reject_symlink_on_read(tmp_path):
    project, sources = project_fixture()
    real = tmp_path / "real.zip"
    real.write_bytes(create_bundle(project, sources))
    link = tmp_path / "link.zip"
    link.symlink_to(real)
    with pytest.raises(AudioFormatError, match="non-symlink"):
        read_bundle(link)


def test_fifo_rejected_without_blocking(tmp_path):
    import os
    if not hasattr(os, "mkfifo"):
        pytest.skip("POSIX only")
    path = tmp_path / "fifo.zip"
    os.mkfifo(path)
    with pytest.raises(AudioFormatError, match="regular"):
        read_bundle(path)
