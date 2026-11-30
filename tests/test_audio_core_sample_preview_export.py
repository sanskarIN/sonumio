from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
import zipfile

import numpy as np
import pytest

from sonumio.audio_core.errors import AudioContractError, AudioFormatError, AudioIntegrityError, AudioLimitError
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_bundle import _member, create_bundle, verify_bundle
from sonumio.audio_core.sample_sequence_preview import FrameRegion, GainPoint, GainCurve, PreviewOptions, TrackControl
from sonumio.audio_core.sample_preview_io import encode_preview_options, parse_preview_options
from sonumio.audio_core.sample_preview_export import (
    ExportSettings, create_preview_archive, parse_manifest, publish_preview_archive, read_preview_archive, verify_preview_archive,
)
from sonumio.audio_core.sample_project_cli import main
from sonumio.audio_core.waveio import decode_wav_bytes
from test_audio_core_sample_sequence_project import project_fixture


def fixture():
    project, sources = project_fixture()
    bundle = verify_bundle(create_bundle(project, sources))
    options = PreviewOptions(FrameRegion(3997, 4007),
                             (TrackControl("second", solo=True, curve=GainCurve((GainPoint(0, .5), GainPoint(4004, 1.)))),),
                             retain_stems=True)
    return bundle, options


def rewrite(data, update):
    with zipfile.ZipFile(BytesIO(data)) as reader:
        members = [(item.filename, reader.read(item)) for item in reader.infolist()]
    out = BytesIO()
    with zipfile.ZipFile(out, "w") as writer:
        for path, payload in update(members):
            writer.writestr(_member(path), payload)
    return out.getvalue()


def edit_manifest(data, update):
    def change(members):
        for name, payload in members:
            if name == "render.json":
                manifest = json.loads(payload)
                update(manifest)
                payload = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("ascii")
            yield name, payload
    return rewrite(data, change)


def test_preview_options_roundtrip_and_defaults():
    _, options = fixture()
    assert parse_preview_options(encode_preview_options(options)) == options
    raw = b'{"format":"sonumio-preview-options-v1","region":{"start":1,"stop":3}}'
    assert parse_preview_options(raw) == PreviewOptions(FrameRegion(1, 3))


@pytest.mark.parametrize("update", [lambda raw: raw.update(format="unknown"),
    lambda raw: raw.update(extra=1), lambda raw: raw.update(retain_stems=1),
    lambda raw: raw["region"].update(start=True), lambda raw: raw["controls"][0].update(unknown=1),
    lambda raw: raw["controls"][0]["curve"]["points"][0].update(gain="bad"),
    lambda raw: raw["controls"][0]["curve"].update(mode="bad")])
def test_preview_options_strict_schema(update):
    _, options = fixture()
    raw = json.loads(encode_preview_options(options))
    update(raw)
    with pytest.raises(SequenceError):
        parse_preview_options(json.dumps(raw).encode())


@pytest.mark.parametrize("raw", [b"", b"\xff", b"[]", b'{"format":NaN}', b'{"format":1,"format":2}'])
def test_bad_json(raw):
    with pytest.raises(SequenceError):
        parse_preview_options(raw)


@pytest.mark.parametrize("bits", [8, 16, 24, 32])
@pytest.mark.parametrize("seed", [None, 7])
def test_export_reproducible_and_verified(bits, seed):
    bundle, options = fixture()
    settings = ExportSettings(bits=bits, dither_seed=seed)
    data = create_preview_archive(bundle, options, settings)
    assert create_preview_archive(bundle, options, settings) == data
    checked = verify_preview_archive(data, expected_sha256=sha256(data).hexdigest())
    assert not checked.replay_verified
    assert verify_preview_archive(data, replay_bundle=bundle).replay_verified
    assert checked.manifest.options == options
    assert checked.manifest.settings == settings
    assert [r.track for r in checked.manifest.records] == [None, "first", "second"]
    with zipfile.ZipFile(BytesIO(data)) as archive:
        assert set(archive.namelist()) == {"master.wav", "stems/001.wav", "stems/002.wav", "render.json"}
        for record in checked.manifest.records:
            audio = decode_wav_bytes(archive.read(record.path))
            assert audio.frames == options.region.frames
            assert audio.sample_rate == bundle.project.sample_rate
        if seed is None:
            assert not np.any(decode_wav_bytes(archive.read("stems/001.wav")).samples)
    if seed is not None:
        assert len({settings.quantization(i).seed for i in range(3)}) == 3


def test_master_only_and_odd_wav_padding():
    bundle, options = fixture()
    options = replace(options, retain_stems=False, region=FrameRegion(4000, 4003))
    data = create_preview_archive(bundle, options, ExportSettings(bits=8))
    checked = verify_preview_archive(data, replay_bundle=bundle)
    assert len(checked.manifest.records) == 1
    assert checked.manifest.records[0].bytes_written == 48


@pytest.mark.parametrize("update", [lambda raw: raw.update(format="unknown"),
    lambda raw: raw.update(channels=True), lambda raw: raw["records"][0].update(path="../master.wav"),
    lambda raw: raw["records"][0].update(bytes_written=44), lambda raw: raw["records"][0].update(overrange_samples=1000),
    lambda raw: raw["records"][1].update(track="second"), lambda raw: raw["settings"].update(allow_clipping=1),
    lambda raw: raw["options"].update(retain_stems=False)])
def test_invalid_manifest_fields(update):
    bundle, options = fixture()
    data = create_preview_archive(bundle, options)
    with pytest.raises((SequenceError, AudioContractError)):
        verify_preview_archive(edit_manifest(data, update))


def test_archive_tampering_and_replay():
    bundle, options = fixture()
    data = create_preview_archive(bundle, options)
    with pytest.raises(AudioIntegrityError, match="archive digest"):
        verify_preview_archive(data, expected_sha256="0" * 64)
    with pytest.raises(AudioIntegrityError, match="WAV digest"):
        verify_preview_archive(rewrite(data, lambda members: [(n, p[:-1] + bytes([p[-1] ^ 1]) if n == "master.wav" else p) for n,p in members]))
    with pytest.raises(AudioFormatError):
        verify_preview_archive(data + b"hidden")
    with pytest.raises(AudioFormatError, match="unknown"):
        verify_preview_archive(rewrite(data, lambda members: members + [("../evil", b"x")]))
    with pytest.raises(AudioFormatError, match="missing"):
        verify_preview_archive(rewrite(data, lambda members: [(n,p) for n,p in members if n != "stems/002.wav"]))
    # Integrity-only verification cannot establish claimed prequantization statistics.
    changed = edit_manifest(data, lambda raw: raw["records"][0].update(peak=0.))
    assert not verify_preview_archive(changed).replay_verified
    with pytest.raises(AudioIntegrityError, match="exact render replay"):
        verify_preview_archive(changed, replay_bundle=bundle)
    changed = edit_manifest(data, lambda raw: raw.update(bundle_sha256="0" * 64))
    with pytest.raises(AudioIntegrityError, match="source project"):
        verify_preview_archive(changed, replay_bundle=bundle)


def test_atomic_publication_and_clipping(tmp_path):
    bundle, options = fixture()
    path = tmp_path / "export.zip"
    with pytest.raises(AudioIntegrityError):
        publish_preview_archive(path, bundle, options, expected_sha256="0" * 64)
    assert not path.exists()
    published = publish_preview_archive(path, bundle, options)
    assert read_preview_archive(path, replay_bundle=bundle).replay_verified
    with pytest.raises(FileExistsError):
        publish_preview_archive(path, bundle, options)
    assert sha256(path.read_bytes()).hexdigest() == published.archive_sha256
    assert not list(tmp_path.glob(".sonumio-project-*"))
    # The stem and master use explicit headroom rather than silent clipping.
    options = replace(options, region=FrameRegion(0, 4), controls=(TrackControl("first", gain=2),))
    with pytest.raises(AudioContractError, match="normalized PCM"):
        create_preview_archive(bundle, options)
    assert verify_preview_archive(create_preview_archive(bundle, options, ExportSettings(headroom_db=-6))).manifest.settings.headroom_db == -6
    assert verify_preview_archive(create_preview_archive(bundle, options, ExportSettings(allow_clipping=True))).manifest.settings.allow_clipping


def test_export_preflight_before_render(monkeypatch):
    bundle, options = fixture()
    from sonumio.audio_core import sample_preview_export as module
    monkeypatch.setattr(module, "MAX_EXPORT_BYTES", 10)
    monkeypatch.setattr(module, "preview_project", lambda *a: pytest.fail("render called before preflight"))
    with pytest.raises(AudioLimitError, match="preflight"):
        create_preview_archive(bundle, options)


def test_cli_export_and_verify(tmp_path, capsys):
    project, sources = project_fixture()
    bundle = tmp_path / "project.zip"
    bundle.write_bytes(create_bundle(project, sources))
    _, options = fixture()
    settings = tmp_path / "preview.json"
    settings.write_bytes(encode_preview_options(options))
    output = tmp_path / "preview.zip"
    assert main(["preview", str(bundle), str(settings), "--output", str(output), "--bits", "16"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["wav_checksums_verified"] and not report["render_replay_verified"]
    assert main(["verify-preview", str(output), "--project", str(bundle)]) == 0
    assert json.loads(capsys.readouterr().out)["render_replay_verified"]
    assert main(["preview", str(bundle), str(settings), "--output", str(bundle), "--overwrite"]) == 2
    assert "alias" in capsys.readouterr().err
    assert main(["verify-preview", str(output), "--expected-project-sha256", "0" * 64]) == 2
    assert "requires --project" in capsys.readouterr().err
