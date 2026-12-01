from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from sonumio.audio_core.contracts import make_buffer
from sonumio.audio_core.dither import QuantizationSettings
from sonumio.audio_core.sample_project_cli import main
from sonumio.audio_core.sample_sequence_bundle import create_bundle
from sonumio.audio_core.sample_sequence_project import SourceIdentity, encode_project
from sonumio.audio_core.waveio import decode_wav_bytes, encode_wav_bytes, inspect_wav_bytes
from test_audio_core_sample_sequence_project import project_fixture


def prepare(tmp_path):
    project, sources = project_fixture()
    manifest = tmp_path / "project.json"
    manifest.write_bytes(encode_project(project))
    paths = {}
    for name, audio in sources.items():
        path = tmp_path / f"{name}.wav"
        path.write_bytes(encode_wav_bytes(audio, settings=QuantizationSettings(bits=24)))
        paths[name] = path
    bundle = tmp_path / "project.zip"
    return project, sources, manifest, paths, bundle


def pack_args(manifest, paths, bundle):
    return ["pack", str(manifest), "--output", str(bundle),
            "--source", f"one={paths['one']}", "--source", f"two={paths['two']}"]


def test_inspect_source_identity(tmp_path, capsys):
    project, _, _, paths, _ = prepare(tmp_path)
    assert main(["inspect-source", str(paths["one"]), "--name", "one"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert SourceIdentity(**output["source"]) == project.sources[0]
    assert output["identity_is_decoded_pcm"] is True
    assert output["rights_verified"] is False


def test_end_to_end_cli_pack_verify_render(tmp_path, capsys):
    project, sources, manifest, paths, bundle = prepare(tmp_path)
    assert main(pack_args(manifest, paths, bundle)) == 0
    published = json.loads(capsys.readouterr().out)
    assert published["sha256"] == sha256(bundle.read_bytes()).hexdigest()
    # The archive really is self-contained.
    for path in paths.values():
        path.unlink()
    manifest.unlink()
    assert main(["verify", str(bundle), "--expected-sha256", published["sha256"], "--render"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["compiled"] == {"frames": 8000, "events": 2, "skipped": 0}
    assert report["render"]["event_count"] == 2
    output = tmp_path / "render.wav"
    assert main(["render", str(bundle), "--output", str(output), "--bits", "24"]) == 0
    report = json.loads(capsys.readouterr().out)
    encoded = output.read_bytes()
    assert report["wav_sha256"] == sha256(encoded).hexdigest()
    assert inspect_wav_bytes(encoded)[0].frames == 8000
    assert inspect_wav_bytes(encoded)[0].bits_per_sample == 24
    np.testing.assert_array_equal(decode_wav_bytes(encoded).samples, project.render(sources).audio.samples)


@pytest.mark.parametrize("bindings", [[], ["one=one.wav"], ["one=one.wav", "one=two.wav"],
                                      ["one=one.wav", "unknown=two.wav"], ["one", "two=two.wav"],
                                      ["one=", "two=two.wav"]])
def test_pack_requires_exact_source_bindings(tmp_path, capsys, bindings):
    _, _, manifest, _, bundle = prepare(tmp_path)
    args = ["pack", str(manifest), "--output", str(bundle)]
    for value in bindings:
        args += ["--source", value]
    assert main(args) == 2
    result = capsys.readouterr()
    assert not result.out and "source" in result.err
    assert not bundle.exists()


def test_source_change_cannot_publish(tmp_path, capsys):
    _, _, manifest, paths, bundle = prepare(tmp_path)
    paths["two"].write_bytes(encode_wav_bytes(make_buffer(np.array([0., .5, 0.], dtype=np.float32), 8000)))
    assert main(pack_args(manifest, paths, bundle)) == 2
    assert "identity mismatch" in capsys.readouterr().err
    assert not bundle.exists()


def test_wrong_geometry_rejected_before_decode(tmp_path, capsys, monkeypatch):
    from sonumio.audio_core import waveio
    _, _, manifest, paths, bundle = prepare(tmp_path)
    # First asset has a different sample clock but correct PCM byte count.
    paths["one"].write_bytes(encode_wav_bytes(make_buffer(np.zeros(3, dtype=np.float32), 16000)))
    def forbidden(*args, **kwargs):
        raise AssertionError("must inspect geometry before decoding")
    monkeypatch.setattr(waveio, "decode_wav_bytes", forbidden)
    assert main(pack_args(manifest, paths, bundle)) == 2
    assert "geometry differs" in capsys.readouterr().err
    assert not bundle.exists()


def test_render_digest_and_no_clobber(tmp_path, capsys):
    project, sources, _, _, bundle = prepare(tmp_path)
    bundle.write_bytes(create_bundle(project, sources))
    output = tmp_path / "render.wav"
    args = ["render", str(bundle), "--output", str(output), "--bits", "16", "--dither-seed", "42"]
    assert main(args) == 0
    digest = json.loads(capsys.readouterr().out)["wav_sha256"]
    before = output.read_bytes()
    assert main(args) == 2
    assert not capsys.readouterr().out
    assert output.read_bytes() == before
    assert main(args + ["--overwrite", "--expected-output-sha256", "0" * 64]) == 2
    assert "digest mismatch" in capsys.readouterr().err
    assert output.read_bytes() == before
    assert main(args + ["--overwrite", "--expected-output-sha256", digest]) == 0
    assert json.loads(capsys.readouterr().out)["wav_sha256"] == digest
    assert output.read_bytes() == before


def test_render_clipping_explicit_policy(tmp_path, capsys):
    project, sources, _, _, bundle = prepare(tmp_path)
    sources["one"] = make_buffer(np.array([1.5, 0., -.25], dtype=np.float32), 8000)
    project = replace(project, sources=(SourceIdentity.from_audio("one", sources["one"]), project.sources[1]))
    bundle.write_bytes(create_bundle(project, sources))
    output = tmp_path / "render.wav"
    args = ["render", str(bundle), "--output", str(output)]
    assert main(args) == 2
    assert "exceeds normalized" in capsys.readouterr().err
    assert not output.exists()
    assert main(args + ["--headroom-db", "-6"]) == 0
    assert json.loads(capsys.readouterr().out)["effective_peak"] < 1.
    assert main(args + ["--allow-clipping", "--overwrite"]) == 0
    assert json.loads(capsys.readouterr().out)["clipping_allowed"] is True


def test_render_hardlink_input_protection(tmp_path, capsys):
    import os
    project, sources, _, _, bundle = prepare(tmp_path)
    bundle.write_bytes(create_bundle(project, sources))
    output = tmp_path / "alias.wav"
    os.link(bundle, output)
    original = bundle.read_bytes()
    assert main(["render", str(bundle), "--output", str(output), "--overwrite"]) == 2
    assert "alias an input" in capsys.readouterr().err
    assert bundle.read_bytes() == original


def test_cli_manifest_and_archive_symlink_rejected(tmp_path, capsys):
    project, sources, manifest, paths, bundle = prepare(tmp_path)
    link = tmp_path / "link.json"
    link.symlink_to(manifest)
    assert main(pack_args(link, paths, bundle)) == 2
    assert "non-symlink" in capsys.readouterr().err
    bundle.write_bytes(create_bundle(project, sources))
    other = tmp_path / "link.zip"
    other.symlink_to(bundle)
    assert main(["verify", str(other)]) == 2
    assert "non-symlink" in capsys.readouterr().err


def test_verify_timeline_and_voices_without_render(tmp_path, capsys, monkeypatch):
    from sonumio.audio_core.sample_sequence_project import SampleProject
    project, sources, _, _, bundle = prepare(tmp_path)
    bundle.write_bytes(create_bundle(project, sources))
    def fail(*args, **kwargs):
        raise AssertionError("timeline inspection must not render")
    monkeypatch.setattr(SampleProject, "render", fail)
    assert main(["verify", str(bundle), "--voices"]) == 0
    report = json.loads(capsys.readouterr().out)
    timeline = report["timeline"]
    assert timeline["pcm_rendered"] is False
    assert timeline["event_count"] == 2
    assert timeline["occupied_frames"] == 6
    assert timeline["voices"][1]["start_frame"] == 4000
    assert "render" not in report
