from dataclasses import replace
import json

import numpy as np
import pytest

from sonumio.audio_core.contracts import AudioLayout, make_buffer
from sonumio.audio_core.errors import AudioContractError, AudioIntegrityError, AudioLimitError
from sonumio.audio_core.sample_sequence import (
    Pattern, Placement, SequenceError, SequencePlan, Step, TempoMap, TempoPoint,
)
from sonumio.audio_core.sample_sequence_project import (
    ProjectTrack, SampleProject, SourceIdentity, encode_project, parse_project, pcm_bytes,
)
from sonumio.audio_core.sample_sequence_tracks import PlacementRoute
from sonumio.audio_core.sample_slicer import SampleSlice


def project_fixture():
    sources = {"one": make_buffer(np.array([.25, -.5, .75], dtype=np.float32), 8000),
               "two": make_buffer(np.array([.5, 0, -.25], dtype=np.float32), 8000)}
    sequence = SequencePlan(TempoMap(480, (TempoPoint(0, 120000),)), 960,
                            (Pattern("beat", 480, (Step(0, 0, fade_frames=0),)),),
                            (Placement("a", "beat", 0), Placement("b", "beat", 480)))
    project = SampleProject(sequence,
                            tuple(SourceIdentity.from_audio(k, v) for k, v in sources.items()),
                            (ProjectTrack("first", "one", (SampleSlice(0, 3),)),
                             ProjectTrack("second", "two", (SampleSlice(0, 3),), .5)),
                            (PlacementRoute("a", "first"), PlacementRoute("b", "second")),
                            channels=1, gain=1.)
    return project, sources


def test_project_roundtrip_and_render():
    project, sources = project_fixture()
    encoded = encode_project(project)
    decoded = parse_project(encoded)
    assert decoded == project
    assert encode_project(decoded) == encoded
    result = decoded.render(sources)
    expected = np.zeros(8000, dtype=np.float32)
    expected[:3] = sources["one"].samples[0]
    expected[4000:4003] = sources["two"].samples[0] * .5
    np.testing.assert_array_equal(result.audio.samples[0], expected)


def test_pcm_identity_includes_clock_and_layout():
    _, sources = project_fixture()
    mono = sources["one"]
    a = SourceIdentity.from_audio("one", mono)
    b = SourceIdentity.from_audio("renamed", mono)
    assert a.sha256 == b.sha256
    assert SourceIdentity.from_audio("one", make_buffer(mono.samples, 16000)).sha256 != a.sha256
    stereo = make_buffer(np.tile(mono.samples, (2, 1)), 8000)
    flat = make_buffer(stereo.samples.flatten(), 8000)
    assert pcm_bytes(stereo) == pcm_bytes(flat)
    assert SourceIdentity.from_audio("x", stereo).sha256 != SourceIdentity.from_audio("x", flat).sha256
    with pytest.raises(SequenceError, match="standard"):
        SourceIdentity.from_audio("x", make_buffer(stereo.samples, 8000,
                                                   layout=AudioLayout(2, "stereo", ("R", "L"))))


def test_canonical_little_endian_channel_first():
    import struct
    samples = np.array([[1., -.5], [.25, -.125]], dtype=np.float32)
    source = make_buffer(samples, 8000)
    identity = SourceIdentity.from_audio("s", source)
    expected = struct.pack("<ffff", 1., -.5, .25, -.125)
    assert pcm_bytes(source) == expected
    decoded = identity.decode(expected)
    np.testing.assert_array_equal(decoded.samples, samples)
    with pytest.raises(ValueError):
        decoded.samples[0, 0] = 0


def test_asset_tampering_and_binding_rejected():
    project, sources = project_fixture()
    asset = project.sources[0]
    data = pcm_bytes(sources["one"])
    with pytest.raises(AudioIntegrityError, match="byte count"):
        asset.decode(data[:-1])
    with pytest.raises(AudioIntegrityError, match="digest"):
        asset.decode(bytes([data[0] ^ 1]) + data[1:])
    with pytest.raises(AudioIntegrityError, match="identity mismatch"):
        project.bind({"one": sources["two"], "two": sources["one"]})
    with pytest.raises(SequenceError, match="exactly match"):
        project.bind({"one": sources["one"]})
    with pytest.raises(SequenceError, match="exactly match"):
        project.bind({**sources, "extra": sources["one"]})


@pytest.mark.parametrize("digest", ["A" * 64, "0" * 63, "x" * 64, None, 1])
def test_digest_syntax(digest):
    with pytest.raises(SequenceError, match="SHA256"):
        SourceIdentity("one", 8000, 1, 1, digest)


def test_source_budget_before_decode(monkeypatch):
    from sonumio.audio_core import sample_sequence_project as module, sample_asset_identity as identity
    project, sources = project_fixture()
    monkeypatch.setattr(identity, "MAX_ASSET_BYTES", 8)
    with pytest.raises(AudioLimitError, match="asset"):
        SourceIdentity.from_audio("one", sources["one"])
    with pytest.raises(AudioLimitError, match="asset"):
        SourceIdentity("one", 8000, 3, 1, "0" * 64)
    monkeypatch.setattr(identity, "MAX_ASSET_BYTES", 24 * 1024 * 1024)
    monkeypatch.setattr(module, "MAX_SOURCE_BYTES", 16)
    with pytest.raises(AudioLimitError, match="total source"):
        replace(project)


def test_project_reference_validation():
    project, _ = project_fixture()
    with pytest.raises(SequenceError, match="duplicate source"):
        replace(project, sources=(project.sources[0], project.sources[0]))
    with pytest.raises(SequenceError, match="duplicate source or track"):
        replace(project, tracks=(project.tracks[0], project.tracks[0]))
    with pytest.raises(SequenceError, match="unknown or unused"):
        replace(project, tracks=(project.tracks[0], replace(project.tracks[1], source="unknown")))
    with pytest.raises(SequenceError, match="unknown project route"):
        replace(project, routes=(project.routes[0], PlacementRoute("b", "unknown")))
    with pytest.raises(SequenceError, match="duplicate or missing"):
        replace(project, routes=(project.routes[0], project.routes[0]))
    with pytest.raises(SequenceError, match="slice extends"):
        replace(project, tracks=(project.tracks[0], replace(project.tracks[1], slices=(SampleSlice(0, 4),))))
    with pytest.raises(SequenceError, match="clocks"):
        replace(project, sources=(project.sources[0], replace(project.sources[1], sample_rate=16000)))


def test_skipped_steps_still_validate_references():
    project, _ = project_fixture()
    p = project.sequence.patterns[0]
    for step, message in ((Step(0, 1, chance_per_mille=0), "missing track slice"),
                          (Step(0, 0, pan=.5, chance_per_mille=0), "pan conflicts")):
        sequence = replace(project.sequence, patterns=(replace(p, steps=(step,)),))
        with pytest.raises(SequenceError, match=message):
            replace(project, sequence=sequence)


@pytest.mark.parametrize("data", [b"", b"\xff", b"{", b"[]", b'{"format":1,"format":2}',
                                  b'{"format":NaN}', b"[" * 5000 + b"]" * 5000])
def test_malformed_manifest(data):
    with pytest.raises(SequenceError):
        parse_project(data)


@pytest.mark.parametrize("mutation", [
    lambda obj: obj.update(format="future"),
    lambda obj: obj.update(extra=True),
    lambda obj: obj["sources"][0].update(extra=True),
    lambda obj: obj["sources"][0].update(channels=True),
    lambda obj: obj["tracks"][0].update(slices="bad"),
    lambda obj: obj["tracks"][0]["slices"][0].update(stop_frame=-1),
    lambda obj: obj["routes"].pop(),
    lambda obj: obj.update(gain=2),
])
def test_strict_manifest_schema(mutation):
    project, _ = project_fixture()
    raw = json.loads(encode_project(project))
    mutation(raw)
    with pytest.raises((SequenceError, AudioContractError)):
        parse_project(json.dumps(raw).encode())
