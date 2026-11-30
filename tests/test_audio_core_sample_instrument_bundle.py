"""Strict instrument interchange and existing sequencer/mixer bridge tests."""
from dataclasses import asdict, replace
from hashlib import sha256
from io import BytesIO
import json
import zipfile

import numpy as np
import pytest

from sonumio.audio_core.errors import AudioContractError, AudioFormatError, AudioIntegrityError
from sonumio.audio_core.sample_instrument_bundle import (MANIFEST, create_instrument_bundle, publish_instrument_bundle,
    read_instrument_bundle, verify_instrument_bundle)
from sonumio.audio_core.sample_instrument_delivery import (FlattenPlan, FlattenTrack, flatten_instrument,
    publish_flattened, stream_instrument_wav)
from sonumio.audio_core.sample_instrument_io import (InstrumentProject, encode_bank, encode_score, parse_bank,
    parse_instrument_project, parse_score)
from sonumio.audio_core.sample_instrument_model import InstrumentNote, InstrumentPart, InstrumentZone, SampleLoop, VoiceEnvelope
from sonumio.audio_core.sample_preview_export import ExportSettings
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_bundle import _member, read_bundle
from sonumio.audio_core.sample_sequence_preview import FrameRegion
from sonumio.audio_core.sample_sequence_project import _json, pcm_bytes
from sonumio.audio_core.waveio import decode_wav_bytes, encode_wav_bytes, inspect_wav_bytes
from sonumio.audio_core.dither import QuantizationSettings
from test_audio_core_sample_instrument import fixture


def project_fixture(**kwargs):
    bank, score, sources, options = fixture(**kwargs)
    return InstrumentProject(bank,score,options), sources


def bundled(**kwargs):
    p, sources = project_fixture(**kwargs)
    return verify_instrument_bundle(create_instrument_bundle(p,sources))


def archive_from(entries):
    stream=BytesIO()
    with zipfile.ZipFile(stream,"w",allowZip64=False) as z:
        for name,data in entries:
            z.writestr(_member(name),data)
    return stream.getvalue()


def entries(data):
    with zipfile.ZipFile(BytesIO(data)) as z:
        return [(x.filename,z.read(x)) for x in z.infolist()]


def test_all_manifest_roundtrips_are_canonical():
    zone=InstrumentZone("a","src",0,16,loop=SampleLoop(3,13,crossfade=4),envelope=VoiceEnvelope(1,2,3,.5,4))
    p,_=project_fixture(zones=(zone,))
    assert parse_bank(encode_bank(p.bank))==p.bank
    assert parse_score(encode_score(p.score))==p.score
    assert parse_instrument_project(p.encode())==p
    assert parse_instrument_project(p.encode()).encode()==p.encode()
    assert p.sha256==sha256(p.encode()).hexdigest()
    assert p.bank_sha256==sha256(encode_bank(p.bank)).hexdigest()


def test_minimal_noncanonical_authoring_expands_defaults():
    p,_=project_fixture()
    obj=json.loads(p.encode())
    obj["bank"]["programs"][0]["zones"][0]={"name":"a","source":"src","start":0,"stop":16}
    raw=json.dumps(obj,indent=2).encode()
    result=parse_instrument_project(raw)
    assert result.bank.programs[0].zones[0]==InstrumentZone("a","src",0,16)
    assert result.encode()!=raw


@pytest.mark.parametrize("mutate",[
    lambda o:o.update(format="bad"),lambda o:o.update(extra=1),
    lambda o:o["bank"]["assets"][0].update(path="file.wav"),
    lambda o:o["bank"]["programs"][0]["zones"][0].update(loop={"start":0,"stop":16,"file":"x"}),
    lambda o:o["score"]["notes"][0].update(key=True),
    lambda o:o["score"]["notes"][0].update(part="missing"),
    lambda o:o["options"].update(channels=3),
    lambda o:o["score"].update(controls=[{"part":"main","control":"bend","points":[]}]),
])
def test_manifest_rejects_unknown_fields_and_invalid_cross_references(mutate):
    p,_=project_fixture();o=json.loads(p.encode());mutate(o)
    with pytest.raises(SequenceError):
        parse_instrument_project(_json(o))


@pytest.mark.parametrize("raw",[b"",b"{",b'{"format":1,"format":2}',b'{"x":NaN}',b'\xff'])
def test_malformed_json(raw):
    with pytest.raises(SequenceError):
        parse_instrument_project(raw)


def test_archive_determinism_and_source_identity():
    p,source=project_fixture()
    data=create_instrument_bundle(p,source)
    assert data==create_instrument_bundle(p,source)
    b=verify_instrument_bundle(data,expected_sha256=sha256(data).hexdigest())
    assert b.project==p and b.summary(include_voices=True)["timeline"]["voice_count"]==1
    assert pcm_bytes(b.sources["src"])==pcm_bytes(source["src"])
    np.testing.assert_array_equal(b.prepare().render().audio.samples,b.prepare().render(block_frames=3).audio.samples)
    with pytest.raises(TypeError):
        b.sources["extra"]=source["src"]


def test_archive_payload_modified_even_with_recomputed_zip_crc():
    p,s=project_fixture();data=create_instrument_bundle(p,s)
    rows=entries(data);name,payload=rows[1]
    changed=bytes([payload[0]^1])+payload[1:]
    with pytest.raises(AudioIntegrityError,match="PCM digest"):
        verify_instrument_bundle(archive_from([rows[0],(name,changed)]))


@pytest.mark.parametrize("mutation",["extra","missing","noncanonical","short","path","trailing","preamble"])
def test_invalid_archive_members(mutation):
    p,s=project_fixture();data=create_instrument_bundle(p,s);rows=entries(data)
    if mutation=="extra": data=archive_from(rows+[("extra",b"x")])
    elif mutation=="missing": data=archive_from(rows[:1])
    elif mutation=="noncanonical": data=archive_from([(MANIFEST,json.dumps(json.loads(rows[0][1]),indent=1).encode()),rows[1]])
    elif mutation=="short": data=archive_from([rows[0],(rows[1][0],rows[1][1][:-1])])
    elif mutation=="path": data=archive_from([rows[0],("../bad",rows[1][1])])
    elif mutation=="trailing": data+=b"extra"
    else: data=b"x"+data
    with pytest.raises((AudioFormatError,AudioIntegrityError)):
        verify_instrument_bundle(data)


def test_publish_guards_expected_digest_and_no_clobber(tmp_path):
    p,s=project_fixture();path=tmp_path/"bank.zip"
    with pytest.raises(AudioIntegrityError):
        publish_instrument_bundle(path,p,s,expected_sha256="0"*64)
    assert not path.exists()
    b=publish_instrument_bundle(path,p,s)
    assert read_instrument_bundle(path,expected_sha256=b.archive_sha256).project==p
    old=path.read_bytes()
    with pytest.raises(FileExistsError):
        publish_instrument_bundle(path,p,s)
    assert path.read_bytes()==old
    assert list(tmp_path.iterdir())==[path]


@pytest.mark.parametrize("bits",[8,16,24,32])
@pytest.mark.parametrize("block",[1,7,64])
def test_streamed_wav_exactly_matches_existing_undithered_encoder(tmp_path,bits,block):
    b=bundled(channels=2);r=FrameRegion(2,18);path=tmp_path/"out.wav"
    actual=stream_instrument_wav(path,b,region=r,block_frames=block,settings=ExportSettings(bits=bits))
    expected=encode_wav_bytes(b.prepare().render(r).audio,settings=QuantizationSettings(bits=bits))
    assert path.read_bytes()==expected
    assert actual.wav.wav_sha256==sha256(expected).hexdigest()
    assert actual.region==r


def test_seeded_stream_is_partition_invariant(tmp_path):
    b=bundled(channels=2);settings=ExportSettings(bits=16,dither_seed=9)
    p=tmp_path/"a.wav";q=tmp_path/"b.wav"
    a=stream_instrument_wav(p,b,block_frames=1,settings=settings)
    z=stream_instrument_wav(q,b,block_frames=11,settings=settings)
    assert a.wav.wav_sha256==z.wav.wav_sha256 and p.read_bytes()==q.read_bytes()


def test_export_clipping_and_failed_checksum_leave_existing_output_unchanged(tmp_path):
    b=bundled(values=np.full(16,2.));path=tmp_path/"out.wav";path.write_bytes(b"original")
    with pytest.raises(AudioContractError,match="normalized"):
        stream_instrument_wav(path,b,overwrite=True)
    assert path.read_bytes()==b"original"
    with pytest.raises(AudioIntegrityError):
        stream_instrument_wav(path,b,settings=ExportSettings(allow_clipping=True),expected_sha256="0"*64,overwrite=True)
    assert path.read_bytes()==b"original"
    out=stream_instrument_wav(path,b,settings=ExportSettings(headroom_db=-12),overwrite=True)
    assert out.overrange_samples==0 and out.effective_peak<1
    assert list(tmp_path.iterdir())==[path]


def test_single_master_flatten_preserves_pcm_exactly(tmp_path):
    b=bundled(channels=2);r=FrameRegion(2,20)
    plan=FlattenPlan(b.archive_sha256,(FlattenTrack("frozen"),),region=r)
    f=flatten_instrument(b,plan)
    expected=b.prepare().render(r).audio
    assert pcm_bytes(f.sources["frozen"])==pcm_bytes(expected)
    np.testing.assert_array_equal(f.project.render(f.sources).audio.samples,expected.samples)
    path=tmp_path/"flat.zip"
    published=publish_flattened(path,b,plan)
    np.testing.assert_array_equal(read_bundle(path,expected_sha256=published.archive_sha256).render().audio.samples,expected.samples)


def test_multi_part_flatten_and_mixer_compatibility():
    from sonumio.audio_core.sample_mix_graph import MixGraph, MixNode, MixEdge
    from sonumio.audio_core.sample_mix_render import PreparedMix, MixRenderOptions
    # Verify flattened part samples using the existing sequencer. The
    # mixer compatibility is also exercised through its normal route graph.
    parts=(InstrumentPart("main","patch"),InstrumentPart("aux","patch",gain=.5))
    notes=(InstrumentNote("n1","main",0,8,60,127),InstrumentNote("n2","aux",3,12,60,127))
    b=bundled(parts=parts,notes=notes,channels=2)
    f=flatten_instrument(b,FlattenPlan(b.archive_sha256,(FlattenTrack("one","main",.5),FlattenTrack("two","aux"))))
    assert f.verify_render()["sample_values_verified"]
    graph=MixGraph((MixNode("one", "one"), MixNode("two", "two"), MixNode("master")),
                   (MixEdge("one", "master"), MixEdge("two", "master")), "master")
    mixed=PreparedMix(f.project,f.sources,graph,MixRenderOptions(FrameRegion(0,f.region.frames),block_frames=5)).render()
    np.testing.assert_array_equal(mixed.audio.samples,f.project.render(f.sources).audio.samples)


def test_flatten_rejects_mixing_master_with_parts_and_wrong_digest():
    b=bundled()
    with pytest.raises(SequenceError,match="combine"):
        FlattenPlan(b.archive_sha256,(FlattenTrack("a"),FlattenTrack("b","main")))
    with pytest.raises(AudioIntegrityError):
        flatten_instrument(b,FlattenPlan("0"*64,(FlattenTrack("a"),)))
