"""Instrument stem archive integrity, quantization and replay regressions."""
from dataclasses import replace
from hashlib import sha256
import json
import numpy as np
import pytest

from sonumio.audio_core.errors import AudioContractError, AudioFormatError, AudioIntegrityError
from sonumio.audio_core.sample_instrument_archive import (
    InstrumentArchiveOptions, create_instrument_render_archive, verify_instrument_render_archive,
    publish_instrument_render_archive, select_instrument_payload, parse_archive_manifest,
)
from sonumio.audio_core.sample_instrument_model import InstrumentPart, InstrumentNote
from sonumio.audio_core.sample_preview_export import ExportSettings
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_preview import FrameRegion
from sonumio.audio_core.sample_sequence_project import _json, pcm_bytes
from sonumio.audio_core.waveio import inspect_wav_bytes, encode_wav_bytes
from sonumio.audio_core.dither import QuantizationSettings
from test_audio_core_sample_instrument_bundle import bundled, entries, archive_from


def two_parts(**kwargs):
    return bundled(parts=(InstrumentPart('a','patch'), InstrumentPart('b','patch',gain=.5)),
                   notes=(InstrumentNote('x','a',0,8,60,127),InstrumentNote('y','b',5,16,60,127)), **kwargs)


@pytest.mark.parametrize('bits', [8,16,24,32])
@pytest.mark.parametrize('channels', [1,2])
def test_integer_stems_match_independent_wav_encoding(bits,channels):
    b = two_parts(channels=channels)
    o = InstrumentArchiveOptions(FrameRegion(1,20),('a','b'),settings=ExportSettings(bits=bits,headroom_db=-3))
    data = create_instrument_render_archive(b,o,block_frames=3)
    v = verify_instrument_render_archive(data,replay_bundle=b,block_frames=13)
    assert v.replay_verified
    assert v.manifest.options == o
    rendered=b.prepare().render(o.region,retain_parts=o.parts)
    for part in (None,*o.parts):
        payload, rec = select_instrument_payload(data,part=part)
        expected=encode_wav_bytes(rendered.audio if part is None else rendered.parts[part],settings=QuantizationSettings(bits,headroom_db=-3))
        assert payload == expected
        assert rec.sha256 == sha256(payload).hexdigest()
        info,_=inspect_wav_bytes(payload)
        assert info.frames==19 and info.channels==channels


def test_float32_archive_preserves_overrange_and_signed_pcm():
    b=two_parts(values=[-.75,.75,1.25,-1.5]*4,master_gain=1)
    o=InstrumentArchiveOptions(FrameRegion(0,20),('a','b'),'float32')
    data=create_instrument_render_archive(b,o,block_frames=2)
    out=verify_instrument_render_archive(data,replay_bundle=b)
    assert out.summary()['unquantized_peak_verified']
    assert out.manifest.records[0].overrange_samples>0
    rendered=b.prepare().render(o.region,retain_parts=o.parts)
    for part in (None,*o.parts):
        payload,_=select_instrument_payload(data,part=part)
        assert payload==pcm_bytes(rendered.audio if part is None else rendered.parts[part])


def test_dither_replay_and_distinct_streams():
    b=bundled(parts=(InstrumentPart('a','patch'),InstrumentPart('b','patch')),
              notes=(InstrumentNote('x','a',0,8,60),InstrumentNote('y','b',0,8,60)),values=[0]*16)
    o=InstrumentArchiveOptions(FrameRegion(0,24),('a','b'),settings=ExportSettings(bits=8,dither_seed=42))
    data=create_instrument_render_archive(b,o,block_frames=1)
    assert data==create_instrument_render_archive(b,o,block_frames=11)
    assert select_instrument_payload(data,part='a')[0]!=select_instrument_payload(data,part='b')[0]
    assert verify_instrument_render_archive(data,replay_bundle=b).replay_verified


def test_no_clobber_clipping_and_checksum_failure(tmp_path):
    b=two_parts(values=[2]*16)
    o=InstrumentArchiveOptions(FrameRegion(0,24))
    path=tmp_path/'out.zip'
    with pytest.raises(AudioContractError):
        publish_instrument_render_archive(path,b,o)
    assert not path.exists()
    o=replace(o,settings=ExportSettings(allow_clipping=True))
    with pytest.raises(AudioIntegrityError):
        publish_instrument_render_archive(path,b,o,expected_sha256='0'*64)
    assert not path.exists()
    v=publish_instrument_render_archive(path,b,o)
    old=path.read_bytes()
    assert v.archive_sha256==sha256(old).hexdigest()
    with pytest.raises(FileExistsError):
        publish_instrument_render_archive(path,b,o)
    assert path.read_bytes()==old


@pytest.mark.parametrize('mutation', ['unknown','missing','trailing','preamble','short','corrupt','noncanonical','changed-peak'])
def test_tampering_rejected(mutation):
    b=two_parts();o=InstrumentArchiveOptions(FrameRegion(0,24),('a',),'float32')
    raw=create_instrument_render_archive(b,o)
    rows=entries(raw)
    if mutation=='unknown': raw=archive_from(rows+[('evil',b'x')])
    elif mutation=='missing': raw=archive_from(rows[:-1])
    elif mutation=='trailing': raw+=b'x'
    elif mutation=='preamble': raw=b'x'+raw
    elif mutation=='short': raw=archive_from([rows[0],(rows[1][0],rows[1][1][:-1]),rows[2]])
    elif mutation=='corrupt': raw=archive_from([rows[0],(rows[1][0],bytes([rows[1][1][0]^1])+rows[1][1][1:]),rows[2]])
    else:
        obj=json.loads(rows[0][1]);obj['records'][0]['effective_peak']*=.5 if mutation=='changed-peak' else 1
        raw=archive_from([(rows[0][0],_json(obj) if mutation=='changed-peak' else json.dumps(obj,indent=2).encode()),*rows[1:]])
    with pytest.raises((AudioFormatError,AudioIntegrityError,SequenceError)):
        verify_instrument_render_archive(raw)


def test_wav_peak_metadata_requires_replay():
    b=two_parts();o=InstrumentArchiveOptions(FrameRegion(0,24))
    raw=create_instrument_render_archive(b,o)
    rows=entries(raw);obj=json.loads(rows[0][1]);obj['records'][0]['effective_peak']*=.5
    raw=archive_from([(rows[0][0],_json(obj)),*rows[1:]])
    assert not verify_instrument_render_archive(raw).summary()['unquantized_peak_verified']
    with pytest.raises(AudioIntegrityError,match='replay'):
        verify_instrument_render_archive(raw,replay_bundle=b)


def test_missing_part_and_wrong_replay_source():
    b=two_parts();o=InstrumentArchiveOptions(FrameRegion(0,24),('a',))
    raw=create_instrument_render_archive(b,o)
    with pytest.raises(SequenceError):
        select_instrument_payload(raw,part='b')
    with pytest.raises(AudioIntegrityError):
        verify_instrument_render_archive(raw,replay_bundle=two_parts(values=[0]*16))
    with pytest.raises(SequenceError):
        create_instrument_render_archive(b,replace(o,parts=('missing',)))


@pytest.mark.parametrize('parts',[('b','a'),('a','a'),('a','../b')])
def test_part_names_are_canonical(parts):
    with pytest.raises(SequenceError):
        InstrumentArchiveOptions(FrameRegion(0,24),parts)


def test_float32_rejects_inapplicable_quantization_options():
    with pytest.raises(SequenceError):
        InstrumentArchiveOptions(FrameRegion(0,24),encoding='float32',settings=ExportSettings(bits=8))
