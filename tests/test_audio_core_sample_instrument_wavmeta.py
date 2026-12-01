from dataclasses import replace
from hashlib import sha256
import struct

import numpy as np
import pytest

from sonumio.audio_core.contracts import make_buffer
from sonumio.audio_core.dither import QuantizationSettings
from sonumio.audio_core.errors import AudioFormatError, AudioIntegrityError, AudioLimitError
from sonumio.audio_core.sample_instrument_wavmeta import (CuePoint,CueRegion,CueText,WavCueMetadata,
    WavSamplerLoop,WavSamplerMetadata,inspect_wav_metadata,rewrite_wav_metadata,encode_smpl,encode_cues,_chunks,_chunk)
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.waveio import encode_wav_bytes,decode_wav_bytes


def wav(bits=16,channels=1,frames=33):
    values=np.linspace(-.8,.8,frames,dtype=np.float32)
    if channels==2:values=np.stack((values,-values))
    return encode_wav_bytes(make_buffer(values,8000),settings=QuantizationSettings(bits=bits))


def append(data,*chunks):
    result=data[8:]+b''.join(chunks)
    return b'RIFF'+struct.pack('<I',len(result))+result


def sampler():
    return WavSamplerMetadata(60,2**31,125000,manufacturer=10,product=2,
        loops=(WavSamplerLoop(1,'forward',2,12),WavSamplerLoop(2,'pingpong',14,30)),sampler_data=b'\x01\x02\x03')


def cues():
    return WavCueMetadata((CuePoint(1,2,0),CuePoint(2,14,14),CuePoint(3,33,33)),
        (CueText(1,'label','Loop one'),CueText(2,'note','स्वर')),
        (CueRegion(1,10,text='Test',codepage=65001),))


@pytest.mark.parametrize('bits',[8,16,24,32])
@pytest.mark.parametrize('channels',[1,2])
def test_round_trip_metadata_preserves_exact_audio_and_unrelated_chunks(bits,channels):
    data=append(wav(bits,channels),_chunk(b'JUNK',b'odd'),_chunk(b'LIST',b'INFO'+_chunk(b'INAM',b'original\0')))
    original=inspect_wav_metadata(data)
    result=rewrite_wav_metadata(data,expected_sha256=sha256(data).hexdigest(),sampler=sampler(),cues=cues())
    report=result.after
    assert result.before==original and report.sampler==sampler() and report.cues==cues()
    assert report.sampler.pitch_cents==50 and report.sampler.summary(8000)['sample_period_matches_clock']
    assert report.pcm_payload_sha256==original.pcm_payload_sha256
    np.testing.assert_array_equal(decode_wav_bytes(data).samples,decode_wav_bytes(result.data).samples)
    def unrelated(raw):
        return [raw[s.header:s.padded_stop] for s in _chunks(raw,12,len(raw))
                if s.name not in (b'smpl',b'cue ') and not (s.name==b'LIST' and raw[s.start:s.start+4]==b'adtl')]
    assert unrelated(result.data)==unrelated(data)
    assert result.summary()['pcm_unchanged']


def test_rewrite_one_family_preserves_other_verbatim():
    data=wav();first=rewrite_wav_metadata(data,expected_sha256=sha256(data).hexdigest(),sampler=sampler(),cues=cues())
    second=rewrite_wav_metadata(first.data,expected_sha256=first.after.source_sha256,sampler=None)
    assert second.after.sampler is None and second.after.cues==cues()
    third=rewrite_wav_metadata(second.data,expected_sha256=second.after.source_sha256,cues=None)
    assert third.data==data


def test_wire_loop_inclusive_end_and_fraction_fields():
    raw=encode_smpl(sampler(),33)
    header=struct.unpack_from('<9I',raw)
    assert header==(10,2,125000,60,2**31,0,0,2,3)
    assert struct.unpack_from('<6I',raw,36)==(1,0,2,11,0,0)
    assert struct.unpack_from('<6I',raw,60)==(2,1,14,29,0,0)
    assert raw[-3:]==b'\x01\x02\x03'


def test_legacy_latin1_label_and_unknown_annotation_preservation():
    data=wav();points=struct.pack('<I',1)+struct.pack('<II4sIII',4,0,b'data',0,0,10)
    adtl=b'adtl'+_chunk(b'labl',struct.pack('<I',4)+b'caf\xe9\0')+_chunk(b'unkn',b'x')
    data=append(data,_chunk(b'cue ',points),_chunk(b'LIST',adtl))
    checked=inspect_wav_metadata(data)
    assert checked.cues.texts[0].text=='café' and checked.cues.unknown_adtl_chunks==('unkn',)
    result=rewrite_wav_metadata(data,expected_sha256=checked.source_sha256,sampler=sampler())
    assert result.after.cues==checked.cues
    with pytest.raises(SequenceError,match='discard unknown'):
        rewrite_wav_metadata(data,expected_sha256=checked.source_sha256,cues=None)
    removed=rewrite_wav_metadata(data,expected_sha256=checked.source_sha256,cues=None,discard_unknown_annotations=True)
    assert removed.after.cues==WavCueMetadata()


def test_metadata_digest_guard_and_invalid_noop():
    data=wav()
    with pytest.raises(AudioIntegrityError):inspect_wav_metadata(data,expected_sha256='0'*64)
    with pytest.raises(AudioIntegrityError):rewrite_wav_metadata(data,expected_sha256='0'*64,sampler=sampler())
    with pytest.raises(SequenceError,match='explicit'):
        rewrite_wav_metadata(data,expected_sha256=sha256(data).hexdigest())
    with pytest.raises(SequenceError,match='unused'):
        rewrite_wav_metadata(data,expected_sha256=sha256(data).hexdigest(),sampler=sampler(),discard_unknown_annotations=True)


@pytest.mark.parametrize('change',[lambda x:x[:-1],lambda x:x+b'\0',
    lambda x:x[:28]+struct.pack('<I',129)+x[32:],
    lambda x:x[:40]+struct.pack('<I',3)+x[44:],
    lambda x:x[:48]+struct.pack('<I',99)+x[52:],
    lambda x:x[:12]+struct.pack('<I',128)+x[16:]])
def test_malformed_sampler_records(change):
    data=append(wav(),_chunk(b'smpl',change(encode_smpl(sampler(),33))))
    with pytest.raises((SequenceError,AudioFormatError,AudioLimitError)):inspect_wav_metadata(data)


def test_duplicate_sampler_cue_and_annotation_chunks():
    data=wav();s=_chunk(b'smpl',encode_smpl(sampler(),33));c,a=encode_cues(cues(),33)
    for chunks in ((s,s),(_chunk(b'cue ',c),_chunk(b'cue ',c)),(_chunk(b'cue ',c),_chunk(b'LIST',a),_chunk(b'LIST',a))):
        with pytest.raises(AudioFormatError,match='duplicate'):inspect_wav_metadata(append(data,*chunks))


@pytest.mark.parametrize('payload',[b'',struct.pack('<I',2),
    struct.pack('<I',1)+struct.pack('<II4sIII',1,0,b'JUNK',0,0,4),
    struct.pack('<I',1)+struct.pack('<II4sIII',1,0,b'data',1,0,4),
    struct.pack('<I',1)+struct.pack('<II4sIII',1,0,b'data',0,0,34)])
def test_bad_cue_tables(payload):
    with pytest.raises((AudioFormatError,SequenceError)):inspect_wav_metadata(append(wav(),_chunk(b'cue ',payload)))


def test_orphan_duplicate_and_invalid_annotation_records():
    cue=struct.pack('<I',1)+struct.pack('<II4sIII',1,0,b'data',0,0,5)
    records=[[_chunk(b'labl',struct.pack('<I',2)+b'x\0')],
        [_chunk(b'labl',struct.pack('<I',1)+b'x\0')]*2,
        [_chunk(b'labl',struct.pack('<I',1)+b'x')],
        [_chunk(b'ltxt',struct.pack('<II4sHHHH',1,30,b'rgn ',0,0,0,0))]]
    for rows in records:
        with pytest.raises((AudioFormatError,SequenceError)):
            inspect_wav_metadata(append(wav(),_chunk(b'cue ',cue),_chunk(b'LIST',b'adtl'+b''.join(rows))))


def test_cue_region_metadata_constraints():
    with pytest.raises(SequenceError):WavCueMetadata((CuePoint(1,0),CuePoint(1,1)))
    with pytest.raises(SequenceError):CueText(1,'label','bad\0text')
    with pytest.raises(SequenceError):WavCueMetadata((),(CueText(1,'label','orphan'),))
    with pytest.raises(SequenceError):encode_cues(WavCueMetadata((CuePoint(1,0),),regions=(CueRegion(1,3,codepage=1252,text='abc'),)),33)


def test_metadata_limits_before_parsing(monkeypatch):
    from sonumio.audio_core import sample_instrument_wavmeta as module
    data=append(wav(),_chunk(b'smpl',encode_smpl(sampler(),33)))
    monkeypatch.setattr(module,'MAX_METADATA_BYTES',10)
    with pytest.raises(AudioLimitError,match='aggregate'):inspect_wav_metadata(data)
