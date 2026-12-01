"""Verified metadata-to-bank authoring and lossless rewrite transactions."""
from dataclasses import replace
from hashlib import sha256
import json

import numpy as np
import pytest

from sonumio.audio_core.errors import AudioIntegrityError,AudioLimitError
from sonumio.audio_core.sample_instrument_wavcapture import (CaptureSource,MetadataZone,MetadataProgram,
    MetadataBankPlan,preflight_metadata_capture,import_metadata_bank,parse_metadata_bank_plan)
from sonumio.audio_core.sample_instrument_wavmeta import (WavSamplerMetadata,WavSamplerLoop,WavCueMetadata,
    CuePoint,CueRegion,rewrite_wav_metadata,inspect_wav_metadata)
from sonumio.audio_core.sample_instrument_wavmeta_io import (parse_wav_metadata_edit,publish_wav_metadata_edit)
from sonumio.audio_core.sample_instrument_model import InstrumentNote,InstrumentPart,InstrumentScore,InstrumentRenderOptions
from sonumio.audio_core.sample_instrument_render import PreparedInstrument
from sonumio.audio_core.sample_sequence import SequenceError,TempoMap,TempoPoint
from sonumio.audio_core.waveio import decode_wav_bytes
from test_audio_core_sample_instrument_wavmeta import wav


def fixture(*,sampler=None,cues=None):
    raw=wav(frames=33)
    if sampler is None:sampler=WavSamplerMetadata(60,2**31,125000,loops=(WavSamplerLoop(1,'forward',4,16),))
    if cues is None:cues=WavCueMetadata((CuePoint(1,2),CuePoint(2,20)),regions=(CueRegion(1,18),))
    result=rewrite_wav_metadata(raw,expected_sha256=sha256(raw).hexdigest(),sampler=sampler,cues=cues)
    return result.data


def plan(raw,zone=None):
    zone=zone or MetadataZone('a','src',region_cue=1,loop_id=1)
    return MetadataBankPlan((CaptureSource('src',sha256(raw).hexdigest()),),(MetadataProgram('patch',(zone,)),),8000)


def test_metadata_capture_resolves_half_open_geometry_and_tuning():
    raw=fixture();p=plan(raw)
    assert parse_metadata_bank_plan(p.encode())==p
    preflight=preflight_metadata_capture(p,{'src':raw})
    assert not preflight.summary()['pcm_allocated'] and preflight.decoded_pcm_bytes==33*4
    result=import_metadata_bank(p,{'src':raw});zone=result.selection.bank.programs[0].zones[0]
    assert (zone.start,zone.stop,zone.root_note,zone.tuning_cents)==(2,20,60,-50)
    assert (zone.loop.start,zone.loop.stop)==(4,16)
    np.testing.assert_array_equal(result.selection.sources['src'].samples,decode_wav_bytes(raw).samples)
    assert result.summary()['source_count']==1


def test_explicit_frame_and_cue_mix_with_root_override():
    raw=fixture();z=MetadataZone('a','src','explicit',62,start_cue=1,stop_frame=10,tuning_cents=25)
    result=import_metadata_bank(plan(raw,z),{'src':raw});zone=result.selection.bank.programs[0].zones[0]
    assert (zone.start,zone.stop,zone.root_note,zone.tuning_cents)==(2,10,62,25)
    assert not result.preflight.zones[0].root_from_metadata


def test_plain_wav_explicit_root_can_render_without_metadata():
    raw=wav();z=MetadataZone('a','src','explicit',60,start_frame=3,stop_frame=8,interpolation='linear')
    result=import_metadata_bank(plan(raw,z),{'src':raw});score=InstrumentScore(TempoMap(4000,(TempoPoint(0,120000),)),24,
        (InstrumentPart('main','patch'),),(InstrumentNote('n','main',0,10,60,127),))
    rendered=PreparedInstrument(result.selection.bank,score,result.selection.sources,InstrumentRenderOptions(8000,1,1)).render()
    expected=np.r_[decode_wav_bytes(raw).samples[0,3:8],np.zeros(19)]
    np.testing.assert_array_equal(rendered.audio.samples[0],expected)
    with pytest.raises(SequenceError,match='smpl'):
        preflight_metadata_capture(plan(raw,MetadataZone('a','src')),{'src':raw})


@pytest.mark.parametrize('loop',[WavSamplerLoop(1,'backward',4,16),WavSamplerLoop(1,'forward',4,16,1),
    WavSamplerLoop(1,'forward',4,16,0,3)])
def test_unrepresentable_loop_semantics_fail_before_allocation(loop):
    raw=fixture(sampler=WavSamplerMetadata(loops=(loop,)))
    with pytest.raises(SequenceError,match='unsupported backward'):
        import_metadata_bank(plan(raw),{'src':raw})


@pytest.mark.parametrize('zone',[MetadataZone('a','src',start_cue=99),MetadataZone('a','src',region_cue=2),
    MetadataZone('a','src',start_frame=12,stop_frame=6),MetadataZone('a','src',start_frame=6,stop_frame=20,loop_id=1),
    MetadataZone('a','src',loop_id=99)])
def test_missing_or_incompatible_marker_selection(zone):
    raw=fixture()
    with pytest.raises(SequenceError):preflight_metadata_capture(plan(raw,zone),{'src':raw})


def test_conflicting_capture_options_are_rejected():
    for fields in ({'root_note':60},{'root_mode':'explicit'},{'start_frame':0,'start_cue':1},
        {'region_cue':1,'stop_frame':10},{'loop_crossfade':2},{'loop_release_mode':'exit'}):
        with pytest.raises(SequenceError):MetadataZone('a','src',**fields)


def test_exact_source_guard_and_combined_limit(monkeypatch):
    from sonumio.audio_core import sample_instrument_wavcapture as module
    raw=fixture();p=plan(raw)
    with pytest.raises(AudioIntegrityError):preflight_metadata_capture(p,{'src':raw+b'x'})
    with pytest.raises(SequenceError,match='exactly'):
        preflight_metadata_capture(p,{'wrong':raw})
    monkeypatch.setattr(module,'MAX_INSTRUMENT_ASSET_BYTES',100)
    monkeypatch.setattr(module,'decode_wav_bytes',lambda *a,**k:pytest.fail('allocated before preflight'))
    with pytest.raises(AudioLimitError):import_metadata_bank(p,{'src':raw})


def test_multiple_programs_reuse_source_without_pcm_duplication():
    raw=fixture();p=plan(raw);other=MetadataProgram('other',(MetadataZone('b','src',root_mode='explicit',root_note=65,start_cue=1,stop_cue=2),))
    p=replace(p,programs=(*p.programs,other));result=import_metadata_bank(p,{'src':raw})
    assert len(result.selection.bank.assets)==1 and len(result.selection.bank.programs)==2
    assert result.preflight.decoded_pcm_bytes==33*4


def test_metadata_edit_json_distinguishes_absent_and_null(tmp_path):
    raw=fixture();source=tmp_path/'source.wav';source.write_bytes(raw)
    edit=parse_wav_metadata_edit(json.dumps({'format':'sonumio-wav-metadata-edit-v1','source_sha256':sha256(raw).hexdigest(),'sampler':None}).encode())
    assert edit.replace_sampler and not edit.replace_cues
    out=tmp_path/'new.wav';result=publish_wav_metadata_edit(source,out,edit)
    assert result.after.sampler is None and result.after.cues==inspect_wav_metadata(raw).cues
    assert source.read_bytes()==raw
    with pytest.raises(AudioIntegrityError):publish_wav_metadata_edit(source,out,edit,expected_sha256='0'*64,overwrite=True)
    assert out.read_bytes()==result.data
    with pytest.raises(Exception,match='alias an input'):publish_wav_metadata_edit(source,source,edit,overwrite=True)


def test_edit_json_builds_bounded_sampler_and_cues():
    raw=wav();obj={'format':'sonumio-wav-metadata-edit-v1','source_sha256':sha256(raw).hexdigest(),
        'sampler':{'unity_note':64,'sampler_data_hex':'ab01','loops':[{'cue_id':4,'mode':'forward','start':2,'stop':16}]},
        'cues':{'points':[{'id':4,'frame':2}],'texts':[{'id':4,'kind':'label','text':'Loop'}]}}
    edit=parse_wav_metadata_edit(json.dumps(obj).encode());result=edit.apply(raw)
    assert result.after.sampler.sampler_data==b'\xab\x01'
    assert result.after.cues.texts[0].text=='Loop'
    for invalid in ({**obj,'extra':True},{**obj,'sampler':{'sampler_data_hex':'zz'}},
        {'format':obj['format'],'source_sha256':obj['source_sha256']}):
        with pytest.raises(SequenceError):parse_wav_metadata_edit(json.dumps(invalid).encode())
