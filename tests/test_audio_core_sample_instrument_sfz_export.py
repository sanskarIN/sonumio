"""Verify generated SFZ interchange against the actual bounded SFZ importer."""
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
import zipfile

import numpy as np
import pytest

from sonumio.audio_core.contracts import make_buffer
from sonumio.audio_core.errors import AudioFormatError, AudioIntegrityError
from sonumio.audio_core.sample_instrument_library import BankSelection
from sonumio.audio_core.sample_instrument_model import InstrumentBank, InstrumentProgram, InstrumentZone, SampleLoop, VoiceEnvelope
from sonumio.audio_core.sample_instrument_sfz import parse_sfz
from sonumio.audio_core.sample_instrument_sfz_export import (SFZExportPlan, create_sfz_export, parse_sfz_export,
    preflight_sfz_export, publish_sfz_export, select_sfz_member, verify_sfz_export)
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_bundle import _member
from sonumio.audio_core.sample_sequence_project import SourceIdentity
from sonumio.audio_core.waveio import decode_wav_bytes, inspect_wav_bytes


def bank(*, zones=None, samples=None, programs=None):
    samples=np.linspace(-.7,.7,32,dtype=np.float32) if samples is None else np.array(samples,dtype=np.float32)
    audio=make_buffer(samples,8000)
    identity=SourceIdentity.from_audio('sample',audio)
    zones=zones or (InstrumentZone('z','sample',0,audio.frames),)
    programs=programs or (InstrumentProgram('patch',zones),)
    return BankSelection(InstrumentBank((identity,),programs),{'sample':audio})


def plan(selection, **kwargs):
    result=SFZExportPlan(selection.digest,kwargs.pop('programs',tuple(p.name for p in selection.bank.programs)),**kwargs)
    return replace(result,accepted_losses=preflight_sfz_export(selection,result).required_losses)


@pytest.mark.parametrize('bits',[8,16,24,32])
def test_quantization_bounds_and_byte_exact_replay(bits):
    selection=bank();p=plan(selection,bits=bits)
    payload=create_sfz_export(selection,p)
    checked=verify_sfz_export(payload,expected_sha256=sha256(payload).hexdigest(),replay=selection)
    assert checked.replayed and not checked.summary()['external_sampler_equivalence_verified']
    record=checked.index.assets[0]
    wav=select_sfz_member(checked,record.path)
    assert inspect_wav_bytes(wav)[0].bits_per_sample==bits
    signal=decode_wav_bytes(wav).samples
    assert np.max(np.abs(signal-selection.sources['sample'].samples))<=2**(1-bits)
    assert record.maximum_error==pytest.approx(np.max(np.abs(signal.astype(np.float64)-selection.sources['sample'].samples)))
    assert checked.selection.sources['sample'].samples.tobytes()==signal.tobytes()
    assert p==parse_sfz_export(p.encode())


def test_sfz_text_preserves_geometry_envelope_and_reverse():
    envelope=VoiceEnvelope(1,7,11,.712345678,19)
    z=InstrumentZone('original','sample',2,30,61,40,80,11,101,17.125,.4,-.35,envelope,reverse=True,interpolation='sinc16')
    selection=bank(zones=(z,))
    p=plan(selection,output_rate=44100)
    result=verify_sfz_export(create_sfz_export(selection,p))
    text=select_sfz_member(result,'program-000.sfz')
    parsed=parse_sfz(text);assert parsed.samples==('samples/000.wav',)
    restored=result.selection.bank.programs[0].zones[0]
    assert (restored.start,restored.stop,restored.root_note)==(2,30,61)
    assert (restored.key_low,restored.key_high,restored.velocity_low,restored.velocity_high)==(40,80,11,101)
    assert replace(restored.envelope,sustain=envelope.sustain)==envelope
    assert restored.envelope.sustain==pytest.approx(envelope.sustain,abs=1e-10)
    assert restored.reverse and restored.interpolation=='sinc16'
    assert restored.gain==pytest.approx(z.gain) and restored.pan==pytest.approx(z.pan)
    assert result.index.programs[0].zone_names==('original',)


def test_round_robin_order_choke_and_release_loop_explicit():
    loop=SampleLoop(4,20,release_mode='exit')
    z=InstrumentZone('b','sample',0,32,loop=loop,alternate_group='group',choke_group='cut')
    a=replace(z,name='a',start=2)
    selection=bank(zones=(z,a));p=plan(selection)
    assert {'round-robin-counter-approximated','exclusive-cutoff-approximated','sustain-loop-exits-at-boundary'}<=set(p.accepted_losses)
    verified=verify_sfz_export(create_sfz_export(selection,p));rows=verified.selection.bank.programs[0].zones
    assert verified.index.programs[0].zone_names==('a','b')
    assert tuple(x.start for x in rows)==(2,0)
    assert rows[0].alternate_group==rows[1].alternate_group and rows[0].choke_group==rows[1].choke_group
    assert rows[0].loop==rows[1].loop==loop


def test_multi_program_shared_pcm_and_explicit_selection():
    z=InstrumentZone('a','sample',0,32)
    selection=bank(programs=(InstrumentProgram('first',(z,),gain=.5),InstrumentProgram('second',(z,),velocity_exponent=0.)))
    p=plan(selection,programs=('second','first'))
    verified=verify_sfz_export(create_sfz_export(selection,p),replay=selection)
    assert [r.name for r in verified.index.programs]==['second','first'] and len(verified.index.assets)==1
    assert len(verified.members)==4
    assert verified.selection.bank.programs[0].velocity_exponent==0.
    assert verified.selection.bank.programs[1].zones[0].gain==pytest.approx(.5)
    chosen=plan(selection,programs=('first',));single=verify_sfz_export(create_sfz_export(selection,chosen))
    assert single.summary()['programs']==['first']


def test_seeded_dither_reproducible_and_independent_plan():
    selection=bank(samples=np.full(32,.00003));p=plan(selection,bits=16,dither_seed=7)
    raw=create_sfz_export(selection,p)
    assert raw==create_sfz_export(selection,p)
    altered=create_sfz_export(selection,replace(p,dither_seed=8))
    a,b=verify_sfz_export(raw),verify_sfz_export(altered)
    assert a.index.assets[0].wav_sha256!=b.index.assets[0].wav_sha256


@pytest.mark.parametrize('change,match',[(dict(loop=SampleLoop(2,20,'pingpong')),'ping-pong'),
    (dict(loop=SampleLoop(2,20,crossfade=2)),'crossfaded'),(dict(gain=0.),'gain'),
    (dict(gain=2.),'gain'),(dict(choke_group='x',choke_fade=2),'choke-fade')])
def test_unsupported_zone_behavior_fails_preflight(change,match):
    selection=bank(zones=(replace(InstrumentZone('z','sample',0,32),**change),))
    with pytest.raises(SequenceError,match=match):preflight_sfz_export(selection,SFZExportPlan(selection.digest,('patch',)))


@pytest.mark.parametrize('change,match',[(dict(velocity_exponent=.5),'velocity exponent'),
    (dict(bend_range_cents=300.),'bend range'),(dict(key_tuning_cents=(1.,)*128),'microtonal')])
def test_unsupported_program_behavior_fails_preflight(change,match):
    program=replace(InstrumentProgram('patch',(InstrumentZone('z','sample',0,32),)),**change)
    selection=bank(programs=(program,))
    with pytest.raises(SequenceError,match=match):preflight_sfz_export(selection,SFZExportPlan(selection.digest,('patch',)))


def test_alternate_coverage_and_interpolation_must_be_unambiguous():
    a=InstrumentZone('a','sample',0,32,alternate_group='rr')
    selection=bank(zones=(a,replace(a,name='b',key_low=30)))
    with pytest.raises(SequenceError,match='coverage'):plan(selection)
    selection=bank(zones=(a,replace(a,name='b',interpolation='nearest')))
    with pytest.raises(SequenceError,match='interpolation'):plan(selection)


def test_clipping_and_loss_acknowledgements():
    selection=bank(samples=[-1.1,0,1.3]);p=plan(selection)
    with pytest.raises(SequenceError,match='normalized range'):create_sfz_export(selection,p)
    p=replace(p,allow_clipping=True)
    with pytest.raises(SequenceError,match='acknowledgements'):create_sfz_export(selection,replace(p,accepted_losses=()))
    checked=verify_sfz_export(create_sfz_export(selection,p))
    assert checked.index.assets[0].overrange_samples==2 and 'source-clipping' in checked.index.required_losses


def rewrite(raw,edit):
    with zipfile.ZipFile(BytesIO(raw)) as archive:
        rows={i.filename:archive.read(i) for i in archive.infolist()}
    edit(rows);stream=BytesIO()
    with zipfile.ZipFile(stream,'w',compression=zipfile.ZIP_STORED) as archive:
        for k,v in rows.items():archive.writestr(_member(k),v)
    return stream.getvalue()


@pytest.mark.parametrize('member',['samples/000.wav','program-000.sfz'])
def test_tampered_payloads_fail(member):
    selection=bank();raw=create_sfz_export(selection,plan(selection))
    def edit(rows):
        data=rows[member];rows[member]=data[:-1]+bytes([data[-1]^1])
    with pytest.raises(AudioIntegrityError,match='checksum'):verify_sfz_export(rewrite(raw,edit))


def test_manifest_binding_and_membership_tamper():
    selection=bank();raw=create_sfz_export(selection,plan(selection))
    def edit(rows):
        obj=json.loads(rows['export.json']);obj['programs'][0]['import_plan']['bindings'][0]['identity']['sha256']='0'*64
        rows['export.json']=json.dumps(obj,sort_keys=True,separators=(',',':')).encode()
    with pytest.raises(AudioIntegrityError,match='binding'):verify_sfz_export(rewrite(raw,edit))
    with pytest.raises(AudioFormatError,match='unexpected'):verify_sfz_export(rewrite(raw,lambda rows:rows.update({'hidden.bin':b'x'})))
    with pytest.raises(AudioFormatError):verify_sfz_export(raw+b'append')


def test_atomic_publish_and_replay_source_identity(tmp_path):
    selection=bank();p=plan(selection);out=tmp_path/'bank.zip'
    with pytest.raises(AudioIntegrityError):publish_sfz_export(out,selection,p,expected_sha256='0'*64)
    assert not out.exists()
    good=publish_sfz_export(out,selection,p)
    assert sha256(out.read_bytes()).hexdigest()==good.archive_sha256
    with pytest.raises(AudioIntegrityError):verify_sfz_export(out.read_bytes(),replay=bank(samples=np.zeros(32)))
    with pytest.raises(SequenceError):select_sfz_member(good,'../escape.wav')
    with pytest.raises(AudioIntegrityError):publish_sfz_export(out,selection,p,expected_sha256='0'*64,overwrite=True)
    assert sha256(out.read_bytes()).hexdigest()==good.archive_sha256
