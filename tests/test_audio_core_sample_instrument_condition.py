"""Independent signal and coordinate references for bank conditioning."""
from dataclasses import replace
import json
import math

import numpy as np
import pytest

from sonumio.audio_core.contracts import make_buffer
from sonumio.audio_core.errors import AudioIntegrityError, AudioLimitError
from sonumio.audio_core.sample_instrument_condition import (AssetCondition, ConditionPlan, condition_bank,
    map_boundary, parse_condition_plan, preflight_condition)
from sonumio.audio_core.sample_instrument_library import BankSelection, create_bank_library, verify_bank_library
from sonumio.audio_core.sample_instrument_model import InstrumentBank, InstrumentProgram, InstrumentZone, SampleLoop, VoiceEnvelope
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_project import SourceIdentity


def fixture(samples=None, *, rate=8000, zone=None):
    samples = np.linspace(-.2,.2,32,dtype=np.float32) if samples is None else np.asarray(samples,dtype=np.float32)
    audio = make_buffer(samples,rate)
    identity = SourceIdentity.from_audio('src',audio)
    zone = zone or InstrumentZone('zone','src',0,audio.frames)
    bank = InstrumentBank((identity,),(InstrumentProgram('patch',(zone,)),))
    return BankSelection(bank,{'src':audio})


def plan(bank, **kwargs):
    return ConditionPlan(bank.digest,(AssetCondition('src',bank.bank.assets[0].sha256,**kwargs),))


@pytest.mark.parametrize('old,new',[(8000,16000),(16000,8000),(44100,48000),(48000,44100),(8000,8000)])
def test_frame_mapping_matches_fraction_reference(old,new):
    from fractions import Fraction
    for i in range(512):
        assert map_boundary(i,old,new)==math.floor(Fraction(i*new,old)+Fraction(1,2))


def test_resample_remaps_all_loop_boundaries_and_keeps_envelope():
    zone=InstrumentZone('zone','src',2,28,loop=SampleLoop(6,20,'forward',2),envelope=VoiceEnvelope(8,4,3,.5,2))
    bank=fixture(zone=zone);p=plan(bank,target_rate=16000)
    prep=preflight_condition(bank,p)
    assert prep.output_pcm_bytes==64*4 and not prep.summary()['transformed_pcm_allocated']
    assert prep.geometries[0].estimated_taps>0
    result=condition_bank(bank,p);out=result.selection.bank.programs[0].zones[0]
    assert (out.start,out.stop,out.loop.start,out.loop.stop,out.loop.crossfade)==(4,56,12,40,4)
    assert out.envelope==zone.envelope and out.tuning_cents==zone.tuning_cents
    np.testing.assert_array_equal(result.selection.sources['src'].samples[:,::2],bank.sources['src'].samples)
    assert result.records[0].geometry.zones[0].maximum_error_seconds==0.
    assert verify_bank_library(create_bank_library(result.selection)).selection.digest==result.selection.digest


def test_downsampling_rejects_alias_and_preserves_constant():
    t=np.arange(2048)/16000
    # 6kHz at 16kHz is above the target 4kHz Nyquist.
    bank=fixture(.6*np.sin(2*np.pi*6000*t)+.2,rate=16000)
    result=condition_bank(bank,plan(bank,target_rate=8000))
    output=result.selection.sources['src'].samples[0,64:-64]
    assert np.max(np.abs(output-.2))<.002


def test_partition_invariant_resampling(monkeypatch):
    from sonumio.audio_core import sample_instrument_condition as module
    bank=fixture(np.sin(np.arange(91)*.123),rate=44100)
    p=plan(bank,target_rate=48000)
    first=condition_bank(bank,p).selection
    monkeypatch.setattr(module,'BLOCK',7)
    second=condition_bank(bank,p).selection
    assert first.digest==second.digest
    np.testing.assert_array_equal(first.sources['src'].samples,second.sources['src'].samples)


@pytest.mark.parametrize('mode,expected', [('mean',[[.15,.25,.35]]),('left',[[.1,.2,.3]]),
    ('right',[[.2,.3,.4]]),('swap',[[.2,.3,.4],[.1,.2,.3]])])
def test_channel_operation(mode,expected):
    bank=fixture([[.1,.2,.3],[.2,.3,.4]])
    result=condition_bank(bank,plan(bank,channel_mode=mode))
    np.testing.assert_allclose(result.selection.sources['src'].samples,expected,rtol=1e-7)
    assert result.records[0].identity.channels==len(expected)
    assert bank.sources['src'].channels==2


def test_dc_polarity_fades_and_normalization_order():
    original=np.array([.2,.4,.1,.3,.5,.6],dtype=np.float32)
    bank=fixture(original)
    result=condition_bank(bank,plan(bank,remove_dc=True,invert=True,fade_in=2,fade_out=2,target_peak=.5))
    reference=-(original.astype(np.float64)-np.mean(original,dtype=np.float64))
    reference[0]=reference[-1]=0
    reference*=.5/np.max(np.abs(reference))
    np.testing.assert_array_equal(result.selection.sources['src'].samples[0],reference.astype(np.float32))
    assert result.records[0].after.peak==.5
    assert result.records[0].after.rms==pytest.approx(np.sqrt(np.mean(reference**2)))
    np.testing.assert_array_equal(bank.sources['src'].samples[0],original)


def test_gain_compensation_matches_independent_scaled_product():
    bank=fixture();original=bank.sources['src'].samples
    result=condition_bank(bank,plan(bank,gain_db=6,compensate_zone_gain=True))
    factor=10**.3
    z=result.selection.bank.programs[0].zones[0]
    assert z.gain==pytest.approx(1/factor)
    np.testing.assert_allclose(result.selection.sources['src'].samples*z.gain,original,atol=1e-7)
    with pytest.raises(SequenceError,match='gain limit'):
        condition_bank(bank,plan(bank,gain_db=-20,compensate_zone_gain=True))


def test_loop_fade_must_be_explicit_and_reports_wrap_difference():
    bank=fixture(zone=InstrumentZone('zone','src',0,32,loop=SampleLoop(4,20)))
    with pytest.raises(SequenceError,match='intersect loop'):
        preflight_condition(bank,plan(bank,fade_in=8))
    with pytest.raises(SequenceError,match='unused'):
        preflight_condition(bank,plan(bank,fade_in=2,allow_loop_fade=True))
    result=condition_bank(bank,plan(bank,fade_in=8,allow_loop_fade=True))
    record=result.records[0];output=result.selection.sources['src'].samples
    assert record.geometry.zones[0].loop_touches_fade
    assert record.loops[0].after_jump==pytest.approx(abs(float(output[0,19])-float(output[0,4])))


def test_no_op_asset_and_unselected_assets_remain_exact():
    bank=fixture();other=make_buffer(np.array([.1,.2],np.float32),8000)
    base=bank.bank.programs[0]
    extra=InstrumentZone('extra','other',0,2)
    selection=BankSelection(InstrumentBank((*bank.bank.assets,SourceIdentity.from_audio('other',other)),
        (replace(base,zones=(*base.zones,extra)),)),{**bank.sources,'other':other})
    result=condition_bank(selection,plan(selection,target_rate=8000))
    assert result.selection.digest==selection.digest
    assert result.selection.sources['other'] is other


@pytest.mark.parametrize('kwargs',[{'gain_db':3,'target_peak':.4},{'channel_mode':'unknown'},
    {'target_peak':0},{'remove_dc':1},{'fade_in':-1},{'compensate_zone_gain':True},
    {'allow_loop_fade':True},{'interpolation':'linear'},{}])
def test_bad_operations(kwargs):
    bank=fixture()
    with pytest.raises((SequenceError,ValueError)):
        plan(bank,**kwargs)


def test_failure_preflight_guards_before_processing(monkeypatch):
    from sonumio.audio_core import sample_instrument_condition as module
    bank=fixture(zone=InstrumentZone('zone','src',0,32,loop=SampleLoop(4,7,crossfade=1)))
    monkeypatch.setattr(module,'_condition_asset',lambda *a:pytest.fail('allocated before complete preflight'))
    for p in (plan(bank,target_rate=24000,fade_in=1000), plan(bank,channel_mode='mean')):
        with pytest.raises(SequenceError):condition_bank(bank,p)
    monkeypatch.setattr(module,'MAX_CONDITION_TAPS',1)
    with pytest.raises(AudioLimitError):condition_bank(bank,plan(bank,target_rate=16000))
    stale=replace(plan(bank,invert=True),expected_bank_sha256='0'*64)
    with pytest.raises(AudioIntegrityError):condition_bank(bank,stale)
    stale=ConditionPlan(bank.digest,(AssetCondition('src','0'*64,invert=True),))
    with pytest.raises(AudioIntegrityError):condition_bank(bank,stale)


def test_normalization_silence_boost_and_overrange_guards():
    silent=fixture(np.zeros(32))
    with pytest.raises(SequenceError,match='silent'):
        condition_bank(silent,plan(silent,target_peak=.5))
    bank=fixture(np.full(32,.01))
    with pytest.raises(AudioLimitError,match='boost'):
        condition_bank(bank,plan(bank,target_peak=.9))
    loud=fixture(np.full(32,.8))
    with pytest.raises(SequenceError,match='normalized range'):
        condition_bank(loud,plan(loud,gain_db=6))
    report=condition_bank(loud,plan(loud,gain_db=6,allow_overrange=True)).records[0]
    assert report.after.overrange_samples==32 and report.after.peak>1


def test_plan_roundtrip_and_output_digest_guard():
    bank=fixture();p=plan(bank,invert=True)
    assert parse_condition_plan(p.encode())==p
    result=condition_bank(bank,p);identity=result.selection.bank.assets[0]
    assert condition_bank(bank,plan(bank,invert=True,expected_output_sha256=identity.sha256)).selection.digest==result.selection.digest
    with pytest.raises(AudioIntegrityError,match='output'):
        condition_bank(bank,plan(bank,invert=True,expected_output_sha256='0'*64))
    obj=json.loads(p.encode());obj['operations'][0]['unexpected']=True
    with pytest.raises(SequenceError):parse_condition_plan(json.dumps(obj).encode())
