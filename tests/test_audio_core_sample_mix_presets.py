from dataclasses import replace
import json

import pytest

from sonumio.audio_core.errors import AudioContractError, AudioIntegrityError
from sonumio.audio_core.sample_mix_effects import GainInsert, DelayInsert, KeyedCompressor, StereoBalance
from sonumio.audio_core.sample_mix_presets import (
    MixPreset, PresetBank, PresetPlacement, PresetApplication, capture_preset, apply_presets,
    parse_preset, parse_preset_bank, parse_preset_application,
)
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_preview import GainCurve, GainPoint
from test_audio_core_sample_mix_archive import fixture


def test_capture_roundtrip_and_bank():
    b,r=fixture()
    p=capture_preset(b,r,'a','delay',include_fader=True,description='first chain')
    assert p.inserts==r.graph.nodes[0].inserts and p.fader_gain==1
    assert parse_preset(p.encode())==p
    bank=PresetBank((p,replace(p,name='other')))
    assert parse_preset_bank(bank.encode())==bank
    assert bank.find('other').name=='other'
    assert bank.sha256==parse_preset_bank(bank.encode()).sha256


@pytest.mark.parametrize('mode',['append','prepend','replace'])
def test_application_order_and_static_fader(mode):
    b,r=fixture();original=r.encode()
    p=MixPreset('p',8000,1,(GainInsert(.3),),.2)
    bank=PresetBank((p,))
    app=PresetApplication(r.sha256,bank.sha256,(PresetPlacement('a','p',mode,True),PresetPlacement('b','p')))
    assert parse_preset_application(app.encode())==app
    result=apply_presets(b,r,bank,app)
    old=r.graph.nodes[0].inserts
    expected={'append':old+p.inserts,'prepend':p.inserts+old,'replace':p.inserts}[mode]
    assert result.graph.nodes[0].inserts==expected
    assert result.graph.nodes[0].gain==.2
    assert result.graph.nodes[1].inserts==p.inserts
    assert result.graph.nodes[1].gain==r.graph.nodes[1].gain
    assert result.graph.edges==r.graph.edges and result.options==r.options
    assert r.encode()==original


@pytest.mark.parametrize('field',['expected_recipe_sha256','expected_bank_sha256'])
def test_application_digest_guard(field):
    b,r=fixture();p=MixPreset('p',8000,1,())
    bank=PresetBank((p,));app=PresetApplication(r.sha256,bank.sha256,(PresetPlacement('a','p'),))
    with pytest.raises(AudioIntegrityError):
        apply_presets(b,r,bank,replace(app,**{field:'0'*64}))


@pytest.mark.parametrize('rate,channels',[(16000,1),(8000,2)])
def test_no_implicit_clock_conversion(rate,channels):
    b,r=fixture();bank=PresetBank((MixPreset('p',rate,channels,(DelayInsert(5),)),))
    with pytest.raises(SequenceError,match='geometry'):
        apply_presets(b,r,bank,PresetApplication(r.sha256,bank.sha256,(PresetPlacement('a','p'),)))


def test_preset_rejects_project_bindings():
    curve=GainCurve((GainPoint(0,1.),GainPoint(2,.5)))
    for item in (GainInsert(curve=curve),KeyedCompressor('b')):
        with pytest.raises(SequenceError,match='project-bound'):
            MixPreset('p',8000,1,(item,))
    with pytest.raises((SequenceError,AudioContractError)):
        MixPreset('p',8000,1,(StereoBalance(.5),))


def test_automated_fader_requires_explicit_clear():
    b,r=fixture();node=replace(r.graph.nodes[0],curve=GainCurve((GainPoint(0,1.),)))
    r=replace(r,graph=replace(r.graph,nodes=(node,*r.graph.nodes[1:])))
    with pytest.raises(SequenceError,match='automated fader'):
        capture_preset(b,r,'a','p',include_fader=True)
    bank=PresetBank((MixPreset('p',8000,1,(),.3),))
    app=PresetApplication(r.sha256,bank.sha256,(PresetPlacement('a','p',apply_fader=True),))
    with pytest.raises(SequenceError,match='curve clearing'):
        apply_presets(b,r,bank,app)
    result=apply_presets(b,r,bank,replace(app,placements=(replace(app.placements[0],clear_fader_curve=True),)))
    assert result.graph.nodes[0].curve is None and result.graph.nodes[0].gain==.3


def test_replacement_cannot_silently_remove_keyed_insert():
    b,r=fixture();node=replace(r.graph.nodes[0],inserts=(KeyedCompressor('b'),))
    r=replace(r,graph=replace(r.graph,nodes=(node,*r.graph.nodes[1:])))
    bank=PresetBank((MixPreset('p',8000,1,()),))
    app=PresetApplication(r.sha256,bank.sha256,(PresetPlacement('a','p','replace'),))
    with pytest.raises(SequenceError,match='project-bound'):
        apply_presets(b,r,bank,app)


def test_bank_digest_tamper_and_duplicate():
    p=MixPreset('p',8000,1,())
    with pytest.raises(SequenceError,match='duplicate'):
        PresetBank((p,p))
    obj=json.loads(PresetBank((p,)).encode());obj['presets'][0]['preset']['description']='tampered'
    with pytest.raises(AudioIntegrityError):
        parse_preset_bank(json.dumps(obj).encode())


@pytest.mark.parametrize('node,preset,apply_fader',[('unknown','p',False),('a','unknown',False),('a','p',True)])
def test_application_invalid_reference(node,preset,apply_fader):
    b,r=fixture();bank=PresetBank((MixPreset('p',8000,1,()),))
    app=PresetApplication(r.sha256,bank.sha256,(PresetPlacement(node,preset,apply_fader=apply_fader),))
    with pytest.raises(SequenceError):
        apply_presets(b,r,bank,app)


def test_preset_strict_json_and_duplicate_keys():
    p=MixPreset('p',8000,1,())
    obj=json.loads(p.encode());obj['unknown']=True
    with pytest.raises(SequenceError):
        parse_preset(json.dumps(obj).encode())
    with pytest.raises(SequenceError):
        parse_preset(p.encode().replace(b'"name":"p"',b'"name":"p","name":"x"'))
