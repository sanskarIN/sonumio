from dataclasses import replace
import json

import pytest

from sonumio.audio_core.errors import AudioIntegrityError
from sonumio.audio_core.sample_mix_effects import GainInsert
from sonumio.audio_core.sample_mix_preset_edit import BankOperation as Op, BankEdit, parse_bank_edit, edit_bank
from sonumio.audio_core.sample_mix_presets import MixPreset, PresetBank
from sonumio.audio_core.sample_sequence import SequenceError


def banks():
    def preset(name,gain):return MixPreset(name,8000,1,(GainInsert(gain),))
    return PresetBank((preset('a',.1),preset('b',.2))),PresetBank((preset('external',.3),preset('other',.4)))


def test_complete_transaction_with_donor():
    b,d=banks();original=b.encode();a,c=b.presets;x,y=d.presets
    renamed=replace(a,name='renamed')
    ops=(Op('import','new',donor_name=x.name,donor_sha256=x.sha256),
         Op('replace','b',c.sha256,donor_name=y.name,donor_sha256=y.sha256),
         Op('rename','a',a.sha256,new_name='renamed'),
         Op('move','renamed',renamed.sha256,index=2))
    t=BankEdit(b.sha256,ops,d.sha256)
    assert parse_bank_edit(t.encode())==t
    r=edit_bank(b,t,d)
    assert r.bank.presets==(replace(y,name='b'),replace(x,name='new'),renamed)
    assert r.as_dict()['operation_count']==4 and r.as_dict()['changed']
    assert b.encode()==original
    assert edit_bank(b,replace(t,expected_result_sha256=r.bank.sha256),d).bank==r.bank


def test_remove_and_temporary_empty_then_import():
    b,d=banks();a,c=b.presets;x=d.presets[0]
    ops=(Op('remove','a',a.sha256),Op('remove','b',c.sha256),Op('import','new',donor_name=x.name,donor_sha256=x.sha256))
    assert edit_bank(b,BankEdit(b.sha256,ops,d.sha256),d).bank.presets==(replace(x,name='new'),)
    with pytest.raises(SequenceError):
        edit_bank(b,BankEdit(b.sha256,ops[:2]))


@pytest.mark.parametrize('kind',['source','existing','donor-bank','donor-preset','output'])
def test_all_digest_guards(kind):
    b,d=banks();a=b.presets[0];x=d.presets[0]
    op=Op('replace','a',a.sha256,donor_name=x.name,donor_sha256=x.sha256)
    t=BankEdit(b.sha256,(op,),d.sha256)
    if kind=='source':t=replace(t,expected_bank_sha256='0'*64)
    if kind=='existing':t=replace(t,operations=(replace(op,expected_sha256='0'*64),))
    if kind=='donor-bank':t=replace(t,expected_donor_sha256='0'*64)
    if kind=='donor-preset':t=replace(t,operations=(replace(op,donor_sha256='0'*64),))
    if kind=='output':t=replace(t,expected_result_sha256='0'*64)
    with pytest.raises(AudioIntegrityError):
        edit_bank(b,t,d)


def test_later_error_cannot_mutate_source_bank():
    b,d=banks();a,c=b.presets;original=b.encode()
    t=BankEdit(b.sha256,(Op('move','a',a.sha256,index=1),Op('rename','b',c.sha256,new_name='a')))
    with pytest.raises(SequenceError,match='operation 1'):
        edit_bank(b,t)
    assert b.encode()==original


@pytest.mark.parametrize('kwargs',[{'op':'unknown','name':'a'},{'op':'remove','name':'a'},
    {'op':'remove','name':'a','expected_sha256':'0'*64,'index':0},
    {'op':'import','name':'a','donor_name':'x','donor_sha256':'0'*64,'expected_sha256':'0'*64},
    {'op':'rename','name':'a','expected_sha256':'0'*64}])
def test_invalid_operations(kwargs):
    with pytest.raises(SequenceError):
        Op(**kwargs)


def test_import_conflict_and_move_bounds():
    b,d=banks();a=b.presets[0];x=d.presets[0]
    with pytest.raises(SequenceError,match='overwrite'):
        edit_bank(b,BankEdit(b.sha256,(Op('import','a',donor_name=x.name,donor_sha256=x.sha256),),d.sha256),d)
    with pytest.raises(SequenceError,match='index outside'):
        edit_bank(b,BankEdit(b.sha256,(Op('move','a',a.sha256,index=2),)))


def test_parser_rejects_unknown_fields_and_donor_free_guard():
    b,d=banks();a=b.presets[0]
    t=BankEdit(b.sha256,(Op('remove','a',a.sha256),))
    obj=json.loads(t.encode());obj['operations'][0]['extra']=True
    with pytest.raises(SequenceError):
        parse_bank_edit(json.dumps(obj).encode())
    with pytest.raises(SequenceError):
        edit_bank(b,t,d)
    with pytest.raises(SequenceError):
        replace(t,expected_donor_sha256=d.sha256)
