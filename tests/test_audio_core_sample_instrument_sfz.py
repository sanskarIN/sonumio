"""Synthetic SFZ texts and original arrays, no external sound library."""
from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest

from sonumio.audio_core.errors import AudioFormatError, AudioIntegrityError, AudioLimitError
from sonumio.audio_core.sample_instrument_sfz import parse_sfz, sample_token, sfz_key, tokenize_sfz
from sonumio.audio_core.sample_instrument_sfz_import import (BASE_LOSSES, SFZBinding, SFZImportPlan,
    import_sfz, parse_sfz_import)
from sonumio.audio_core.sample_instrument_model import InstrumentNote, InstrumentPart, InstrumentScore, InstrumentRenderOptions
from sonumio.audio_core.sample_instrument_render import PreparedInstrument
from sonumio.audio_core.sample_sequence import SequenceError, TempoMap, TempoPoint
from sonumio.audio_core.sample_sequence_project import SourceIdentity
from test_audio_core_sample_instrument import audio


def setup(raw, *, extras=(), arrays=None):
    doc=parse_sfz(raw)
    arrays=arrays or {name:np.arange(16,dtype=np.float32)/16 for name in doc.samples}
    sources={f'sample-{i}':audio(arrays[name]) for i,name in enumerate(doc.samples)}
    bindings=tuple(SFZBinding(name,SourceIdentity.from_audio(f'sample-{i}',sources[f'sample-{i}']))
        for i,name in enumerate(doc.samples))
    plan=SFZImportPlan(sha256(raw).hexdigest(),'patch',bindings,8000,'linear',(*BASE_LOSSES,*extras))
    return plan,sources


def render(result, notes):
    score=InstrumentScore(TempoMap(4000,(TempoPoint(0,120000),)),24,(InstrumentPart('main','patch'),),notes)
    return PreparedInstrument(result.selection.bank,score,result.selection.sources,InstrumentRenderOptions(8000,1,1)).render()


def test_inheritance_path_comments_and_quoted_values():
    raw=b'''// comment\n<control> default_path="My Samples/"\n<global> lovel=5 hivel=110\n<master> volume=-3\n<group> sample=kit\\kick one.wav key=C#4\n<region> ampeg_attack=0.01 /* inline */ pan=-10\n<region> key=D4\n<group> sample="kit/snare two.wav"\n<region> key=E4\n<master> volume=-6\n<region> sample=hat.wav key=F4\n'''
    doc=parse_sfz(raw)
    assert doc.samples==('My Samples/hat.wav','My Samples/kit/kick one.wav','My Samples/kit/snare two.wav')
    assert doc.regions[0].line==6 and doc.regions[0].values['key']=='C#4'
    assert doc.regions[1].values['key']=='D4' and 'pan' not in doc.regions[1].values
    assert doc.regions[2].values['volume']=='-3'
    assert doc.regions[3].values['volume']=='-6' and doc.regions[3].values['lovel']=='5'
    assert not doc.summary()['external_files_opened']


def test_unicode_bom_sample_paths_are_inert():
    raw='\ufeff<region> sample="स्वर.wav" key=60'.encode()
    doc=parse_sfz(raw);assert doc.samples==('स्वर.wav',)
    plan,sources=setup(raw);result=import_sfz(raw,plan,sources)
    assert result.regions[0].sample_token=='स्वर.wav'
    assert parse_sfz_import(plan.encode())==plan


@pytest.mark.parametrize('raw',[
    b'',b'\xff',b'<region> sample=x.wav\x00',b'key=60 <region> sample=x.wav',
    b'#include "external.sfz"',b'<region> sample=x.wav\n#define $x 1',
    b'<region> sample=$sample',b'<region> sample=x.wav /* unterminated',
    b'<region> sample="x.wav',b'<region> sample="x.wav"bad',b'<region> sample=',
    b'<region> sample=x.wav sample=y.wav',b'<unknown> sample=x.wav',
    b'<global> key=60',b'<region> key=60',b'<region> sample=x.wav <control> default_path=abc/',
    b'<control> default_path=abc <region> sample=x.wav',b'<region> sample=../x.wav',
    b'<region> sample=C:\\x.wav',b'<region> sample=/tmp/x.wav',b'<region> sample=foo//bar.wav',
])
def test_rejects_malformed_or_unsupported_document(raw):
    # Double slash starts a comment; 'foo' itself remains a valid opaque
    # token. A path that explicitly contains // in quotes is rejected.
    if raw==b'<region> sample=foo//bar.wav':
        assert parse_sfz(raw).samples==('foo',)
    else:
        with pytest.raises((AudioFormatError, AudioLimitError, SequenceError)):
            parse_sfz(raw)


@pytest.mark.parametrize('name',['../a','a/../b','a/./b','a//b','/root','C:/x','a/',' a','a /b','http://host/x','*silence','a\x00b','a#b'])
def test_path_tokens_reject_ambiguous_or_implicit_access(name):
    with pytest.raises(SequenceError): sample_token(name)


@pytest.mark.parametrize('name,key',[('C-1',0),('C4',60),('C#4',61),('Db4',61),('B#3',60),('Cb4',59),('G9',127),('127',127)])
def test_note_names(name,key):
    assert sfz_key(name)==key


@pytest.mark.parametrize('name',['H4','C10','C-2','128','-1','C##4','C4.0'])
def test_bad_note_names(name):
    with pytest.raises(SequenceError): sfz_key(name)


def test_conversion_preserves_source_geometry_and_envelope_units():
    raw=b'<region> sample=x.wav key=C4 lovel=0 hivel=100 offset=2 end=13 loop_mode=loop_continuous loop_start=4 loop_end=11 tune=50 transpose=1 volume=-6 pan=-25 ampeg_attack=.001 ampeg_hold=.0005 ampeg_decay=.002 ampeg_sustain=75 ampeg_release=.003'
    plan,sources=setup(raw);result=import_sfz(raw,plan,sources);zone=result.regions[0].zone
    assert (zone.start,zone.stop,zone.root_note,zone.key_low,zone.key_high)==(2,14,60,60,60)
    assert (zone.velocity_low,zone.velocity_high)==(1,100)
    assert (zone.loop.start,zone.loop.stop)==(4,12)
    assert zone.tuning_cents==150 and zone.gain==pytest.approx(10**(-6/20)) and zone.pan==-.25
    assert (zone.envelope.attack,zone.envelope.hold,zone.envelope.decay,zone.envelope.sustain,zone.envelope.release)==(8,4,16,.75,24)
    assert result.selection.bank.assets==plan.identities
    assert not result.summary()['sfz_playback_equivalent']


def test_reverse_render_and_velocity_tracking_disabled():
    raw=b'<region> sample=x.wav key=60 direction=reverse amp_veltrack=0 offset=2 end=5'
    plan,sources=setup(raw);result=import_sfz(raw,plan,sources)
    assert result.selection.bank.programs[0].velocity_exponent==0
    note=InstrumentNote('n','main',0,8,60,10)
    expected=np.r_[np.arange(5,1,-1)/16,np.zeros(20)]
    np.testing.assert_array_equal(render(result,(note,)).audio.samples[0],expected)


def test_round_robin_uses_declared_positions_not_text_order():
    raw=b'<group> key=60 seq_length=2 amp_veltrack=0 <region> sample=b.wav seq_position=2 <region> sample=a.wav seq_position=1'
    plan,sources=setup(raw,extras=('round-robin-counter-approximated',), arrays={'a.wav':np.full(16,.25),'b.wav':np.full(16,.75)})
    result=import_sfz(raw,plan,sources)
    notes=tuple(InstrumentNote(f'n{i}','main',i*5,i*5+3,60,127) for i in range(3))
    audio_out=render(result,notes).audio.samples[0]
    np.testing.assert_array_equal(audio_out[[0,5,10]],[.25,.75,.25])


@pytest.mark.parametrize('raw',[b'<group> key=60 seq_length=2 <region> sample=x.wav seq_position=1',
    b'<group> key=60 seq_length=2 <region> sample=x.wav seq_position=1 <region> sample=x.wav seq_position=1',
    b'<group> seq_length=2 <region> sample=x.wav key=60 seq_position=1 <region> sample=x.wav key=61 seq_position=2'])
def test_incomplete_or_incompatible_round_robin_fails(raw):
    plan,sources=setup(raw,extras=('round-robin-counter-approximated',))
    with pytest.raises(SequenceError,match='every sequence position'):import_sfz(raw,plan,sources)


def test_sustain_loop_choke_and_release_trigger_metadata():
    raw=b'<region> sample=x.wav key=60 loop_mode=loop_sustain loop_start=2 loop_end=10 group=4 off_by=4 <region> sample=x.wav key=60 trigger=release ampeg_release=.002'
    extras=('sustain-loop-exits-at-boundary','exclusive-cutoff-approximated','release-trigger-envelope-release-omitted')
    plan,sources=setup(raw,extras=extras);result=import_sfz(raw,plan,sources)
    a,b=[r.zone for r in result.regions]
    assert a.loop.release_mode=='exit' and a.choke_group=='choke-4'
    assert b.trigger=='release' and b.envelope.release==0


def test_unknown_opcodes_and_approximations_require_exact_acknowledgements():
    raw=b'<control> label_cc1=Filter <region> sample=x.wav key=60 cutoff=4000 loop_mode=one_shot pitch_keytrack=50 amp_veltrack=70'
    plan,sources=setup(raw)
    with pytest.raises(SequenceError,match='unacknowledged.*opcode-cutoff-omitted'):
        import_sfz(raw,plan,sources)
    extras=('control-label_cc1-omitted','opcode-cutoff-omitted','one-shot-note-off-not-preserved',
            'nonstandard-pitch-tracking-omitted','nonstandard-velocity-tracking-omitted')
    accepted=replace(plan,accepted_losses=(*BASE_LOSSES,*extras))
    result=import_sfz(raw,accepted,sources)
    assert set(result.losses)==set(accepted.accepted_losses)
    with pytest.raises(SequenceError,match='unused SFZ'):
        import_sfz(raw,replace(accepted,accepted_losses=(*accepted.accepted_losses,'not-present')),sources)


def test_source_digest_and_binding_guards():
    raw=b'<region> sample=x.wav key=60';plan,sources=setup(raw)
    with pytest.raises(AudioIntegrityError):import_sfz(raw+b' ',plan,sources)
    wrong=audio(np.zeros(16));name=plan.identities[0].name
    with pytest.raises(AudioIntegrityError):import_sfz(raw,plan,{name:wrong})
    with pytest.raises(SequenceError,match='exact declared'):import_sfz(raw,plan,{})
    with pytest.raises(SequenceError,match='exactly the referenced'):
        import_sfz(raw,replace(plan,bindings=(replace(plan.bindings[0],token='other.wav'),)),sources)


def test_two_tokens_can_explicitly_alias_one_verified_source():
    raw=b'<region> sample=a.wav key=60 <region> sample=b.wav key=61';plan,sources=setup(raw)
    ident=plan.identities[0];plan=replace(plan,bindings=(plan.bindings[0],SFZBinding('b.wav',ident)))
    result=import_sfz(raw,plan,{ident.name:sources[ident.name]})
    assert len(result.selection.bank.assets)==1 and len(result.regions)==2


@pytest.mark.parametrize('opcodes',['offset=16','offset=5 end=4','loop_mode=loop_continuous loop_start=0',
    'loop_mode=loop_continuous loop_start=1 loop_end=1','loop_mode=loop_continuous loop_start=1 loop_end=9 direction=reverse',
    'volume=nan','volume=1e9','tune=1200 transpose=1','lokey=70 hikey=60','ampeg_release=-1',
    'trigger=first','direction=sideways','seq_length=0','hivel=0','off_mode=invalid'])
def test_invalid_region_geometry_or_unsupported_critical_semantics(opcodes):
    raw=('<region> sample=x.wav '+opcodes).encode();plan,sources=setup(raw)
    with pytest.raises((SequenceError,AudioLimitError)):import_sfz(raw,plan,sources)


def test_scanner_and_region_budgets(monkeypatch):
    from sonumio.audio_core import sample_instrument_sfz as sfz
    monkeypatch.setattr(sfz,'MAX_SFZ_TOKENS',2)
    with pytest.raises(AudioLimitError):tokenize_sfz(b'<region> sample=x.wav key=60')
    monkeypatch.setattr(sfz,'MAX_SFZ_TOKENS',100)
    monkeypatch.setattr(sfz,'MAX_SFZ_REGIONS',1)
    with pytest.raises(AudioLimitError):parse_sfz(b'<region> sample=x.wav <region> sample=y.wav')
