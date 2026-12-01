"""Bank-only archives and explicit source-preserving library composition."""
from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest

from sonumio.audio_core.errors import AudioFormatError, AudioIntegrityError
from sonumio.audio_core.sample_instrument_library import (BankSelection, MANIFEST, create_bank_library,
    verify_bank_library, read_bank_library, publish_bank_library, select_bank_programs, merge_banks, replace_project_bank)
from sonumio.audio_core.sample_instrument_model import InstrumentBank, InstrumentProgram, InstrumentZone
from sonumio.audio_core.sample_instrument_io import InstrumentProject
from sonumio.audio_core.sample_instrument_render import PreparedInstrument
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_project import SourceIdentity
from test_audio_core_sample_instrument import audio, fixture
from test_audio_core_sample_instrument_bundle import entries, archive_from


def selection(values=None, *, rate=8000):
    b,_,s,_=fixture(values=values,source_rate=rate)
    return BankSelection(b,s)


def merge(base, incoming, *, names=None, assets=None, base_digest=None, incoming_digest=None):
    return merge_banks(base,incoming,program_names={'patch':'new'} if names is None else names,
        asset_names={'src':'new-src'} if assets is None else assets,expected_base_sha256=base_digest or base.digest,
        expected_incoming_sha256=incoming_digest or incoming.digest)


def test_library_archive_is_deterministic_and_score_independent(tmp_path):
    s=selection();data=create_bank_library(s)
    assert data==create_bank_library(s)
    result=verify_bank_library(data,expected_sha256=sha256(data).hexdigest())
    assert result.selection.bank==s.bank
    assert result.selection.digest==s.digest
    assert result.summary()['score_included'] is False
    np.testing.assert_array_equal(result.selection.sources['src'].samples,s.sources['src'].samples)
    with pytest.raises(TypeError): result.selection.sources['x']=s.sources['src']
    p=tmp_path/'bank.zip';publish_bank_library(p,s)
    assert read_bank_library(p).archive_sha256==result.archive_sha256
    with pytest.raises((OSError,SequenceError)): publish_bank_library(p,s)
    assert p.read_bytes()==data


@pytest.mark.parametrize('mutation',['tamper','extra','short','missing','trailing','preamble'])
def test_invalid_bank_archive(mutation):
    data=create_bank_library(selection());rows=entries(data)
    if mutation=='tamper':
        name,payload=rows[1];data=archive_from([rows[0],(name,bytes([payload[0]^1])+payload[1:])])
    elif mutation=='extra': data=archive_from(rows+[('surprise',b'x')])
    elif mutation=='short': data=archive_from([rows[0],(rows[1][0],rows[1][1][:-1])])
    elif mutation=='missing': data=archive_from(rows[:1])
    elif mutation=='trailing': data+=b'xyz'
    else: data=b'xyz'+data
    with pytest.raises((AudioFormatError,AudioIntegrityError,SequenceError)): verify_bank_library(data)


def test_wrong_digest_no_publication(tmp_path):
    dest=tmp_path/'bad.zip'
    with pytest.raises(AudioIntegrityError): publish_bank_library(dest,selection(),expected_sha256='a'*64)
    assert not dest.exists()


def test_exact_dedup_and_program_remap_preserve_playback():
    base=selection();incoming=selection();result=merge(base,incoming)
    assert result.asset_map==(('src','src'),) and result.deduplicated==1
    assert len(result.selection.bank.assets)==1
    _,score,_,options=fixture()
    p=InstrumentProject(base.bank,score,options)
    changed=replace_project_bank(p,result.selection,part_programs={'main':'new'},expected_project_sha256=p.sha256,
                                 expected_bank_sha256=result.selection.digest)
    expected=PreparedInstrument(p.bank,p.score,base.sources,options).render().audio.samples
    actual=PreparedInstrument(changed.bank,changed.score,result.selection.sources,options).render().audio.samples
    np.testing.assert_array_equal(actual,expected)


def test_same_pcm_at_different_clocks_not_deduplicated():
    base=selection();incoming=selection(rate=16000);result=merge(base,incoming)
    assert len(result.selection.bank.assets)==2 and result.deduplicated==0
    assert result.selection.bank.programs[1].zones[0].source=='new-src'


def test_program_selection_prunes_unused_pcm_and_keeps_order():
    base=selection();r=merge(base,selection(np.ones(16)))
    chosen=select_bank_programs(r.selection,('new',))
    assert [p.name for p in chosen.bank.programs]==['new']
    assert set(chosen.sources)=={'new-src'}
    np.testing.assert_array_equal(chosen.sources['new-src'].samples,np.ones((1,16)))


@pytest.mark.parametrize('names,assets',[({'patch':'patch'},{'src':'new'}),({'bad':'new'},{'src':'new'}),({'patch':'new'},{}),({'patch':'new'},{'src':'new','extra':'x'})])
def test_invalid_merge_mapping(names,assets):
    with pytest.raises(SequenceError): merge(selection(),selection(),names=names,assets=assets)


def test_different_pcm_collision_rejected_even_when_digest_exists_elsewhere():
    base=merge(selection(),selection(np.ones(16))).selection
    with pytest.raises(AudioIntegrityError): merge(base,selection(),names={'patch':'another'},assets={'src':'new-src'})


@pytest.mark.parametrize('which',['base','incoming'])
def test_stale_merge_guard(which):
    kwargs={which+'_digest':'f'*64}
    with pytest.raises(AudioIntegrityError): merge(selection(),selection(),**kwargs)


def test_rebinding_requires_explicit_all_parts_and_valid_mapping():
    bank,score,sources,options=fixture();p=InstrumentProject(bank,score,options);s=BankSelection(bank,sources)
    for mapping in ({},{'main':'unknown'},{'main':'patch','other':'patch'}):
        with pytest.raises(SequenceError): replace_project_bank(p,s,part_programs=mapping,
            expected_project_sha256=p.sha256,expected_bank_sha256=s.digest)


def test_rebinding_stale_digest_is_rejected():
    bank,score,sources,options=fixture();p=InstrumentProject(bank,score,options);s=BankSelection(bank,sources)
    with pytest.raises(AudioIntegrityError): replace_project_bank(p,s,part_programs={'main':'patch'},
        expected_project_sha256='a'*64,expected_bank_sha256=s.digest)
