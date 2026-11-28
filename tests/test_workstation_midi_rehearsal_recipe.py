"""Atomic composition of expressive MIDI, original click and cue overlays."""
from hashlib import sha256
import json
import pytest
from sonumio.midi_workstation.midi_rehearsal_recipe import (
    RehearsalRecipe,rehearse_midi,encode_rehearsal_recipe,decode_rehearsal_recipe,
)
from sonumio.midi_workstation.midi_cues import CueEdit,CueEditPlan
from sonumio.midi_workstation.midi_arpeggio import ArpeggioOptions
from sonumio.midi_workstation.midi_click_track import ClickTrackOptions
from sonumio.midi_workstation.smf import encode_smf,parse_smf
from sonumio.midi_workstation.contracts import MidiFormatError,MidiIntegrityError,MidiWorkstationError
from test_workstation_midi_arpeggio import chords


def sample():return chords()


def staged(source,*,cues=True,arp=True,click=True):
    cp=CueEditPlan(source.sha256,(
        CueEdit('insert',0,1,tick=240,kind='marker',label='Section A'),
    )) if cues else None
    a=ArpeggioOptions(track=1,channel=0) if arp else None
    c=ClickTrackOptions() if click else None
    return RehearsalRecipe(source.sha256,cp,a,c)


def test_all_three_stages_compose_without_mutating_source():
    source=sample()
    before=encode_smf(source.midi)
    recipe=staged(source)
    result=rehearse_midi(source,recipe)
    assert result.receipt['final_tracks']==4
    assert [x['stage'] for x in result.receipt['stages']]==['cues','arpeggio','click']
    assert source.midi==parse_smf(before).midi
    assert result.receipt['source_sha256']==source.sha256
    assert parse_smf(result.encoded).midi==result.midi
    assert result.receipt['output_sha256']==sha256(result.encoded).hexdigest()


def test_single_cue_stage_does_not_add_tracks():
    source=sample();recipe=staged(source,arp=False,click=False)
    result=rehearse_midi(source,recipe)
    assert result.receipt['final_tracks']==2
    assert result.receipt['stages'][0]['stage']=='cues'


def test_single_arpeggio_stage_adds_independent_track():
    source=sample();recipe=staged(source,cues=False,click=False)
    result=rehearse_midi(source,recipe)
    assert result.receipt['final_tracks']==3
    assert result.midi.tracks[:2]==source.midi.tracks


def test_single_click_stage_adds_independent_track():
    source=sample();recipe=staged(source,cues=False,arp=False)
    result=rehearse_midi(source,recipe)
    assert result.receipt['final_tracks']==3
    assert result.midi.tracks[:2]==source.midi.tracks


def test_cue_followed_by_click_preserves_noncue_performance():
    source=sample();recipe=staged(source,arp=False)
    result=rehearse_midi(source,recipe)
    assert result.midi.tracks[1]==source.midi.tracks[1]
    assert result.receipt['final_tracks']==3


def test_two_original_tracks_remain_unchanged_with_cue_and_arp():
    source=sample();recipe=staged(source,click=False)
    result=rehearse_midi(source,recipe)
    assert result.midi.tracks[1]==source.midi.tracks[1]
    assert result.midi.tracks[2].name=='Sonumio original arpeggio'


def test_replay_is_deterministic_and_recipe_canonical():
    source=sample();recipe=staged(source)
    encoded=encode_rehearsal_recipe(recipe)
    assert decode_rehearsal_recipe(encoded)==recipe
    assert recipe.sha256==sha256(encoded).hexdigest()
    for _ in range(10):
        assert rehearse_midi(source,recipe).encoded==rehearse_midi(source,recipe).encoded


def test_modified_recipe_is_noncanonical():
    source=sample()
    with pytest.raises(MidiFormatError,match='canonical'):
        decode_rehearsal_recipe(encode_rehearsal_recipe(staged(source))+b' ')


def test_no_stage_recipe_rejected():
    source=sample()
    with pytest.raises(MidiWorkstationError,match='enabled'):
        RehearsalRecipe(source.sha256)


def test_source_digest_stale_raises_before_any_output():
    source=sample()
    recipe=RehearsalRecipe('0'*64,click=ClickTrackOptions())
    with pytest.raises(MidiIntegrityError,match='stale'):
        rehearse_midi(source,recipe)


def test_cue_plan_must_reference_same_base_source():
    source=sample()
    cue=CueEditPlan('0'*64,(CueEdit('insert',0,1,tick=100,kind='marker',label='A'),))
    with pytest.raises(MidiIntegrityError,match='different source'):
        RehearsalRecipe(source.sha256,cues=cue)


def test_final_digest_pin_detects_unexpected_audio_revision():
    source=sample()
    recipe=RehearsalRecipe(source.sha256,click=ClickTrackOptions(),
                           expected_output_sha256='0'*64)
    with pytest.raises(MidiIntegrityError,match='expected SHA256'):
        rehearse_midi(source,recipe)


def test_late_stage_error_never_modifies_source():
    source=sample();raw=encode_smf(source.midi)
    recipe=RehearsalRecipe(source.sha256,
        CueEditPlan(source.sha256,(CueEdit('insert',0,1,tick=240,kind='marker',label='A'),)),
        ArpeggioOptions(track=1,channel=0),
        ClickTrackOptions(maximum_notes=1))
    with pytest.raises(MidiWorkstationError):
        rehearse_midi(source,recipe)
    assert encode_smf(source.midi)==raw


def test_arpeggio_failure_prevents_successful_later_click():
    source=sample();recipe=RehearsalRecipe(source.sha256,
        arpeggio=ArpeggioOptions(track=1,channel=0,output_channel=0),
        click=ClickTrackOptions())
    with pytest.raises(MidiWorkstationError,match='used by original'):
        rehearse_midi(source,recipe)


def test_unknown_nested_recipe_field_rejected():
    source=sample()
    raw=json.loads(encode_rehearsal_recipe(staged(source)))
    raw['click']['dangerous_extra_field']='execute'
    with pytest.raises(MidiFormatError,match='fields'):
        decode_rehearsal_recipe(json.dumps(raw,sort_keys=True,separators=(',',':')).encode())


def test_unknown_root_protocol_rejected():
    source=sample()
    raw=json.loads(encode_rehearsal_recipe(staged(source)))
    raw['protocol']='unsafe'
    with pytest.raises(MidiFormatError,match='Unsupported'):
        decode_rehearsal_recipe(json.dumps(raw,sort_keys=True,separators=(',',':')).encode())


def test_array_instead_of_stage_object_rejected():
    source=sample()
    raw=json.loads(encode_rehearsal_recipe(staged(source)))
    raw['click']=[]
    with pytest.raises(MidiFormatError):
        decode_rehearsal_recipe(json.dumps(raw,sort_keys=True,separators=(',',':')).encode())


def test_stage_provenance_chain_is_complete():
    source=sample();receipt=rehearse_midi(source,staged(source)).receipt
    entries=receipt['stages']
    assert len(entries)==3
    assert entries[0]['source_sha256']==source.sha256
    assert entries[-1]['output_sha256']==receipt['output_sha256']
    assert entries[0]['output_sha256']==entries[1]['source_sha256']
    assert entries[1]['output_sha256']==entries[2]['source_sha256']


def test_no_implicit_external_file_or_hardware_use():
    source=sample()
    receipt=rehearse_midi(source,staged(source)).receipt
    assert receipt['hardware_midi_output'] is False
    assert receipt['model_inference'] is False
    assert receipt['partial_results_published'] is False
