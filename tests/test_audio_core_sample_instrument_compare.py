"""Compare authored data, scheduled voices and actual render samples independently."""
from dataclasses import replace
import json

import numpy as np
import pytest

from sonumio.audio_core.errors import AudioIntegrityError, AudioLimitError
from sonumio.audio_core.sample_instrument_compare import (ComparisonPlan, PartPair, compare_instrument_audio,
    compare_instrument_manifests, compare_instrument_schedules, parse_comparison_plan, preflight_comparison)
from sonumio.audio_core.sample_instrument_model import InstrumentNote, InstrumentPart, PerformanceLane, PerformancePoint
from sonumio.audio_core.sample_sequence import SequenceError, TempoMap, TempoPoint
from sonumio.audio_core.sample_sequence_preview import FrameRegion
from test_audio_core_sample_instrument_merge import setup, change_note, modify


def plan(before,after,*,a=(0,24),b=(0,24),pairs=()):
    return ComparisonPlan(before.project.sha256,after.project.sha256,FrameRegion(*a),FrameRegion(*b),pairs)


def test_exact_identical_source_and_manifest():
    base=setup();p=plan(base,base,pairs=(PartPair('track','main','main'),))
    result=compare_instrument_audio(base,base,p)
    assert not result.manifest.summary()['changed'] and not result.schedule.voices
    assert all(s.samples_equal for s in result.streams)
    channel=result.streams[0].channels[0]
    assert channel.equal_frames==24 and channel.delta_rms==0 and channel.peak_delta_frame==0
    assert channel.cosine_similarity==pytest.approx(1.)
    assert parse_comparison_plan(p.encode())==p


def test_changed_source_pcm_has_no_schedule_change():
    before=setup();after=setup(values=np.arange(16,dtype=np.float32)/32)
    result=compare_instrument_audio(before,after,plan(before,after),block_frames=3)
    assert result.manifest.summary()['entity_counts']['asset']['modified']==1
    assert not result.schedule.voices
    a=before.prepare().render().audio.samples[0].astype(np.float64)
    b=after.prepare().render().audio.samples[0].astype(np.float64)
    delta=b-a;channel=result.streams[0].channels[0]
    assert channel.delta_rms==pytest.approx(np.sqrt(np.mean(delta**2)))
    assert channel.peak_delta==np.max(np.abs(delta))
    assert channel.peak_delta_frame==int(np.argmax(np.abs(delta)))
    assert channel.delta_dc_mean==pytest.approx(np.mean(delta))
    assert channel.differing_frames==np.count_nonzero(delta)


def test_key_note_and_compiled_pitch_changes_are_separate():
    base=setup();changed=change_note(base,key=72)
    result=compare_instrument_audio(base,changed,plan(base,changed))
    manifest=result.manifest.summary(detail_limit=32)
    assert manifest['entity_counts']=={'note':{'added':0,'removed':0,'modified':1}}
    assert manifest['entities'][0]['fields'][0]['field']=='key'
    schedule=result.schedule.summary(detail_limit=32)
    assert schedule['voice_counts']['voice']['modified']==1
    assert 'pitch_segments' in {f['field'] for f in schedule['entities'][0]['fields']}
    assert not result.streams[0].samples_equal


def test_explicit_offset_aligns_moved_note_without_automatic_alignment():
    base=setup();after=change_note(base,start_tick=4,stop_tick=12)
    p=plan(base,after,a=(0,20),b=(4,24),pairs=(PartPair('same','main','main'),))
    result=compare_instrument_audio(base,after,p,block_frames=3)
    assert all(s.samples_equal for s in result.streams)
    assert result.manifest.score_changed and result.schedule.voices
    assert not result.summary()['automatic_alignment']
    assert result.summary()['alignment']=={'before':{'start':0,'stop':20},'after':{'start':4,'stop':24}}


def test_explicit_part_pair_for_renamed_track_and_silent_sides():
    before=setup();s=before.project.score
    after=modify(before,score=replace(s,parts=(InstrumentPart('renamed','patch'),),
        notes=(replace(s.notes[0],part='renamed'),)))
    pairs=(PartPair('renamed','main','renamed'),PartPair('added',None,'renamed'),PartPair('removed','main',None))
    result=compare_instrument_audio(before,after,plan(before,after,pairs=pairs),block_frames=5)
    streams={s.node:s for s in result.streams}
    assert streams[None].samples_equal and streams['renamed'].samples_equal
    assert not streams['added'].samples_equal and not streams['removed'].samples_equal
    add,remove=streams['added'].channels[0],streams['removed'].channels[0]
    assert add.before_rms==0 and remove.after_rms==0
    assert add.delta_dc_mean==-remove.delta_dc_mean and add.delta_rms==remove.delta_rms


def test_master_gain_and_pre_master_parts():
    before=setup(channels=2);after=modify(before,options=replace(before.project.options,master_gain=.5))
    p=plan(before,after,pairs=(PartPair('track','main','main'),))
    result=compare_instrument_audio(before,after,p)
    assert not result.streams[0].samples_equal and result.streams[1].samples_equal
    assert result.manifest.summary()['settings_changed']==['options.master_gain']
    assert result.streams[0].channels[1].before_rms==pytest.approx(result.streams[0].channels[0].before_rms)


def test_manifest_order_and_control_changes():
    base=setup(notes=(InstrumentNote('a','main',0,8,60),InstrumentNote('b','main',8,12,62)))
    score=base.project.score
    after=modify(base,score=replace(score,notes=score.notes[::-1],controls=(PerformanceLane('main','expression',(PerformancePoint(0,.5),)),)))
    result=compare_instrument_manifests(base.project,after.project).summary(detail_limit=50)
    assert 'note' in result['order_changed'] and result['entity_counts']['control']['added']==1
    assert 'note' not in result['entity_counts']
    schedule=compare_instrument_schedules(base.prepare().compiled,after.prepare().compiled)
    assert schedule.controls and not schedule.voices


def test_fixed_packet_reduction_independent_of_renderer_blocks():
    before=setup(length=10000,values=np.sin(np.arange(8000)*.027),notes=(InstrumentNote('long','main',0,8000,60),))
    after=change_note(before,key=61)
    p=plan(before,after,a=(0,10000),b=(0,10000))
    a=compare_instrument_audio(before,after,p,block_frames=997)
    b=compare_instrument_audio(before,after,p,block_frames=123)
    assert a.streams==b.streams


def test_preflight_rejects_invalid_alignment_and_stale_project():
    before=setup();after=setup(rate=16000,source_rate=8000)
    with pytest.raises(SequenceError,match='identical sample rate'):preflight_comparison(before,after,plan(before,after))
    with pytest.raises(SequenceError,match='equal frame counts'):plan(before,before,a=(0,2),b=(0,3))
    with pytest.raises(SequenceError,match='exceeds score'):preflight_comparison(before,before,plan(before,before,a=(0,25),b=(0,25)))
    with pytest.raises(SequenceError,match='retained'):preflight_comparison(before,before,plan(before,before,pairs=(PartPair('x','missing',None),)))
    with pytest.raises(AudioIntegrityError):preflight_comparison(before,before,replace(plan(before,before),before_sha256='0'*64))


def test_combined_work_budget_before_streaming(monkeypatch):
    from sonumio.audio_core import sample_instrument_compare as module
    before=setup();p=plan(before,before)
    monkeypatch.setattr(module,'MAX_COMPARE_WORK',1)
    monkeypatch.setattr(module.PreparedInstrument,'iter_blocks',lambda *a,**k:pytest.fail('render before preflight'))
    with pytest.raises(AudioLimitError):compare_instrument_audio(before,before,p)


def test_detail_cap_preserves_complete_counts():
    before=setup();after=change_note(before,key=61,velocity=90)
    after=modify(after,options=replace(after.project.options,master_gain=.4))
    summary=compare_instrument_manifests(before.project,after.project).summary(detail_limit=1)
    assert summary['details_truncated'] and summary['entity_counts']['note']['modified']==1
    assert len(summary['settings'])==1 and not summary['entities']


@pytest.mark.parametrize('change',[{'pairs':[{'name':'master','before':'main','after':'main'}]},
    {'pairs':[{'name':'x','before':None,'after':None}]},{'before_region':{'start':0,'stop':0}},
    {'unexpected':True},{'pairs':[{'name':'x','before':'main','after':'main'}]*2}])
def test_strict_plan_fields(change):
    base=setup();raw=json.loads(plan(base,base).encode());raw.update(change)
    with pytest.raises(SequenceError):parse_comparison_plan(json.dumps(raw).encode())
