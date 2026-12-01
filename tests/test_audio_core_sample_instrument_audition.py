"""Independent numerical oracles for the bank audition matrix."""
from dataclasses import replace
from hashlib import sha256
import json

import numpy as np
import pytest

from sonumio.audio_core.errors import AudioIntegrityError, AudioLimitError
from sonumio.audio_core.sample_instrument_audition import (
    AuditionPlan, ProbeGrid, ProbeLimits, inspect_audition, parse_audition_plan, prepare_audition,
)
from sonumio.audio_core.sample_instrument_library import BankSelection
from sonumio.audio_core.sample_instrument_model import InstrumentZone, InstrumentProgram, SampleLoop, VoiceEnvelope
from sonumio.audio_core.sample_sequence import SequenceError
from test_audio_core_sample_instrument import fixture


def bank(**kwargs):
    b, _, sources, _ = fixture(**kwargs)
    return BankSelection(b, sources)


def plan(b, **kwargs):
    options = dict(grids=(ProbeGrid('patch', (60,), (127,)),), sample_rate=8000,
                   channels=1, master_gain=1., ppq=4000, gate_ticks=8, rest_ticks=16, final_check_ticks=4)
    options.update(kwargs)
    return AuditionPlan(b.digest, **options)


def run(b, **kwargs):
    return inspect_audition(prepare_audition(b, plan(b, **kwargs)))


def test_known_pcm_phases_and_hash():
    b = bank()
    p = plan(b)
    prepared = prepare_audition(b, p)
    assert prepared.summary()['isolated_regions']
    assert parse_audition_plan(p.encode()) == p
    report = inspect_audition(prepared)
    probe = report.probes[0]
    expected = np.r_[np.arange(8) / 16, np.zeros(16)].astype('<f4')
    assert probe.full.frames == 24
    assert probe.held.frames == 8
    assert probe.release.frames == 16
    assert probe.final.frames == 4
    assert probe.full.peak == 7/16
    assert probe.full.rms == pytest.approx(np.sqrt(np.mean(expected.astype(float)**2)))
    assert probe.held.channel_dc == pytest.approx((np.mean(expected[:8]),))
    assert probe.first_active_frame == 1 and probe.last_active_frame == 7
    assert probe.full.active_frames == 7 and probe.release.active_frames == 0
    assert probe.maximum_adjacent_step == 7/16
    h = sha256(b'sonumio-audition-frame-major-f32-v1\0' + (8000).to_bytes(4,'little') + b'\x01\x00' + (24).to_bytes(8,'little'))
    h.update(expected.tobytes())
    assert probe.pcm_sha256 == h.hexdigest()
    assert report.passed and report.digest == sha256(report.encode()).hexdigest()
    assert report.summary()['probes'] is None
    assert report.summary(include_probes=True)['probes'][0]['passed']


def test_round_robin_repeats_are_observed_not_reset():
    zones = (InstrumentZone('b','src',8,16,alternate_group='round'),
             InstrumentZone('a','src',0,8,alternate_group='round'))
    b = bank(zones=zones)
    result = run(b, grids=(ProbeGrid('patch',(60,),(127,),4),))
    assert [p.zones for p in result.probes] == [('a',),('b',),('a',),('b',)]
    assert result.groups[0].distinct_pcm == 2
    assert result.groups[0].observed_attack_zones == ('a','b')
    assert result.probes[0].pcm_sha256 == result.probes[2].pcm_sha256
    assert result.probes[1].pcm_sha256 == result.probes[3].pcm_sha256


def test_key_and_velocity_order_and_mapped_holes():
    b = bank(zones=(InstrumentZone('limited','src',0,16,key_low=60,key_high=60,velocity_low=80),))
    result = run(b, grids=(ProbeGrid('patch',(59,60),(30,100)),))
    assert [(p.trial.key,p.trial.velocity) for p in result.probes] == [(59,30),(59,100),(60,30),(60,100)]
    assert [p.unmapped for p in result.probes] == [True,True,True,False]
    assert result.summary()['findings'] == {'unmapped':3,'minimum-peak':3}
    assert not result.passed
    permitted = run(b, grids=(ProbeGrid('patch',(59,),(100,)),),
                    limits=ProbeLimits(require_mapped=False,minimum_peak=0))
    assert permitted.passed and permitted.probes[0].full.peak == 0


def test_release_trigger_and_release_phase_are_measured():
    zones = (InstrumentZone('attack','src',0,8),InstrumentZone('release','src',8,16,trigger='release'))
    b = bank(zones=zones)
    probe = run(b).probes[0]
    assert probe.zones == ('attack',) and probe.release_zones == ('release',)
    assert probe.release.peak == 15/16 and probe.final.peak == 0
    assert probe.last_active_frame == 15


def test_spill_is_rejected_before_render(monkeypatch):
    b = bank(zones=(InstrumentZone('a','src',0,16,loop=SampleLoop(0,8),envelope=VoiceEnvelope(release=30)),),tail=30)
    p = plan(b, grids=(ProbeGrid('patch',(60,),(100,),2),))
    from sonumio.audio_core import sample_instrument_audition as module
    monkeypatch.setattr(module.PreparedInstrument,'iter_blocks',lambda *args,**kwargs:pytest.fail('rendered before isolation check'))
    with pytest.raises(SequenceError,match='voice extends|isolated region'):
        prepare_audition(b,p)


def test_stereo_exact_metrics_and_clipping():
    b = bank(values=np.vstack((np.ones(16)*1.5,np.ones(16)*-.5)),channels=2)
    p = run(b,channels=2,limits=ProbeLimits(maximum_peak=1,maximum_dc=.2,maximum_step=1)).probes[0]
    assert p.held.peak == 1.5 and p.held.overrange_samples == 8
    assert p.held.channel_dc == (1.5,-.5)
    assert p.findings == ('maximum-peak','maximum-dc','maximum-adjacent-step')


def test_delayed_activity_and_tail_threshold():
    zone = InstrumentZone('a','src',0,16,loop=SampleLoop(0,16),envelope=VoiceEnvelope(attack=4,release=16))
    b = bank(values=np.ones(16)*.5,zones=(zone,),tail=16)
    probe = run(b,limits=ProbeLimits(maximum_onset_frames=0,maximum_tail_peak=.01)).probes[0]
    assert probe.first_active_frame == 1
    assert probe.final.peak == .125
    assert probe.findings == ('maximum-final-peak','maximum-onset')


def test_large_trial_matches_render_oracle_across_analysis_boundary():
    values = np.sin(np.arange(9000,dtype=np.float64)*.011).astype(np.float32)
    b = bank(values=values,length=10000)
    p = plan(b,gate_ticks=8500,rest_ticks=1000,final_check_ticks=100)
    prep = prepare_audition(b,p)
    row = inspect_audition(prep).probes[0]
    direct = prep.prepared.render(block_frames=137).audio.samples[0].astype(np.float64)
    assert row.full.rms == pytest.approx(np.sqrt(np.mean(direct**2)),abs=1e-12)
    assert row.maximum_adjacent_step == pytest.approx(np.max(np.abs(np.diff(direct))))
    assert row.full.channel_dc == pytest.approx((np.mean(direct),),abs=1e-12)


def test_combined_work_budget_rejects_before_render(monkeypatch):
    b=bank();p=plan(b)
    from sonumio.audio_core import sample_instrument_audition as module
    monkeypatch.setattr(module,'MAX_AUDITION_WORK',1)
    with pytest.raises(AudioLimitError,match='work budget'):prepare_audition(b,p)


def test_stale_bank_and_unknown_program():
    b=bank();p=plan(b)
    with pytest.raises(AudioIntegrityError):prepare_audition(b,replace(p,bank_sha256='0'*64))
    with pytest.raises(SequenceError,match='unknown'):prepare_audition(b,replace(p,grids=(ProbeGrid('missing',(60,),(127,)),)))


@pytest.mark.parametrize('changes',[{'keys':(60,60)},{'keys':(61,60)},{'keys':(True,)},
    {'velocities':(0,)},{'velocities':()},{'repetitions':0},{'repetitions':33}])
def test_grid_validation(changes):
    data={'program':'patch','keys':(60,),'velocities':(100,)};data.update(changes)
    with pytest.raises(SequenceError):ProbeGrid(**data)


@pytest.mark.parametrize('changes',[{'rest_ticks':0},{'final_check_ticks':17},{'gate_ticks':0},
    {'channels':True},{'sample_rate':7999},{'milli_bpm':400001},{'master_gain':float('nan')}])
def test_plan_validation(changes):
    with pytest.raises((SequenceError,ValueError)):plan(bank(),**changes)


@pytest.mark.parametrize('change',[{'unknown':0},{'format':'other'},{'limits':{'require_mapped':1}},
    {'grids':[{'program':'patch','keys':[60],'velocities':[127],'unknown':True}]}])
def test_strict_plan_json(change):
    data=json.loads(plan(bank()).encode());data.update(change)
    with pytest.raises(SequenceError):parse_audition_plan(json.dumps(data).encode())


def test_grid_count_and_duration_limits():
    b=bank()
    with pytest.raises(AudioLimitError):ProbeGrid('patch',tuple(range(128)),tuple(range(1,128)))
    with pytest.raises(AudioLimitError):plan(b,gate_ticks=8000*21)
    with pytest.raises(AudioLimitError):plan(b,grids=(ProbeGrid('patch',tuple(range(128)),(127,)),),gate_ticks=8000)


def test_fractional_sample_clock_and_contiguous_trial_regions():
    b=bank()
    prepared=prepare_audition(b,plan(b,sample_rate=11025,ppq=960,gate_ticks=3,rest_ticks=4,final_check_ticks=1,
        grids=(ProbeGrid('patch',(60,61),(100,),2),)))
    assert prepared.trials[0].start==0
    assert all(a.stop==b.start for a,b in zip(prepared.trials,prepared.trials[1:]))
    assert prepared.trials[-1].stop==prepared.prepared.compiled.frames
    assert inspect_audition(prepared).passed


def test_cli_editable_audition_and_explicit_gate(tmp_path, capsys):
    from sonumio.audio_core.sample_instrument_cli import main
    from sonumio.audio_core.sample_instrument_library import publish_bank_library
    from sonumio.audio_core.sample_instrument_bundle import read_instrument_bundle
    b=bank(); library=tmp_path/'bank.zip'; checked=publish_bank_library(library,b)
    recipe=tmp_path/'plan.json'; p=plan(b); recipe.write_bytes(p.encode())
    def cli(*args, code=0):
        assert main([str(a) for a in args])==code
        result=capsys.readouterr()
        assert not result.err
        return json.loads(result.out)
    pre=cli('bank-audition-preflight',library,recipe,'--trials','--expected-sha256',checked.archive_sha256)
    assert pre['trials'][0]['note_off']==8
    report=cli('bank-audition',library,recipe,'--probes')
    assert report['probes'][0]['full']['peak']==7/16
    output=tmp_path/'audition.zip'
    created=cli('bank-audition-project',library,recipe,'--output',output,'--require-pass')
    assert created['published'] and created['report_sha256']==report['report_sha256']
    bundle=read_instrument_bundle(output)
    assert bundle.project.sha256==pre['project_sha256']
    np.testing.assert_array_equal(bundle.prepare().render().audio.samples[0],np.r_[np.arange(8)/16,np.zeros(16)])
    recipe.write_bytes(replace(p,limits=ProbeLimits(minimum_peak=.9)).encode())
    failure=cli('bank-audition',library,recipe,code=1)
    assert failure['findings']=={'minimum-peak':1}
    unchanged=output.read_bytes()
    refused=cli('bank-audition-project',library,recipe,'--output',output,'--require-pass','--overwrite',code=1)
    assert not refused['published'] and output.read_bytes()==unchanged
    alternative=tmp_path/'failed-probe.zip'
    created=cli('bank-audition-project',library,recipe,'--output',alternative)
    assert created['published'] and not created['audition']['passed']


def test_cli_refuses_overwriting_bank_even_without_gate(tmp_path,capsys):
    from sonumio.audio_core.sample_instrument_cli import main
    from sonumio.audio_core.sample_instrument_library import publish_bank_library
    b=bank(); library=tmp_path/'bank.zip'; publish_bank_library(library,b)
    recipe=tmp_path/'plan.json'; recipe.write_bytes(plan(b).encode())
    initial=library.read_bytes()
    assert main(['bank-audition-project',str(library),str(recipe),'--output',str(library),'--overwrite'])==2
    result=capsys.readouterr()
    assert result.err and not result.out and library.read_bytes()==initial
