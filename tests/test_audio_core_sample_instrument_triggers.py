"""Physical release triggers and scoped exclusive-group fades."""
from dataclasses import replace
import numpy as np
import pytest

from sonumio.audio_core.sample_instrument_authoring import SampleCapture, MultisamplePlan, author_multisample, coverage_matrices
from sonumio.audio_core.sample_instrument_io import encode_bank, parse_bank
from sonumio.audio_core.sample_instrument_model import InstrumentNote, InstrumentPart, InstrumentZone, SampleLoop, VoiceEnvelope, PerformanceLane, PerformancePoint
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_preview import FrameRegion
from test_audio_core_sample_instrument import prepared, fixture


def test_release_trigger_is_finite_and_follows_effective_pedal_release():
    z=(InstrumentZone('attack','src',0,8,loop=SampleLoop(0,8)),InstrumentZone('release','src',8,12,trigger='release'))
    p=prepared(values=[.25]*8+[.5]*4,zones=z,controls=(PerformanceLane('main','sustain',(PerformancePoint(0,1),PerformancePoint(12,0))),))
    assert [(v.zone.trigger,v.start,v.stop) for v in p.compiled.voices]==[('attack',0,12),('release',12,16)]
    np.testing.assert_array_equal(p.render().audio.samples[0],np.r_[[.25]*12,[.5]*4,np.zeros(8)])


def test_release_selection_order_and_independence():
    zones=(InstrumentZone('attack','src',0,2,alternate_group='g'),InstrumentZone('ra','src',2,4,alternate_group='g',trigger='release'),InstrumentZone('rb','src',4,6,alternate_group='g',trigger='release'))
    notes=(InstrumentNote('a','main',0,12,60,127),InstrumentNote('b','main',2,6,60,127),InstrumentNote('skip','main',3,5,60,127,chance_per_mille=0))
    p=prepared(zones=zones,notes=notes)
    assert [(v.note,v.zone.name) for v in p.compiled.voices if v.zone.trigger=='release']==[('b','ra'),('a','rb')]


def test_release_requires_explicit_tail_and_attack_coverage():
    z=InstrumentZone('release','src',0,16,trigger='release')
    with pytest.raises(SequenceError,match='matching sample zone'):
        prepared(zones=(z,))
    attack=replace(z,name='attack',trigger='attack')
    with pytest.raises(SequenceError,match='score tail'):
        prepared(zones=(z,attack),length=12)
    p=prepared(zones=(z,attack),length=12,tail=12)
    assert p.compiled.voices[-1].stop==24


@pytest.mark.parametrize('changes',[{'trigger':'unknown'},{'trigger':'release','loop':SampleLoop(0,16)}, {'trigger':'release','envelope':VoiceEnvelope(release=1)}, {'choke_fade':1}, {'choke_group':'g','choke_fade':-1}])
def test_invalid_trigger_contracts(changes):
    with pytest.raises(SequenceError): InstrumentZone('z','src',0,16,**changes)


@pytest.mark.parametrize('fade',[0,1,3,8])
def test_choke_fade_independent_scalar_oracle(fade):
    zone=InstrumentZone('hat','src',0,16,loop=SampleLoop(0,16),choke_group='hat',choke_fade=fade)
    notes=(InstrumentNote('a','main',0,14,60,127),InstrumentNote('b','main',4,10,60,127))
    p=prepared(values=np.ones(16),zones=(zone,),notes=notes)
    expected=np.zeros(24)
    for i in range(14):
        expected[i]+=1 if i<4 else (max(0,1-(i-4)/fade) if fade else 0)
    expected[4:10]+=1
    assert p.compiled.voices[0].stop==min(14,4+fade)
    np.testing.assert_array_equal(p.render().audio.samples[0],expected.astype(np.float32))
    assert p.compiled.voice_frames==min(14,4+fade)+6


def test_simultaneous_layering_and_part_scope():
    zone=InstrumentZone('hat','src',0,16,loop=SampleLoop(0,16),choke_group='hat')
    notes=(InstrumentNote('a','main',0,8,60,127),InstrumentNote('b','main',0,8,60,127),InstrumentNote('other','other',3,7,60,127))
    p=prepared(values=np.ones(16),zones=(zone,),notes=notes,parts=(InstrumentPart('main','patch'),InstrumentPart('other','patch')))
    assert all(v.choke_start is None for v in p.compiled.voices)
    np.testing.assert_array_equal(p.render().audio.samples[0,:8],[2,2,2,3,3,3,3,2])


def test_release_trigger_can_choke_group_and_curve_hold():
    z=InstrumentZone('attack','src',0,8,loop=SampleLoop(0,8),choke_group='g',choke_fade=2,envelope=VoiceEnvelope(release=8))
    r=InstrumentZone('release','src',8,12,trigger='release',choke_group='g')
    p=prepared(values=[1]*8+[.5]*4,zones=(z,r))
    np.testing.assert_array_equal(p.render().audio.samples[0,8:12],[1.5,.9375,.5,.5])


def test_sinc_choke_does_not_change_pre_choke_waveform():
    from sonumio.audio_core.sample_instrument_expression import NoteCurve, NoteCurvePoint
    zone=InstrumentZone('a','src',0,64,loop=SampleLoop(0,64),choke_group='g',choke_fade=5,interpolation='sinc16')
    note=InstrumentNote('a','main',0,64,60,127,curves=(NoteCurve('pitch_cents',(NoteCurvePoint(0,0),NoteCurvePoint(1000,1200))),))
    second=InstrumentNote('b','main',25,40,60,127)
    x=np.random.default_rng(1).uniform(-.5,.5,64)
    original=prepared(values=x,zones=(zone,),notes=(note,),length=80)
    p=prepared(values=x,zones=(zone,),notes=(note,second),length=80)
    np.testing.assert_array_equal(p.render().audio.samples[:,:25],original.render().audio.samples[:,:25])
    np.testing.assert_array_equal(p.render(FrameRegion(20,50),block_frames=3).audio.samples,p.render().audio.samples[:,20:50])


def test_capture_authoring_and_coverage_distinguish_triggers():
    captures=(SampleCapture('a','src',60,100,0,4),SampleCapture('r','src',60,100,4,8,trigger='release'))
    program=author_multisample(MultisamplePlan('patch',captures))
    assert {z.trigger for z in program.zones}=={'attack','release'}
    assert all(z.alternate_group is None for z in program.zones)
    for trigger in ('attack','release'):
        matches,layers=coverage_matrices(program,trigger=trigger)
        assert np.all(matches==1) and np.all(layers==1)
    bank,_,_,_=fixture(program=program)
    assert parse_bank(encode_bank(bank))==bank
