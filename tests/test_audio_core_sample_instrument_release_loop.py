from dataclasses import replace
import numpy as np
import pytest
from sonumio.audio_core.sample_instrument_model import SampleLoop,InstrumentZone,VoiceEnvelope,InstrumentNote,PerformanceLane,PerformancePoint
from sonumio.audio_core.sample_instrument_io import parse_instrument_project
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_preview import FrameRegion
from test_audio_core_sample_instrument import prepared
from test_audio_core_sample_instrument_bundle import project_fixture

@pytest.mark.parametrize('mode',['nearest','linear','sinc16','sinc32'])
@pytest.mark.parametrize('off,exit_distance',[(3,8),(8,8),(9,12),(12,12),(13,16)])
def test_release_exit_exact_integer_path_and_source_exhaustion(mode,off,exit_distance):
    zone=InstrumentZone('a','src',0,16,loop=SampleLoop(4,8,release_mode='exit'),envelope=VoiceEnvelope(release=30),interpolation=mode)
    note=InstrumentNote('note','main',0,off,60,127)
    p=prepared(zones=(zone,),notes=(note,),length=60)
    v=p.compiled.voices[0];assert v.loop_exit_distance==exit_distance
    assert v.stop==exit_distance+8
    expected=[]
    for i in range(60):
        if i>=v.stop:expected.append(0);continue
        index=i if i<8 else (4+(i-8)%4 if i<exit_distance else 8+i-exit_distance)
        env=1 if i<off else 1-(i-off)/30
        expected.append(index/16*env)
    np.testing.assert_allclose(p.render(block_frames=3).audio.samples[0],expected,atol=1e-7)
    np.testing.assert_array_equal(p.render(FrameRegion(2,23),block_frames=5).audio.samples,p.render().audio.samples[:,2:23])


def test_pedal_exit_uses_actual_release():
    zone=InstrumentZone('a','src',0,16,loop=SampleLoop(4,8,release_mode='exit'),envelope=VoiceEnvelope(release=30))
    lane=PerformanceLane('main','sustain',(PerformancePoint(0,1),PerformancePoint(15,0)))
    p=prepared(zones=(zone,),controls=(lane,),length=60)
    v=p.compiled.voices[0];assert v.release_start==15 and v.loop_exit_distance==16


@pytest.mark.parametrize('mode',['linear','sinc16'])
def test_fractional_bend_region_consistent(mode):
    zone=InstrumentZone('a','src',0,16,loop=SampleLoop(4,9,release_mode='exit'),envelope=VoiceEnvelope(release=16),interpolation=mode)
    note=InstrumentNote('note','main',0,13,67,127)
    lane=PerformanceLane('main','bend',(PerformancePoint(4,.25),PerformancePoint(14,-.5)))
    p=prepared(zones=(zone,),notes=(note,),controls=(lane,),length=60)
    full=p.render(block_frames=1).audio.samples
    np.testing.assert_array_equal(p.render(block_frames=17).audio.samples,full)
    np.testing.assert_array_equal(p.render(FrameRegion(7,30),block_frames=3).audio.samples,full[:,7:30])


def test_contract_roundtrip_and_unsupported_modes():
    z=InstrumentZone('a','src',0,16,loop=SampleLoop(4,8,release_mode='exit'))
    p,_=project_fixture(zones=(z,));assert parse_instrument_project(p.encode())==p
    with pytest.raises(SequenceError):SampleLoop(0,8,'pingpong',release_mode='exit')
    with pytest.raises(SequenceError):SampleLoop(0,8,crossfade=2,release_mode='exit')
