"""Independent oracles for note-local expression and continuous pitch."""
from dataclasses import replace
import numpy as np
import pytest

from sonumio.audio_core.sample_instrument_expression import NoteCurve, NoteCurvePoint, compile_note_curve
from sonumio.audio_core.sample_instrument_model import InstrumentNote, InstrumentZone, InstrumentProgram, PerformanceLane, PerformancePoint, SampleLoop, VoiceEnvelope
from sonumio.audio_core.sample_instrument_render import voice_distances
from sonumio.audio_core.sample_instrument_io import encode_score, parse_score
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_preview import FrameRegion
from test_audio_core_sample_instrument import prepared, fixture


def curve(kind, points, interpolation="linear"):
    return NoteCurve(kind, tuple(NoteCurvePoint(*point) for point in points), interpolation)


@pytest.mark.parametrize('mode', ['step','linear'])
def test_pitch_curve_matches_independent_samplewise_sum(mode):
    note = InstrumentNote('note','main',4,84,60,127,curves=(curve('pitch_cents',[(0,-1200),(250,0),(1000,1200)],mode),))
    zone=InstrumentZone('a','src',0,64,loop=SampleLoop(0,64))
    program=InstrumentProgram('patch',(zone,),velocity_exponent=0,bend_range_cents=1200)
    p=prepared(values=np.ones(64),program=program,notes=(note,),length=100,
               controls=(PerformanceLane('main','bend',(PerformancePoint(44,.5),)),))
    frames=np.arange(4,84)
    cents=np.interp(frames,[4,24,84],[-1200,0,1200]) if mode=='linear' else np.where(frames<24,-1200,0)
    expected=np.r_[0,np.cumsum(2**((cents+np.where(frames>=44,600,0))/1200))[:-1]]
    np.testing.assert_allclose(voice_distances(p.compiled.voices[0],4,84),expected,atol=2e-12,rtol=1e-13)


def test_curve_collision_and_release_hold():
    compiled=compile_note_curve(curve('gain',[(0,.1),(1,.2),(1000,.7)]),10,11)
    assert compiled.frames==(10,11)
    np.testing.assert_array_equal(compiled.sample(10,15),[.2,.7,.7,.7,.7])
    note=InstrumentNote('note','main',0,8,60,127,curves=(curve('gain',[(0,0),(1000,.5)]),))
    z=InstrumentZone('a','src',0,16,loop=SampleLoop(0,16),envelope=VoiceEnvelope(release=2))
    p=prepared(values=np.ones(16),zones=(z,),notes=(note,),controls=(PerformanceLane('main','sustain',(PerformancePoint(0,1),PerformancePoint(12,0))),))
    np.testing.assert_array_equal(p.render().audio.samples[0,:15],np.r_[np.arange(8)/16,[.5]*5,.25,0])


@pytest.mark.parametrize('block',[1,7,32,77])
@pytest.mark.parametrize('interpolation',['linear','sinc16'])
def test_polyphonic_expression_regional_invariance(block,interpolation):
    values=np.random.default_rng(9).uniform(-.6,.6,64).astype(np.float32)
    zone=InstrumentZone('a','src',0,64,loop=SampleLoop(3,60,crossfade=5),interpolation=interpolation)
    curves=(curve('pitch_cents',[(0,-500),(700,300),(1000,-400)]),curve('pan',[(0,-1),(1000,1)]),curve('gain',[(0,.5),(1000,1.2)]))
    notes=(InstrumentNote('a','main',0,140,60,127,curves=curves),InstrumentNote('b','main',51,190,64,100,curves=curves))
    p=prepared(values=values,zones=(zone,),notes=notes,channels=2,length=200)
    ref=p.render(block_frames=200).audio.samples
    np.testing.assert_array_equal(p.render(block_frames=block).audio.samples,ref)
    np.testing.assert_array_equal(p.render(FrameRegion(37,161),block_frames=block).audio.samples,ref[:,37:161])


def test_mono_rejects_note_pan_and_stereo_balance():
    note=InstrumentNote('note','main',0,8,60,127,curves=(curve('pan',[(0,-1),(1000,1)]),))
    with pytest.raises(SequenceError,match='mono output'):
        prepared(notes=(note,))
    p=prepared(values=[[.5]*16,[.5]*16],notes=(note,),channels=2)
    expected=np.array([np.minimum(1,2-np.arange(8)/4),np.minimum(1,np.arange(8)/4)])*.5
    np.testing.assert_array_equal(p.render().audio.samples[:,:8],expected)


def test_score_roundtrip_and_normalized_curve_follows_note_edit():
    note=InstrumentNote('note','main',0,8,60,127,curves=(curve('gain',[(500,.4)]),))
    _,score,_,_=fixture(notes=(note,))
    assert parse_score(encode_score(score))==score
    stretched=replace(note,start_tick=2,stop_tick=22)
    p=prepared(values=np.ones(32),notes=(stretched,))
    assert p.compiled.voices[0].curves.gain.frames==(2,12)


@pytest.mark.parametrize('kind,points,mode', [('gain',[(0,-.1)],'linear'),('pan',[(0,2)],'linear'),('gain',[(0,.5),(0,1)],'linear'),('bad',[(0,0)],'linear'),('gain',[(0,1)],'cubic')])
def test_invalid_curves(kind,points,mode):
    with pytest.raises(SequenceError): curve(kind,points,mode)
