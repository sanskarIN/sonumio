"""Independent periodicity, level, and guarded correction tests."""
from dataclasses import replace
import math
import numpy as np
import pytest

from sonumio.audio_core.errors import AudioIntegrityError, AudioLimitError
from sonumio.audio_core.sample_instrument_calibration import (PitchCalibrationSettings, CalibrationRequest,
    estimate_sample_pitch, inspect_zone_level, calibrate_bank, apply_calibration, _normalized_correlation)
from sonumio.audio_core.sample_instrument_model import InstrumentZone, SampleLoop
from sonumio.audio_core.sample_sequence import SequenceError
from test_audio_core_sample_instrument import audio, fixture


def tone(cents,rate=24000,key=69,frames=8192):
    frequency=440*2**((key-69)/12+cents/1200)
    return .7*np.sin(2*np.pi*frequency*np.arange(frames)/rate)


@pytest.mark.parametrize('cents',[-120,-50,0,37,130])
@pytest.mark.parametrize('rate',[8000,24000,48000])
def test_reference_calibration_with_fractional_period(cents,rate):
    x=tone(cents,rate)+.15
    r=estimate_sample_pitch(audio(x,rate),0,len(x),69)
    assert r.status=='accepted' and r.correlation>.97
    assert r.suggested_tuning_cents==pytest.approx(-cents,abs=1.5)


def test_normalized_correlation_matches_overlap_scalar_oracle():
    x=np.random.default_rng(4).normal(size=(2,37));actual=_normalized_correlation(x,16)
    expected=[np.sum(x[:,:37-l]*x[:,l:])/math.sqrt(np.sum(x[:,:37-l]**2)*np.sum(x[:,l:]**2)) for l in range(17)]
    np.testing.assert_allclose(actual,expected,rtol=1e-13,atol=1e-13)


def test_antiphase_stereo_does_not_cancel_pitch_estimate():
    x=tone(80);r=estimate_sample_pitch(audio([x,-x],24000),0,len(x),69)
    assert r.suggested_tuning_cents==pytest.approx(-80,abs=.3)


@pytest.mark.parametrize('kind,expected',[('silence','quiet'),('dc','quiet'),('short','insufficient_cycles'),('noise','weak_periodicity')])
def test_uncertain_calibration_not_recommended(kind,expected):
    if kind=='silence': x=np.zeros(8192)
    elif kind=='dc': x=np.full(8192,.25)
    elif kind=='short': x=tone(0,frames=80)
    else: x=np.random.default_rng(8).normal(0,.2,8192)
    r=estimate_sample_pitch(audio(x,24000),0,len(x),69)
    assert r.status==expected and r.suggested_tuning_cents is None


def test_multiple_periodicity_peaks_are_rejected():
    # A pure third harmonic can have several equally periodic candidates
    # in a broad reference interval. Don't guess the fundamental.
    x=tone(1200*math.log2(3),frames=8192)
    r=estimate_sample_pitch(audio(x,24000),0,len(x),69,PitchCalibrationSettings(search_cents=600))
    assert r.status!='accepted'


def test_zone_level_and_forward_seam_metrics():
    x=audio([[0,.5,1.5,-.5,0],[0,-.5,-1.5,.5,0]])
    z=InstrumentZone('a','src',1,5,loop=SampleLoop(1,4))
    r=inspect_zone_level(x,'patch',z)
    assert r.peak==1.5 and r.overrange_samples==2
    assert r.rms==pytest.approx(np.sqrt(np.mean(x.samples[:,1:5]**2)))
    assert r.dc==pytest.approx(tuple(x.samples[:,1:5].mean(axis=1)))
    assert r.stereo_correlation==pytest.approx(-1)
    assert r.loop_jump==1 and r.loop_slope_jump==3
    ping=inspect_zone_level(x,'patch',replace(z,loop=SampleLoop(1,4,'pingpong')))
    assert ping.loop_jump==0 and ping.loop_slope_jump==4


def calibration_fixture(cents=35):
    x=tone(cents);z=InstrumentZone('a','src',0,len(x),root_note=69)
    b,_,s,_=fixture(x,zones=(z,),source_rate=24000)
    return b,s,CalibrationRequest('patch','a',0,len(x))


def test_recomputed_correction_changes_metadata_not_samples():
    b,s,q=calibration_fixture();r=calibrate_bank(b,s,(q,))
    after=apply_calibration(b,s,r,selected=(('patch','a'),))
    assert after.assets==b.assets
    assert after.programs[0].zones[0].tuning_cents==pytest.approx(-35,abs=.3)
    with pytest.raises(AudioIntegrityError): apply_calibration(after,s,r,selected=(('patch','a'),))
    again=calibrate_bank(after,s,(q,))
    assert apply_calibration(after,s,again,selected=(('patch','a'),))==after


def test_forged_report_is_rejected():
    b,s,q=calibration_fixture();r=calibrate_bank(b,s,(q,))
    row=replace(r.rows[0],pitch=replace(r.rows[0].pitch,suggested_tuning_cents=0.))
    with pytest.raises(AudioIntegrityError): apply_calibration(b,s,replace(r,rows=(row,)),selected=(('patch','a'),))


def test_maximum_correction_and_uncertainty_guard():
    b,s,q=calibration_fixture(120);r=calibrate_bank(b,s,(q,))
    with pytest.raises(SequenceError): apply_calibration(b,s,r,selected=(('patch','a'),))
    assert apply_calibration(b,s,r,selected=(('patch','a'),),maximum_correction=150).programs[0].zones[0].tuning_cents< -100


def test_request_geometry_and_duplicates():
    b,s,q=calibration_fixture()
    with pytest.raises(SequenceError): calibrate_bank(b,s,(q,q))
    with pytest.raises(SequenceError): calibrate_bank(b,s,(replace(q,stop=q.stop+1),))
    with pytest.raises(AudioLimitError): calibrate_bank(b,s,(q,),PitchCalibrationSettings(maximum_frames=256))
