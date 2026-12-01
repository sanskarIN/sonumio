from dataclasses import replace
import numpy as np
import pytest
from sonumio.audio_core.sample_instrument_loopfit import LoopFitRequest,fit_instrument_loop,apply_instrument_loop
from sonumio.audio_core.sample_instrument_model import InstrumentZone
from sonumio.audio_core.errors import AudioIntegrityError,AudioLimitError
from sonumio.audio_core.sample_sequence import SequenceError
from test_audio_core_sample_instrument import fixture


def case(fade=0, noise=False, channels=1):
    rate=8000;n=2000
    x=np.random.default_rng(1).normal(0,.1,n) if noise else .25*np.sin(2*np.pi*np.arange(n)/20)
    if channels==2:x=np.array([x,-x])
    # A4 tuning reference 400 Hz, exactly 20 samples per cycle.
    bank,_,sources,_=fixture(values=x,zones=(InstrumentZone('a','src',0,n,root_note=69),),channels=channels)
    from sonumio.audio_core.sample_instrument_calibration import PitchCalibrationSettings
    request=LoopFitRequest('patch','a',0,1000,200,600+fade,start_radius=3,stop_radius=3,crossfade=fade,comparison_frames=40,
        pitch_settings=PitchCalibrationSettings(reference_a=400),maximum_relative_step=.6)
    return bank,sources,request


@pytest.mark.parametrize('fade',[0,4,8])
@pytest.mark.parametrize('channels',[1,2])
def test_effective_period_accounts_for_crossfade(fade,channels):
    bank,sources,request=case(fade,channels=channels);r=fit_instrument_loop(bank,sources,request)
    assert r.status=='accepted' and r.qualified
    first=r.candidates[0]
    assert first.effective_period==400 and first.cycles==20
    assert first.loop.stop-first.loop.start-fade==400
    assert first.correlation>0.99999 and first.relative_mismatch<1e-6
    updated=apply_instrument_loop(bank,sources,r)
    assert updated.programs[0].zones[0].loop==first.loop
    assert bank.programs[0].zones[0].loop is None


def test_noise_fails_closed():
    bank,sources,request=case(noise=True);r=fit_instrument_loop(bank,sources,request)
    assert r.status=='pitch_uncertain' and not r.candidates
    with pytest.raises(SequenceError):apply_instrument_loop(bank,sources,r)


def test_report_tamper_and_stale_bank_rejected():
    bank,sources,request=case();r=fit_instrument_loop(bank,sources,request)
    with pytest.raises(AudioIntegrityError):apply_instrument_loop(bank,sources,replace(r,qualified=r.qualified+1))
    updated=apply_instrument_loop(bank,sources,r)
    with pytest.raises(AudioIntegrityError):apply_instrument_loop(updated,sources,r)


def test_large_search_rejected_before_processing():
    bank,sources,request=case()
    with pytest.raises(AudioLimitError):fit_instrument_loop(bank,sources,replace(request,start_radius=1000,stop_radius=1000))
