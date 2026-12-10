"""Independent mathematical controls for synthetic Welch tail-window study."""
import math
import numpy as np
import pytest
from research.stereo_tail_sensitivity import band_magnitudes, study, stationary_bias_panel


def test_constant_stereo_parseval_windowed_rms_is_unity():
    frame = np.ones((2,1024),dtype=np.float32)
    bands = band_magnitudes(frame,include_tail=False)['bins']
    assert sum(b['reference_rms']**2 for b in bands) == pytest.approx(1.,rel=1e-12)
    assert all(b['mono_retention']==pytest.approx(1.,abs=1e-9)
               for b in bands if b['reference_rms']>1e-12)


def test_exact_inversion_has_zero_direct_mid_energy():
    rng=np.random.default_rng(21)
    left=rng.normal(0,.1,4096)
    pcm=np.stack((left,-left))
    data=band_magnitudes(pcm,include_tail=True)
    assert all(b['mono_retention']==pytest.approx(0.,abs=1e-12)
               for b in data['bins'] if b['reference_rms']>1e-9)


def test_last_sample_is_not_lost_in_opt_in_window():
    pcm=np.zeros((2,4096),dtype=np.float32)
    pcm[0,-1]=1.;pcm[1,-1]=-1.
    old=band_magnitudes(pcm,include_tail=False)
    new=band_magnitudes(pcm,include_tail=True)
    assert old['windows']==7 and new['windows']==8
    assert new['maximum_band_reference_rms'] > 100 * old['maximum_band_reference_rms']


@pytest.mark.parametrize('frames', [1,2,255,256,1023,1024,1025,1536,2048])
def test_window_counts_are_bounded_for_short_and_exact_sources(frames):
    pcm=np.zeros((2,frames),dtype=np.float32)
    base=band_magnitudes(pcm,include_tail=False)
    enhanced=band_magnitudes(pcm,include_tail=True)
    assert enhanced['windows'] in (base['windows'],base['windows']+1)
    assert enhanced['windows']>=1


@pytest.mark.parametrize('bad',[np.nan,np.inf,-np.inf])
def test_nonfinite_sources_rejected(bad):
    pcm=np.zeros((2,1024),dtype=np.float32)
    pcm[0,1]=bad
    with pytest.raises(ValueError):
        band_magnitudes(pcm,include_tail=True)


def test_bounded_duration_rejected():
    pcm=np.zeros((2,240001),dtype=np.float32)
    with pytest.raises(ValueError):
        band_magnitudes(pcm,include_tail=True)


def test_synthetic_report_is_deterministic_finite_and_explicitly_nonperceptual():
    first=study()
    second=study()
    assert first==second
    assert len(first['cases'])==11
    assert first['real_audio_or_certified_quality'] is False
    assert all(math.isfinite(c['padded_to_baseline_rms_ratio']) for c in first['cases'])
    for case in first['cases'][:4]:
        assert .9<case['padded_to_baseline_rms_ratio']<1.1


def test_padded_welch_band_power_matches_independent_scipy_oracle():
    scipy = pytest.importorskip('scipy.signal')
    rng=np.random.default_rng(890)
    pcm=rng.normal(0,.18,(2,8192)).astype(np.float32)
    sonumio_style=band_magnitudes(pcm,include_tail=True)['bins']
    # Extend to the end of the extra FFT window; SciPy's ordinary complete
    # Welch windows then reproduce this explicitly requested tail treatment.
    extended=np.pad(pcm,((0,0),(0,512)))
    freq,l=scipy.welch(extended[0].astype(np.float64),fs=48000,
                        window='hann',nperseg=1024,noverlap=512,
                        detrend=False,scaling='density')
    _,r=scipy.welch(extended[1].astype(np.float64),fs=48000,
                    window='hann',nperseg=1024,noverlap=512,
                    detrend=False,scaling='density')
    df=freq[1]-freq[0]
    for band in sonumio_style:
        low,high=band['range_hz']
        mask=(freq>=low) & ((freq<=high) if high==24000 else (freq<high))
        reference_power=float(np.sum((l[mask]+r[mask])*.5)*df)
        assert band['reference_rms']**2 == pytest.approx(reference_power,
                                                        rel=1e-10,abs=1e-13)


def test_stationary_bias_panel_is_deterministic_and_finite():
    first=stationary_bias_panel()
    second=stationary_bias_panel()
    assert first==second
    assert first['seed_count']==32
    assert len(first['rms_ratios'])==32
    assert all(math.isfinite(x) and .9<x<1.1 for x in first['rms_ratios'])
    assert first['auditory_or_real_media_evaluation'] is False
    assert first['ratio_min']<=first['ratio_mean']<=first['ratio_max']
