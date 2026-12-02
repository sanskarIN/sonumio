"""Independent SciPy Welch spectral oracle; SciPy is not a runtime dependency."""
from __future__ import annotations
import math
import numpy as np
import pytest
from sonumio.audio_core.stereo_band_spectrum import StereoBandAccumulator, StereoBandPlan
from sonumio.audio_core.streaming import FramePacket

scipy=pytest.importorskip('scipy.signal')


def synthetic(kind,frames=8192):
    n=np.arange(frames,dtype=np.float64)
    x=.4*np.sin(2*np.pi*937*n/48000)+.25*np.sin(2*np.pi*5017*n/48000)
    if kind=='same':y=x.copy()
    elif kind=='inverse':y=-x
    elif kind=='gain':y=x*.17
    elif kind=='independent':y=np.random.default_rng(100).normal(0,.2,frames)
    elif kind=='delayed':y=np.concatenate((np.zeros(7),x[:-7]))
    else:raise ValueError(kind)
    return np.stack((x,y)).astype(np.float32)


def measure(pcm):
    m=StereoBandAccumulator(48000,2,expected_frames=pcm.shape[1])
    for i in range(0,pcm.shape[1],137):
        m.update(FramePacket(48000,i,pcm[:,i:i+137]))
    return m.finish()


def reference_bands(pcm,plan):
    x,y=pcm.astype(np.float64)
    n,hop=plan.fft_frames,plan.hop_frames
    window=np.hanning(n+1)[:-1]
    common={'fs':48000,'window':window,'nperseg':n,'noverlap':n-hop,
            'nfft':n,'detrend':False,'scaling':'density',
            'return_onesided':True,'average':'mean'}
    freqs,ll=scipy.welch(x,**common)
    _,rr=scipy.welch(y,**common)
    _,xy=scipy.csd(x,y,**common)
    _,mm=scipy.welch((x+y)*.5,**common)
    _,ss=scipy.welch((x-y)*.5,**common)
    df=freqs[1]-freqs[0]
    return [(float(sum(ll[(freqs>=lo)&(freqs < hi if hi<24000 else freqs<=hi)])*df),
             float(sum(rr[(freqs>=lo)&(freqs < hi if hi<24000 else freqs<=hi)])*df),
             float(sum(mm[(freqs>=lo)&(freqs < hi if hi<24000 else freqs<=hi)])*df),
             float(sum(ss[(freqs>=lo)&(freqs < hi if hi<24000 else freqs<=hi)])*df),
             complex(sum(xy[(freqs>=lo)&(freqs < hi if hi<24000 else freqs<=hi)])*df))
            for lo,hi in zip(plan.edges_hz,plan.edges_hz[1:])]


@pytest.mark.parametrize('kind',['same','inverse','gain','independent','delayed'])
def test_scipy_welch_and_csd_per_band_power(kind):
    data=synthetic(kind)
    result=measure(data)
    for band,(ll,rr,mm,ss,xy) in zip(result.bands,reference_bands(data,result.plan)):
        assert band.left_rms**2==pytest.approx(ll,abs=1e-13,rel=1e-10)
        assert band.right_rms**2==pytest.approx(rr,abs=1e-13,rel=1e-10)
        assert band.mono_rms**2==pytest.approx(mm,abs=1e-13,rel=1e-10)
        assert band.side_rms**2==pytest.approx(ss,abs=1e-13,rel=1e-10)
        assert band.cross_power_real==pytest.approx(xy.real,abs=1e-13,rel=1e-10)
        assert band.cross_power_imag==pytest.approx(xy.imag,abs=1e-13,rel=1e-10)


def test_low_frequency_cancellation_is_not_hidden_by_high_frequencies():
    n=np.arange(16384,dtype=np.float64)
    low=.42*np.sin(2*np.pi*234*n/48000)
    high=.42*np.sin(2*np.pi*4025*n/48000)
    pcm=np.stack((low+high,-low+high)).astype(np.float32)
    result=measure(pcm)
    bass=result.bands[1]   # 125..500 Hz
    upper=result.bands[3]  # 2..6 kHz
    assert bass.reference_rms > .1
    assert bass.mono_retention < .02
    assert upper.reference_rms > .1
    assert upper.mono_retention > .99


def test_cross_coherence_for_identical_channels_is_unity():
    result=measure(synthetic('same'))
    assert any(b.reference_rms>.01 for b in result.bands)
    assert all(b.coherence_magnitude_squared==pytest.approx(1,abs=1e-10)
               for b in result.bands if b.reference_rms>.01)
