"""Independent SciPy Welch/CSD oracle for the optional zero-padded tail.

The test maps an opt-in partial window to an explicitly zero-extended
signal, so SciPy's complete-window processing can verify Sonumio's output.
SciPy is a test oracle only, not a production dependency.
"""
from __future__ import annotations

import numpy as np
import pytest

scipy = pytest.importorskip('scipy.signal')

from sonumio.audio_core.stereo_band_spectrum import (
    StereoBandAccumulator, StereoBandPlan,
)
from sonumio.audio_core.streaming import FramePacket


def _signals(frames, mode):
    i=np.arange(frames,dtype=np.float64)
    left=.27*np.sin(2*np.pi*733*i/48000)+.09*np.cos(2*np.pi*5791*i/48000)
    if mode=='same':
        right=left.copy()
    elif mode=='inverse':
        right=-left
    elif mode=='delay':
        right=np.zeros_like(left)
        right[5:]=left[:-5]
    elif mode=='independent':
        right=np.random.default_rng(8502).normal(0,.14,frames)
    else:
        raise ValueError(mode)
    return np.stack((left,right)).astype(np.float32)


def _scipy_bands(pcm,plan):
    n,hop=plan.fft_frames,plan.hop_frames
    frames=pcm.shape[1]
    if frames < n:
        padded=np.pad(pcm,((0,0),(0,n-frames)))
    else:
        completed=1+(frames-n)//hop
        next_start=completed*hop
        pad_end=(next_start+n if plan.include_partial_tail and next_start<frames
                 else frames)
        padded=np.pad(pcm,((0,0),(0,pad_end-frames)))
    options=dict(fs=48000,window=np.hanning(n+1)[:-1],nperseg=n,
                 noverlap=n-hop,nfft=n,detrend=False,scaling='density',
                 return_onesided=True,average='mean')
    left=padded[0].astype(np.float64)
    right=padded[1].astype(np.float64)
    frequencies,ll=scipy.welch(left,**options)
    _,rr=scipy.welch(right,**options)
    _,lr=scipy.csd(left,right,**options)
    _,mid=scipy.welch((left+right)/2,**options)
    _,side=scipy.welch((left-right)/2,**options)
    bandwidth=48000/n
    sums=[]
    for low,high in zip(plan.edges_hz,plan.edges_hz[1:]):
        a=np.ceil(low/bandwidth).astype(int)
        b=np.ceil(high/bandwidth).astype(int) if high!=24000 else n//2+1
        sums.append((float(np.sum(ll[a:b])*bandwidth),
                     float(np.sum(rr[a:b])*bandwidth),
                     float(np.sum(mid[a:b])*bandwidth),
                     float(np.sum(side[a:b])*bandwidth),
                     complex(np.sum(lr[a:b])*bandwidth)))
    return sums


@pytest.mark.parametrize('fft',[256,512,1024,2048,4096])
@pytest.mark.parametrize('hop_ratio',[1,2])
@pytest.mark.parametrize('include_tail',[False,True])
@pytest.mark.parametrize('mode',['same','inverse','delay','independent'])
def test_scipy_welch_cross_spectrum_matches_product_in_each_band(
    fft,hop_ratio,include_tail,mode):
    hop=fft//hop_ratio
    pcm=_signals(2*fft+37,mode)
    plan=StereoBandPlan(fft_frames=fft,hop_frames=hop,
                        include_partial_tail=include_tail)
    analyzer=StereoBandAccumulator(48000,2,plan=plan,
                                   expected_frames=pcm.shape[1])
    for i in range(0,pcm.shape[1],191):
        analyzer.update(FramePacket(48000,i,pcm[:,i:i+191]))
    product=analyzer.finish()
    reference=_scipy_bands(pcm,plan)
    assert len(reference)==len(product.bands)
    for band,(left,right,mid,side,cross) in zip(product.bands,reference):
        assert band.left_rms**2==pytest.approx(left,rel=1e-9,abs=1e-12)
        assert band.right_rms**2==pytest.approx(right,rel=1e-9,abs=1e-12)
        assert band.mono_rms**2==pytest.approx(mid,rel=1e-9,abs=1e-12)
        assert band.side_rms**2==pytest.approx(side,rel=1e-9,abs=1e-12)
        assert band.cross_power_real==pytest.approx(cross.real,rel=1e-9,abs=1e-12)
        assert band.cross_power_imag==pytest.approx(cross.imag,rel=1e-9,abs=1e-12)
