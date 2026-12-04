"""Independent time-domain RMS oracle across supported stereo FFT geometries.

Integrating all of Sonumio's one-sided spectral bands should recover the
average periodic-Hann-windowed mean square of each PCM channel. The test
intentionally computes the reference directly from PCM, not Sonumio's FFT.
"""
from __future__ import annotations

import numpy as np
import pytest

from sonumio.audio_core.stereo_band_spectrum import StereoBandAccumulator, StereoBandPlan
from sonumio.audio_core.streaming import FramePacket


def _signal(frames, mode):
    x=np.arange(frames,dtype=np.float64)
    left=.22*np.sin(2*np.pi*721*x/48000)+.18*np.cos(2*np.pi*4087*x/48000)
    if mode=='same':
        right=left.copy()
    else:
        right=np.roll(left,7)
        right[:7]=0
        right+=.12*np.sin(2*np.pi*11039*x/48000)
    return np.stack((left,right)).astype(np.float32)


def _time_domain_psd_reference(audio, fft, hop, pad_tail):
    total=audio.shape[1]
    if total<fft:
        starts=[0]
    else:
        starts=list(range(0,total-fft+1,hop))
        if pad_tail and starts[-1]+hop<total:
            starts.append(starts[-1]+hop)
    taper=np.hanning(fft+1)[:-1]
    norm=float(np.dot(taper,taper))
    average=np.zeros(2,dtype=np.float64)
    for start in starts:
        piece=np.zeros((2,fft),dtype=np.float64)
        valid=max(0,min(fft,total-start))
        piece[:,:valid]=audio[:,start:start+valid]
        average+=np.sum((piece*taper[None,:])**2,axis=1)/norm
    return average/len(starts),len(starts)


@pytest.mark.parametrize('fft',[256,512,1024,2048,4096,8192])
@pytest.mark.parametrize('hop_fraction',[1,2,4])
@pytest.mark.parametrize('include_tail',[False,True])
@pytest.mark.parametrize('mode',['same','delayed'])
def test_integrated_fft_bandpowers_match_direct_hann_pcm(
    fft,hop_fraction,include_tail,mode):
    hop=fft//hop_fraction
    frames=2*fft+37
    audio=_signal(frames,mode)
    plan=StereoBandPlan(fft_frames=fft,hop_frames=hop,
                        include_partial_tail=include_tail)
    acc=StereoBandAccumulator(48000,2,plan=plan,expected_frames=frames)
    for start in range(0,frames,271):
        acc.update(FramePacket(48000,start,audio[:,start:start+271]))
    report=acc.finish()
    reference,windows=_time_domain_psd_reference(audio,fft,hop,include_tail)
    assert report.windows==windows==plan.window_count(frames)
    output=np.array([sum(b.left_rms**2 for b in report.bands),
                     sum(b.right_rms**2 for b in report.bands)])
    assert output==pytest.approx(reference,rel=1e-10,abs=5e-13)
    if include_tail:
        assert report.omitted_tail_frames == 0
    else:
        assert report.omitted_tail_frames >= 0
