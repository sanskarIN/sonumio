"""DC/Nyquist, silence and one-sided PSD edge-bin conservation tests.

The Hann taper leaks DC/Nyquist into adjacent bins. Integrating all bands,
not asserting energy in one bin, is the correct numerical invariant.
"""
from __future__ import annotations

import math
import numpy as np
import pytest

from sonumio.audio_core.streaming import FramePacket
from sonumio.audio_core.stereo_band_spectrum import StereoBandAccumulator, StereoBandPlan


def _pcm(frames,kind):
    n=np.arange(frames,dtype=np.float64)
    if kind=='dc':
        left=np.full(frames,.25)
        right=left.copy()
    elif kind=='nyquist':
        left=(.25*(-1)**n)
        right=left.copy()
    elif kind=='dc_inverse':
        left=np.full(frames,.25)
        right=-left
    elif kind=='left_only':
        left=.25*np.sin(2*np.pi*2000*n/48000)
        right=np.zeros_like(left)
    elif kind=='silence':
        left=np.zeros(frames)
        right=np.zeros(frames)
    else:
        raise AssertionError(kind)
    return np.stack((left,right)).astype(np.float32)


def _weighted_energy(pcm,plan):
    fft=plan.fft_frames
    frames=pcm.shape[1]
    if frames<fft:
        positions=[0]
    else:
        positions=list(range(0,frames-fft+1,plan.hop_frames))
        next_start=positions[-1]+plan.hop_frames
        if plan.include_partial_tail and next_start<frames:
            positions.append(next_start)
    window=np.hanning(fft+1)[:-1]
    denominator=float(np.dot(window,window))*len(positions)
    total=np.zeros(2,dtype=np.float64)
    for position in positions:
        count=min(fft,frames-position)
        total+=np.sum((pcm[:,position:position+count]
                       *window[:count][None,:])**2,axis=1)
    return total/denominator


@pytest.mark.parametrize('frames',[256,1024,1536,4097])
@pytest.mark.parametrize('kind',['dc','nyquist','dc_inverse','left_only','silence'])
@pytest.mark.parametrize('include_tail',[False,True])
def test_one_sided_psd_preserves_weighted_dc_and_nyquist_energy(frames,kind,include_tail):
    pcm=_pcm(frames,kind)
    plan=StereoBandPlan(include_partial_tail=include_tail)
    acc=StereoBandAccumulator(48000,2,plan=plan,expected_frames=frames)
    for start in range(0,frames,113):
        acc.update(FramePacket(48000,start,pcm[:,start:start+113]))
    report=acc.finish()
    reference=_weighted_energy(pcm,plan)
    actual=np.array([sum(b.left_rms*b.left_rms for b in report.bands),
                     sum(b.right_rms*b.right_rms for b in report.bands)])
    assert actual==pytest.approx(reference,rel=1e-10,abs=1e-14)
    assert all(math.isfinite(b.cross_power_real) and math.isfinite(b.cross_power_imag)
               for b in report.bands)
    if kind=='silence':
        assert all(not band.usable and band.mono_retention is None and
                   band.coherence_magnitude_squared is None for band in report.bands)
    elif kind=='dc_inverse':
        assert all(b.mono_retention==pytest.approx(0.,abs=1e-12)
                   for b in report.bands if b.usable)
    elif kind=='left_only':
        assert all(b.mono_retention==pytest.approx(2**-.5,abs=1e-8)
                   for b in report.bands if b.usable)
    else:
        assert all(b.mono_retention==pytest.approx(1.,abs=1e-8)
                   for b in report.bands if b.usable)
