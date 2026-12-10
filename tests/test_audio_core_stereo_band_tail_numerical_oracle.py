"""Cross-check production Welch band powers against an independent NumPy oracle.

The oracle in research/stereo_tail_sensitivity.py does not import the
Sonumio streaming analyzer, so common implementation errors are less likely.
"""
from __future__ import annotations

import numpy as np
import pytest

from research.stereo_tail_sensitivity import band_magnitudes
from sonumio.audio_core.stereo_band_spectrum import (
    StereoBandAccumulator, StereoBandPlan,
)
from sonumio.audio_core.streaming import FramePacket


def signal(frames: int, mode: str) -> np.ndarray:
    n=np.arange(frames,dtype=np.float64)
    left=(.22*np.sin(2*np.pi*937*n/48000) +
          .12*np.cos(2*np.pi*5279*n/48000))
    if mode=='same':
        right=left.copy()
    elif mode=='inverse':
        right=-left
    elif mode=='gain':
        right=.31*left
    elif mode=='independent':
        right=np.random.default_rng(23077).normal(0,.16,frames)
    else:
        raise ValueError(mode)
    return np.stack((left,right)).astype(np.float32)


def product_bands(pcm: np.ndarray, include_tail: bool, packet_frames: int):
    meter=StereoBandAccumulator(48000,2,
        plan=StereoBandPlan(include_partial_tail=include_tail),
        expected_frames=pcm.shape[1])
    for start in range(0,pcm.shape[1],packet_frames):
        meter.update(FramePacket(48000,start,pcm[:,start:start+packet_frames]))
    return meter.finish()


@pytest.mark.parametrize('frames',[1,255,512,1024,1025,1536,4096,4097,8192])
@pytest.mark.parametrize('mode',['same','inverse','gain','independent'])
@pytest.mark.parametrize('include_tail',[False,True])
def test_independent_band_reference_matches_full_product(
        frames: int,mode: str,include_tail: bool):
    pcm=signal(frames,mode)
    oracle=band_magnitudes(pcm,include_tail=include_tail)
    # Prime packet length forces multiple non-hop-aligned boundaries.
    product=product_bands(pcm,include_tail,packet_frames=257)
    assert product.windows==oracle['windows']
    assert len(product.bands)==len(oracle['bins'])
    for expected,reported in zip(oracle['bins'],product.bands):
        assert reported.low_hz==expected['range_hz'][0]
        assert reported.high_hz==expected['range_hz'][1]
        assert reported.reference_rms==pytest.approx(expected['reference_rms'],
                                                     abs=1e-13,rel=1e-10)
        reference_retention=expected['mono_retention']
        if reference_retention is None:
            assert reported.mono_retention is None
        else:
            assert reported.mono_retention==pytest.approx(
                min(1.,reference_retention),abs=1e-10,rel=1e-9)
