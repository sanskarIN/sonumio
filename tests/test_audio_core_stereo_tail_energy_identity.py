"""Spectral energy identities for Sonumio's optional padded final window.

These are mathematical invariants, not listening or perceptual-quality tests.
The tests exercise both full-window-only and extra-tail-window policies.
"""
from __future__ import annotations

import numpy as np
import pytest

from sonumio.audio_core.stereo_band_spectrum import (
    StereoBandAccumulator, StereoBandPlan, StereoBandLimits,
)
from sonumio.audio_core.streaming import FramePacket


def _pcm(frames: int, mode: str) -> np.ndarray:
    positions = np.arange(frames, dtype=np.float64)
    low = .24*np.sin(2*np.pi*547*positions/48000)
    high = .15*np.cos(2*np.pi*6303*positions/48000)
    left = low + high
    if mode == 'same':
        right = left.copy()
    elif mode == 'inverse':
        right = -left
    elif mode == 'delayed':
        right = np.concatenate((np.zeros(7), left[:-7])) if frames > 7 else np.zeros(frames)
    elif mode == 'independent':
        right = np.random.default_rng(22001).normal(0., .20, frames)
    else:
        raise AssertionError(mode)
    return np.stack((left, right)).astype(np.float32)


def _report(pcm, *, include_tail: bool, packet_frames: int = 257,
            limits: StereoBandLimits = StereoBandLimits()):
    meter = StereoBandAccumulator(48000, 2,
        plan=StereoBandPlan(include_partial_tail=include_tail),
        expected_frames=pcm.shape[1], limits=limits)
    for start in range(0,pcm.shape[1],packet_frames):
        meter.update(FramePacket(48000,start,pcm[:,start:start+packet_frames]))
    return meter.finish()


@pytest.mark.parametrize('frames',[1,255,1024,1025,2049,8193])
@pytest.mark.parametrize('mode',['same','inverse','delayed','independent'])
@pytest.mark.parametrize('include_tail',[False,True])
def test_band_parallelogram_and_cross_power_identity(frames,mode,include_tail):
    report = _report(_pcm(frames,mode),include_tail=include_tail)
    assert report.windows >= 1
    for band in report.bands:
        independent = (band.left_rms**2+band.right_rms**2)/2
        # The orthogonal (L+R)/2 and (L-R)/2 decomposition preserves power.
        assert band.mono_rms**2+band.side_rms**2 == pytest.approx(
            independent,rel=2e-9,abs=1e-12)
        # Direct mid and side spectral powers imply this cross-power identity.
        assert band.mono_rms**2-band.side_rms**2 == pytest.approx(
            band.cross_power_real,rel=2e-9,abs=1e-12)
        assert band.reference_rms**2 == pytest.approx(
            independent,rel=2e-9,abs=1e-12)
        if band.coherence_magnitude_squared is not None:
            assert 0 <= band.coherence_magnitude_squared <= 1
        if band.mono_retention is not None:
            assert 0 <= band.mono_retention <= 1


@pytest.mark.parametrize('include_tail',[False,True])
def test_end_impulse_policy_remains_explicit_and_reproducible(include_tail):
    audio = np.zeros((2,4096),dtype=np.float32)
    audio[0,-1] = .8
    audio[1,-1] = -.8
    policy=StereoBandLimits(minimum_mono_retention=.8,
                            minimum_band_reference_rms=.00001)
    result = _report(audio,include_tail=include_tail,limits=policy)
    assert result.windows == (8 if include_tail else 7)
    assert result.partial_tail_window_added == include_tail
    assert result.passed is False
    assert result.findings
    assert all(f.code=='mono-retention-low' for f in result.findings)
    assert all(f.measured is None or 0<=f.measured<=1 for f in result.findings)


def test_packet_split_invariance_under_energy_identities():
    audio = _pcm(10_009, 'delayed')
    for include_tail in (False,True):
        baseline = _report(audio, include_tail=include_tail, packet_frames=65536)
        for split in (1,7,511,1023,2048):
            assert _report(audio,include_tail=include_tail,
                           packet_frames=split).as_dict() == baseline.as_dict()
