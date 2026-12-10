"""Numerical invariance, cancellation and malformed-input regression tests."""
from __future__ import annotations
from dataclasses import replace
import math
import numpy as np
import pytest
from sonumio.audio_core.errors import AudioContractError,AudioIntegrityError,AudioLimitError
from sonumio.audio_core.streaming import FramePacket
from sonumio.audio_core.stereo_band_spectrum import (
 StereoBandPlan,StereoBandLimits,StereoBandAccumulator,REFERENCE_RATE,
 MAX_FRAME_COUNT,MAX_PACKET_FRAMES,MAX_BANDS,
)


def stereo(mode='same',frames=12288):
 n=np.arange(frames,dtype=np.float64)
 left=(.4*np.sin(2*np.pi*1417*n/48000)+.2*np.sin(2*np.pi*4159*n/48000))
 if mode=='same':right=left.copy()
 elif mode=='inverse':right=-left
 elif mode=='one_muted':right=np.zeros_like(left)
 elif mode=='gain':right=.5*left
 elif mode=='decorrelated':right=.3*np.random.default_rng(3).normal(size=frames)
 elif mode=='silence':left=np.zeros_like(left);right=left.copy()
 else:raise ValueError(mode)
 return np.stack((left,right)).astype(np.float32)


def meter(data,packet_frames=8192,*,plan=StereoBandPlan(),limits=StereoBandLimits()):
 acc=StereoBandAccumulator(REFERENCE_RATE,2,plan=plan,limits=limits,
                           expected_frames=data.shape[1])
 for i in range(0,data.shape[1],packet_frames):
  acc.update(FramePacket(REFERENCE_RATE,i,data[:,i:i+packet_frames]))
 return acc.finish()


@pytest.mark.parametrize('packet',[1,2,3,17,128,511,512,513,1024,2048,8192,65536])
def test_packet_invariance(packet):
 data=stereo('gain',frames=4411)
 assert meter(data,packet).as_dict()==meter(data,8192).as_dict()


def test_coherent_stereo_retains_mono_level():
 m=meter(stereo('same'))
 active=[b for b in m.bands if b.reference_rms>.002]
 assert len(active)>0
 assert all(b.mono_retention==pytest.approx(1,abs=2e-6) for b in active)
 assert all(b.coherence_magnitude_squared==pytest.approx(1,abs=2e-6) for b in active)


def test_inverted_stereo_cancels_in_mono():
 m=meter(stereo('inverse'))
 for band in m.bands:
  assert band.mono_retention==pytest.approx(0,abs=2e-6) or band.reference_rms<1e-14
  assert band.mono_rms==pytest.approx(0,abs=1e-10)


def test_one_muted_channel_has_defined_mono_reference():
 m=meter(stereo('one_muted'))
 active=[b for b in m.bands if b.reference_rms>.001]
 assert active
 assert all(b.mono_retention==pytest.approx(1/math.sqrt(2),abs=3e-6) for b in active)
 assert all(b.coherence_magnitude_squared is None for b in m.bands)


def test_silence_never_reports_coherence_or_mono_retention():
 m=meter(stereo('silence'))
 assert m.passed
 assert all(b.mono_retention is None and b.coherence_magnitude_squared is None for b in m.bands)


def test_silent_bands_fail_enabled_retain_rule():
 m=meter(stereo('silence'),limits=StereoBandLimits(minimum_mono_retention=.4))
 assert not m.passed
 assert len(m.findings)==len(m.bands)
 assert all(f.measured is None for f in m.findings)


def test_inverted_stereo_triggers_retention_findings():
 m=meter(stereo('inverse'),limits=StereoBandLimits(minimum_mono_retention=.8,
                                                  minimum_band_reference_rms=.00001))
 assert not m.passed
 assert all(f.code=='mono-retention-low' for f in m.findings)


@pytest.mark.parametrize('frames',[1,255,256,257,511,512,513,1023,1024,1025,1536,2048])
def test_short_and_tail_geometry(frames):
 m=meter(stereo(frames=frames))
 expected=1 if frames<1024 else 1+(frames-1024)//512
 assert m.windows==expected
 assert m.short_zero_padded_window==(frames<1024)
 assert m.omitted_tail_frames==(0 if frames<1024 else frames-(expected-1)*512-1024)


@pytest.mark.parametrize('n,hop',[(256,128),(512,256),(1024,512),(2048,1024),(4096,2048)])
def test_fft_geometry_supported(n,hop):
 p=StereoBandPlan(n,hop,(0.,500.,2000.,12000.,24000.))
 assert len(meter(stereo(frames=max(2*n,5000)),plan=p).bands)==4


@pytest.mark.parametrize('n,hop',[(128,64),(8193,1),(1023,512),(1024,0),(1024,1025),(True,1)])
def test_bad_fft_geometry_rejected(n,hop):
 with pytest.raises(AudioContractError):StereoBandPlan(n,hop)


@pytest.mark.parametrize('edges',[(0.,24000.,24000.),(-1.,24000.),
 (0.,12000.),(1.,24000.),(0.,float('nan'),24000.),
 (0.,10.,20.,24000.),(0.,100000.),(0.,True,24000.)])
def test_bad_band_edges_rejected(edges):
 with pytest.raises(AudioContractError):StereoBandPlan(edges_hz=tuple(edges))


@pytest.mark.parametrize('key,val',[
 ('minimum_mono_retention',-1),('minimum_mono_retention',True),
 ('minimum_coherence_magnitude_squared',2),('minimum_coherence_magnitude_squared',float('nan')),
 ('minimum_band_reference_rms',-1),('minimum_band_reference_rms',float('inf')),
])
def test_bad_gate_arguments_rejected(key,val):
 with pytest.raises(AudioContractError):StereoBandLimits(**{key:val})


def test_stream_packets_must_be_consecutive():
 a=StereoBandAccumulator(48000,2)
 with pytest.raises(AudioContractError):a.update(FramePacket(48000,1,stereo(frames=8)))
 a.update(FramePacket(48000,0,stereo(frames=8)))
 with pytest.raises(AudioContractError):a.update(FramePacket(48000,9,stereo(frames=4)))


def test_incomplete_expected_length_rejected():
 a=StereoBandAccumulator(48000,2,expected_frames=20)
 a.update(FramePacket(48000,0,stereo(frames=10)))
 with pytest.raises(AudioIntegrityError):a.finish()


def test_double_finish_and_update_after_finish_rejected():
 a=StereoBandAccumulator(48000,2,expected_frames=128)
 a.update(FramePacket(48000,0,stereo(frames=128)))
 a.finish()
 with pytest.raises(AudioIntegrityError):a.finish()
 with pytest.raises(AudioContractError):a.update(FramePacket(48000,128,stereo(frames=8)))


def test_rate_and_channel_count_rejected():
 with pytest.raises(AudioContractError):StereoBandAccumulator(44100,2)
 with pytest.raises(AudioContractError):StereoBandAccumulator(48000,1)


def test_cumulative_work_budget_preflight():
 with pytest.raises(AudioLimitError):StereoBandAccumulator(48000,2,
        plan=StereoBandPlan(fft_frames=8192,hop_frames=1),expected_frames=MAX_FRAME_COUNT)


def test_numerical_accumulator_cannot_claim_source_authentication():
 a=StereoBandAccumulator(48000,2,expected_frames=128)
 a.update(FramePacket(48000,0,stereo(frames=128)))
 result=a.finish()
 assert result.source_sha256 is None
 assert result.as_dict()['source_verified'] is False


def test_work_state_has_bounded_memory():
 a=StereoBandAccumulator(48000,2)
 for i in range(0,65536,4096):
  a.update(FramePacket(48000,i,stereo(frames=4096)))
 assert a.retained_frames<8192
 assert a._power_left.size==513
 assert a._cross.size==513


def test_generated_band_values_are_finite():
 r=meter(stereo('decorrelated'))
 for b in r.bands:
  for value in (b.reference_rms,b.left_rms,b.right_rms,b.mono_rms,b.side_rms,
                b.cross_power_real,b.cross_power_imag):
   assert math.isfinite(value)
  if b.mono_retention is not None:assert 0<=b.mono_retention<=1
  if b.coherence_magnitude_squared is not None:assert 0<=b.coherence_magnitude_squared<=1
