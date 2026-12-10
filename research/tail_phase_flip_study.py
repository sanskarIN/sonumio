"""Expose limitations of programme-averaged final-window stereo diagnostics.

Deterministic synthetic counterexample: a 1,009 Hz sine is equal in both
channels except for opposite polarity in its final 512 frames. The localized
final 512-frame mid RMS is exactly zero, yet programme-averaged metrics can
remain near unity in long inputs. This is not an audibility judgment.
"""
from __future__ import annotations

import json
import numpy as np

from sonumio.audio_core.streaming import FramePacket
from sonumio.audio_core.stereo_band_spectrum import StereoBandAccumulator, StereoBandPlan


def analyze(seconds=(1,10,120)):
    entries=[]
    for duration in seconds:
        if type(duration) is not int or not 1<=duration<=120:
            raise ValueError('Only 1–120 whole seconds are supported')
        frames=duration*48000
        timeline=np.arange(frames,dtype=np.float64)
        left=(.4*np.sin(2*np.pi*1009*timeline/48000)).astype(np.float32)
        right=left.copy()
        right[-512:]*=-1
        audio=np.stack((left,right))
        assert np.max(np.abs((audio[0,-512:]+audio[1,-512:])/2))==0
        rows={}
        for include_tail in (False,True):
            meter=StereoBandAccumulator(48000,2,
                 plan=StereoBandPlan(include_partial_tail=include_tail),
                 expected_frames=frames)
            for start in range(0,frames,8192):
                meter.update(FramePacket(48000,start,audio[:,start:start+8192]))
            report=meter.finish()
            band=report.bands[2]  # 500–2,000 Hz contains 1,009 Hz carrier.
            rows['padded' if include_tail else 'legacy']={
                'windows':report.windows,
                'band_500_2000_mono_retention':band.mono_retention,
                'band_500_2000_coherence_squared':band.coherence_magnitude_squared,
                'partial_window_added':report.partial_tail_window_added}
        entries.append({'seconds':duration,'frames':frames,
            'final_512_frame_equal_mix_rms':0.0,
            'legacy':rows['legacy'],'padded':rows['padded'],
            'mono_retention_delta':(
                rows['padded']['band_500_2000_mono_retention']-
                rows['legacy']['band_500_2000_mono_retention'])})
    return {'schema':'sonumio-tail-phase-flip-aggregation-limitation-v1',
            'method':'synthetic final-512-frame opposite polarity, 1009 Hz',
            'results':entries,'perceptual_or_real_recording_quality':False,
            'tail_window_guarantees_local_anomaly_detection':False}


if __name__=='__main__':
    print(json.dumps(analyze(),indent=2,sort_keys=True,allow_nan=False))
