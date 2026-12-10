"""Optional independent SciPy LRA reference experiment; not a runtime dependency."""
from __future__ import annotations
import json
import math
import sys
import numpy as np
from scipy.signal import lfilter

from sonumio.audio_core.contracts import make_buffer
from sonumio.audio_core.loudness_range import (
    measure_loudness_range, gate_loudness_range,
    SHORT_TERM_FRAMES, SHORT_TERM_HOP_FRAMES,
)
from sonumio.audio_core.k_weighted_loudness import PRE_A, PRE_B, RLB_A, RLB_B


def independent_powers(samples):
    weighted = []
    for row in samples:
        stage1 = lfilter(PRE_B, PRE_A, row.astype(np.float64))
        stage2 = lfilter(RLB_B, RLB_A, stage1)
        weighted.append(stage2)
    ch_power=np.sum(np.asarray(weighted)**2,axis=0)
    return [float(np.mean(ch_power[i:i+SHORT_TERM_FRAMES]))
            for i in range(0,len(ch_power)-SHORT_TERM_FRAMES+1,SHORT_TERM_HOP_FRAMES)]


def run():
    rate=48000
    n=rate*4
    t=np.arange(n,dtype=np.float64)/rate
    rng=np.random.default_rng(20261202)
    signals={
        '997hz-mono':np.sin(2*np.pi*997*t)[None,:],
        '100hz-stereo':np.repeat(np.sin(2*np.pi*100*t)[None,:],2,axis=0),
        'complex-harmonics':(.25*np.sin(2*np.pi*137*t)+.12*np.sin(2*np.pi*3097*t))[None,:],
        'noise-stereo':rng.normal(0,.15,(2,n)),
        'silence-mono':np.zeros((1,n)),
        'step-sine':(np.where(t<2,.5,.1)*np.sin(2*np.pi*997*t))[None,:],
    }
    rows=[]
    for key,raw in signals.items():
        audio=make_buffer(raw.astype(np.float32),rate)
        got=measure_loudness_range(audio,packet_frames=3_733)
        powers=independent_powers(audio.samples)
        actual=[w.power for w in got.windows]
        assert len(actual)==len(powers)
        error=max((abs(a-b) for a,b in zip(actual,powers)),default=0)
        oracle=gate_loudness_range(powers)
        lra_error=(None if got.range_lu is None or oracle.range_lu is None
                   else abs(got.range_lu-oracle.range_lu))
        rows.append({'case':key,'windows':len(powers),'max_power_abs_error':error,
                     'measured_lra_lu':got.range_lu,'independent_lra_lu':oracle.range_lu,
                     'lra_abs_error_lu':lra_error})
    return rows

if __name__=='__main__':
    rows=run()
    print(json.dumps(rows,sort_keys=True,indent=2,allow_nan=False))
