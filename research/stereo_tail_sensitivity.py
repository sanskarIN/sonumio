"""Independent bounded Welch final-window sensitivity study (NumPy only).

Reproduces the normalization/window geometry of the Sonumio band analyzer,
without importing Sonumio or claiming end-to-end repository validation.
Synthetic programme only; diagnostic amplitude comparisons are not
listening-test, certified peak, or acoustic quality scores.
"""
from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

RATE = 48000
FFT = 1024
HOP = 512
EDGES = (0., 125., 500., 2000., 6000., 12000., 24000.)


def band_magnitudes(data: np.ndarray, *, include_tail: bool) -> dict[str, Any]:
    if data.ndim != 2 or data.shape[0] != 2 or data.shape[1] < 1:
        raise ValueError('Require nonempty stereo signal')
    signal = np.asarray(data, dtype=np.float32)
    frames = signal.shape[1]
    if frames > RATE * 5 or not np.isfinite(signal).all():
        raise ValueError('Require finite, bounded PCM')
    start_positions = list(range(0, frames - FFT + 1, HOP))
    if not start_positions:
        start_positions = [0]
    elif include_tail:
        candidate = start_positions[-1] + HOP
        if candidate < frames:
            start_positions.append(candidate)
    window = np.hanning(FFT+1)[:-1]
    scale = FFT*float(np.dot(window,window))
    weights = np.full(FFT//2+1,2./scale,dtype=np.float64)
    weights[0] = weights[-1] = 1./scale
    ll = np.zeros(FFT//2+1,dtype=np.float64)
    rr = np.zeros(FFT//2+1,dtype=np.float64)
    mm = np.zeros(FFT//2+1,dtype=np.float64)
    for start in start_positions:
        seg = np.zeros((2,FFT),dtype=np.float64)
        count=min(FFT,frames-start)
        seg[:,:count]=signal[:,start:start+count]
        x,y=np.fft.rfft(seg*window,axis=1)
        mid=(x+y)*.5
        ll+=np.abs(x)**2*weights
        rr+=np.abs(y)**2*weights
        mm+=np.abs(mid)**2*weights
    ll/=len(start_positions)
    rr/=len(start_positions)
    mm/=len(start_positions)
    bins=[]
    frequency=RATE/FFT
    for lo,hi in zip(EDGES,EDGES[1:]):
        first=math.ceil(lo/frequency)
        stop=math.ceil(hi/frequency) if hi!=RATE/2 else FFT//2+1
        reference=float(np.sqrt((np.sum(ll[first:stop])+np.sum(rr[first:stop]))*.5))
        mono=float(np.sqrt(np.sum(mm[first:stop])))
        bins.append({'range_hz':[lo,hi],'reference_rms':reference,
                     'mono_retention':mono/reference if reference>0 else None})
    return {'windows':len(start_positions),'bins':bins,
            'maximum_band_reference_rms':max(b['reference_rms'] for b in bins)}


def study() -> dict[str, Any]:
    rng=np.random.default_rng(7729)
    frames=8192
    time=np.arange(frames,dtype=np.float64)/RATE
    stationary=.28*np.sin(2*np.pi*937*time)+.22*np.sin(2*np.pi*5273*time)
    noise=np.clip(rng.normal(0,.2,frames),-.8,.8)
    scenes={
        'stationary_identical':np.stack((stationary,stationary)),
        'stationary_inverted':np.stack((stationary,-stationary)),
        'broadband_identical':np.stack((noise,noise)),
        'broadband_inverted':np.stack((noise,-noise)),
    }
    for offset in (1,2,64,128,256,512,1024):
        impulse=np.zeros((2,frames),dtype=np.float64)
        impulse[0,-offset]=.9
        impulse[1,-offset]=-.9
        scenes[f'inverted_impulse_offset_{offset}']=impulse
    cases=[]
    for name,pcm in scenes.items():
        baseline=band_magnitudes(pcm,include_tail=False)
        padded=band_magnitudes(pcm,include_tail=True)
        a=baseline['maximum_band_reference_rms']
        b=padded['maximum_band_reference_rms']
        cases.append({'signal':name,'baseline_windows':baseline['windows'],
                      'padded_windows':padded['windows'],
                      'baseline_max_band_rms':a,'padded_max_band_rms':b,
                      'padded_to_baseline_rms_ratio':b/a if a else None,
                      'padded_active_mono_retention':[
                          x['mono_retention'] for x in padded['bins']
                          if x['reference_rms']>.001]})
    return {'study':'sonumio-tail-window-independent-synthetic-v1',
            'sample_rate':RATE,'fft_frames':FFT,'hop_frames':HOP,
            'seed':7729,'cases':cases,'real_audio_or_certified_quality':False}


def stationary_bias_panel() -> dict[str, Any]:
    """Quantify the optional padding's mean-power bias on stationary PCM.

    This reproducible seeded control does not imply subjective/audio fidelity.
    It deliberately uses 32 distinct input seeds to check whether the
    dramatic end-impulse ratio generalizes to normal stationary material.
    """
    samples=8192
    timeline=np.arange(samples,dtype=np.float64)/RATE
    tone=(.22*np.sin(2*np.pi*937*timeline) +
          .14*np.cos(2*np.pi*5517*timeline))
    ratios=[]
    for seed in range(32):
        rng=np.random.default_rng(200_001+seed)
        common=rng.normal(0,.07,samples)
        left=tone+common
        right=.81*tone+.7*common+rng.normal(0,.023,samples)
        pcm=np.stack((left,right))
        baseline=band_magnitudes(pcm,include_tail=False)
        padded=band_magnitudes(pcm,include_tail=True)
        assert padded['windows']==baseline['windows']+1
        before=baseline['maximum_band_reference_rms']
        after=padded['maximum_band_reference_rms']
        ratios.append(after/before)
    return {'panel':'sonumio-synthetic-stationary-tail-bias-v1',
            'seed_start':200001,'seed_count':32,
            'ratio_min':min(ratios),'ratio_max':max(ratios),
            'ratio_mean':float(np.mean(ratios)),
            'rms_ratios':ratios,
            'auditory_or_real_media_evaluation':False}


if __name__=='__main__':
    report=study()
    report['stationary_bias_panel']=stationary_bias_panel()
    print(json.dumps(report,sort_keys=True,allow_nan=False,indent=2))
