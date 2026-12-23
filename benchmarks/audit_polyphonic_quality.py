"""Numerical acceptance audit against independent analytic and oversampled signals.

Not a perceptual listening test; a 4x oversampled brick-wall reference detects
potential alias and broadband loss only for the defined smooth test signals.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from sonumio.audio_core.polyphonic_synthesis import (Note, Settings, PolyphonicRenderer, Envelope, Timbre,
    envelope_values, note_frequency)
from sonumio.audio_core.polyphonic_pitch import PitchPoint
from sonumio.audio_core.polyphonic_expression import ExpressionPoint


# Pre-registered acceptance thresholds. If a target fails, record it, do not
# change a threshold after seeing the result.
THRESHOLDS={'max_pitch_cents':1.0,'max_oversampled_relative_error':0.001,
            'max_sample_peak':1.0,'max_absolute_dc_single_tone':0.00005}


def estimate_pitch_hann(signal, rate):
    win=np.hanning(len(signal))
    mag=np.abs(np.fft.rfft(signal*win))
    k=int(np.argmax(mag[1:])+1)
    log=np.log(np.maximum(mag[k-1:k+2],1e-300))
    offset=.5*(log[0]-log[2])/(log[0]-2*log[1]+log[2])
    return (k+offset)*rate/len(signal)


def build_oversampled_reference(voice, renderer, factor=4):
    """Calculate phases directly at 4x fractional frame ages, then ideal LPF.

    This is intentionally independent of production oscillator recurrence and
    block splitting. Nonperiodic FFT brick-wall filtering introduces a tiny
    edge error; compare RMS, not sample-exact values.
    """
    N=renderer.frames
    age=np.arange(N*factor,dtype=np.float64)/factor
    t=age/voice.rate
    cycles=(voice.frequency*t if voice.trajectory is None else
            voice.frequency/voice.rate*voice.trajectory.integrated_frames(age))
    if voice.note.vibrato_depth:
        w=2*math.pi*voice.note.vibrato_hz
        cycles+=voice.frequency*voice.note.vibrato_depth/w*(
            math.cos(voice.phase)-np.cos(w*t+voice.phase))
    if voice.adaptive:
        ratio=voice.trajectory.instantaneous_ratio(age) if voice.trajectory is not None else 1.
        wobble=(voice.note.vibrato_depth*np.sin(2*math.pi*voice.note.vibrato_hz*t+voice.phase)
                if voice.note.vibrato_depth else 0.)
        frequency=voice.frequency*(ratio+wobble)
    else: frequency=None
    out=np.zeros(len(age),dtype=np.float64)
    for k,coefficient,damping in voice.partials:
        if frequency is not None:
            u=np.clip(((k*frequency+voice.vibrato_margin)/voice.rate-.38)/.07,0,1)
            taper=1-u*u*(3-2*u)
        else: taper=1.
        a=coefficient*np.sin(2*math.pi*k*cycles)*taper
        if damping: a*=np.exp(-damping*t)
        out+=a
    out*=envelope_values(age,voice.note.stop-voice.note.start,voice.attack,
                         voice.decay,voice.sustain,voice.release)
    if voice.expression is not None: out*=voice.expression.evaluate(age)
    if renderer.settings.channels==2: out*=voice.left
    out*=renderer.mix_gain
    spectrum=np.fft.rfft(out)
    spectrum[N//2:]=0
    return np.fft.irfft(spectrum,n=len(out))[::factor]


def run_audit():
    tests=[]
    for rate in (24000,44100,48000,96000):
        for key in (24,48,69,96,119):
            if rate==24000 and key==119: continue
            settings=Settings(rate,1,1,seed=7)
            note=Note(f'{key}',0,rate,key,127,'sine')
            timbre={'sine':Timbre((1.,),0.,0.,0.,Envelope(0.,0.,1.,0.))}
            r=PolyphonicRenderer([note],settings,timbres=timbre)
            y=np.concatenate(list(r.blocks()))[:,0]
            measured=estimate_pitch_hann(y,rate)
            error=1200*math.log2(measured/note_frequency(key))
            # A 1-second capture of a 32.7 Hz tone does not cover an integer
            # number of cycles, so its *raw* arithmetic mean is not DC offset.
            # Estimate an additive DC component after fitting the known tone.
            t=np.arange(len(y),dtype=np.float64)/rate
            basis=np.stack((np.sin(2*math.pi*note_frequency(key)*t),
                            np.cos(2*math.pi*note_frequency(key)*t),
                            np.ones_like(t)),axis=1)
            fitted=np.linalg.lstsq(basis,y,rcond=None)[0]
            estimated_dc=float(fitted[-1])
            tests.append({'type':'pitch','rate':rate,'key':key,'measured_hz':measured,
                          'cents_error':error,'raw_mean_noncoherent':float(y.mean()),
                          'estimated_additive_dc':estimated_dc,
                          'pass':bool(abs(error)<=THRESHOLDS['max_pitch_cents'] and
                                 abs(estimated_dc)<=THRESHOLDS['max_absolute_dc_single_tone'])})
    rate=24000
    for mode in ('conservative','adaptive'):
        note=Note('glide',0,rate//2,96,127,'sine',pitch_curve=(PitchPoint(0,-1200),PitchPoint(rate//4,1200)),
                  vibrato_depth=.018,vibrato_hz=7.,
                  expression_curve=(ExpressionPoint(0,.2),ExpressionPoint(rate//8,.95)))
        bank={'sine':Timbre(tuple(1/k for k in range(1,17)),0.,0.,0.,Envelope(.05,0.,1.,.05))}
        renderer=PolyphonicRenderer([note],Settings(rate,1,1,bandlimit_mode=mode,seed=13),timbres=bank)
        v=renderer._pending[0]
        original=np.concatenate(list(renderer.blocks()))[:,0]
        reference=build_oversampled_reference(v,renderer)
        error=np.linalg.norm(original-reference)/np.linalg.norm(reference)
        tests.append({'type':'oversampled_antialias','mode':mode,'sample_rate':rate,'oversample_factor':4,
                      'relative_rms_error':float(error),'max_abs_signal':float(np.max(np.abs(original))),
                      'pass':bool(error<=THRESHOLDS['max_oversampled_relative_error'] and
                             np.max(np.abs(original))<=THRESHOLDS['max_sample_peak'])})
    return {'method':'Hann log-parabolic pitch, fitted sine/cosine/constant DC (raw noncoherent mean also reported), 4x synthetic reference brick-wall lowpass',
            'acceptance_thresholds':THRESHOLDS,'tests':tests,
            'passed':sum(x['pass'] for x in tests),'failed':sum(not x['pass'] for x in tests)}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    result=run_audit()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['passed'],'passed;',result['failed'],'failed')
    if result['failed']: raise SystemExit(1)


if __name__=='__main__':main()
