"""Read back 24-bit WAV fixtures and verify exact PCM and spectral statistics."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import wave

import numpy as np


def decode_pcm24(raw, channels):
    data=np.frombuffer(raw,dtype=np.uint8)
    if data.size%(3*channels): raise ValueError('invalid 24-bit PCM geometry')
    triplets=data.reshape(-1,3).astype(np.int32)
    unsigned=triplets[:,0] | (triplets[:,1]<<8) | (triplets[:,2]<<16)
    signed=(unsigned ^ 0x800000)-0x800000
    return signed.reshape(-1,channels), signed.reshape(-1,channels).astype(np.float64)/8388607.


def measure(file):
    content=file.read_bytes()
    with wave.open(str(file),'rb') as w:
        rate=w.getframerate();chs=w.getnchannels();frames=w.getnframes();bits=w.getsampwidth()
        if w.getcomptype()!='NONE' or bits!=3 or chs not in (1,2):
            raise ValueError('expected canonical 24-bit mono/stereo WAV')
        body=w.readframes(frames)
    if len(body)!=frames*chs*3 or len(content)!=44+len(body):
        raise ValueError('invalid WAV length')
    codes,signal=decode_pcm24(body,chs)
    # One max-energy window per file. Spectral fractions are descriptive,
    # *not* alias or perceptual listening evaluations.
    length=min(8192,frames)
    anchors=np.linspace(0,frames-length,num=14,dtype=np.int64)
    selection=max(anchors,key=lambda at:np.mean(signal[at:at+length]**2))
    window=np.hanning(length)
    segment=signal[selection:selection+length].mean(axis=1)
    spec=np.abs(np.fft.rfft(segment*window))**2
    freqs=np.fft.rfftfreq(length,d=1./rate)
    weights=spec.sum()
    centroid=float(np.dot(freqs,spec)/weights) if weights else 0.
    high_fraction=float(spec[freqs>=.40*rate].sum()/weights) if weights else 0.
    return {'file':file.name,'sha256':sha256(content).hexdigest(),
        'rate':rate,'channels':chs,'bits':bits,'duration_seconds':frames/rate,
        'frames':frames,'pcm_peak':float(np.max(np.abs(signal))),
        'pcm_rms':float(np.sqrt(np.mean(signal**2))),
        'pcm_mean_by_channel':[float(x) for x in signal.mean(axis=0)],
        'rail_count':int(np.count_nonzero(abs(codes)>=8388607)),
        'first_8192_max_energy_window_start_frame':int(selection),
        'window_spectral_centroid_hz':centroid,
        'window_energy_fraction_above_0_40_sample_rate':high_fraction}


def main():
    p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True)
    a=p.parse_args()
    manifest=[]
    for file in sorted(a.directory.glob('*.wav')):
        measurement=measure(file)
        plan=a.directory.parent/'examples/polyphonic_synthesis'/(file.stem+'.json')
        if plan.exists():
            decoded=json.loads(plan.read_text())
            measurement['score_file']=plan.name
            measurement['score_sha256']=sha256(plan.read_bytes()).hexdigest()
            measurement['seed']=decoded.get('settings',{}).get('seed',0)
            measurement['bandlimit_mode']=decoded.get('settings',{}).get('bandlimit_mode','conservative')
            measurement['gain_mode']=decoded.get('settings',{}).get('gain_mode','fixed')
        manifest.append(measurement)
    (a.directory/'MEASUREMENTS.json').write_text(json.dumps({'method':'exact 24-bit WAV readback; descriptive Hann 8192-bin spectrum',
         'subjective_listening_verified':False,'samples':manifest},indent=2)+'\n')
    print(len(manifest),'fixtures:',sum(x['rail_count'] for x in manifest),'PCM rail samples')

if __name__=='__main__':main()
