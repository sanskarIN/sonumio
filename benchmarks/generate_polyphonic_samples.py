"""Original musical fixtures, PCM readback and numerical evidence; no samples loaded."""
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import argparse
import json
import math
import wave

import numpy as np
from sonumio.audio_core.polyphonic_synthesis import Note, Settings, note_frequency, PolyphonicRenderer, Timbre, Envelope, _compile
from sonumio.audio_core.polyphonic_synthesis_io import FORMAT, parse_plan, render_wav

RATE=48000


def note(identity,start,stop,key,velocity=100,instrument='keys',pan=0.,vibrato=0.):
    return Note(str(identity),round(start*RATE),round(stop*RATE),key,velocity,instrument,pan,vibrato)


def sequences():
    yield 'octave-sweep',1,[note(i,i*.52,i*.52+.32,k,115,'sine') for i,k in enumerate((36,48,60,72,84,96,108,120))]
    yield 'repeated-note',4,[note(i,i*.12,i*.12+.22,64,65+i*5,'keys',(i%3-1)*.5) for i in range(12)]
    chord_notes=[]
    for i,chord in enumerate(((48,55,62,67),(51,58,65,70),(46,53,60,69),(53,60,67,74))):
        for j,k in enumerate(chord):
            chord_notes.append(note(f'{i}-{j}',i*.95,i*.95+.87,k,103+j*4,'pad',(j-1.5)/2,.006))
    yield 'sustained-chords',8,chord_notes
    yield 'pluck-sequence',4,[note(i,i*.19,i*.19+.35,k,110-i%4*8,'pluck',(-1)**i*.5) for i,k in enumerate((57,64,69,62,67,74,59,66,71,64,72,76,57,69,64,81))]
    dense=[]
    for j in range(4):
        for i in range(64):
            dense.append(note(f'{j}-{i}',j*.75,j*.75+.51,36+i%48,90+i%32,('keys','pad','pluck')[i%3],(i%9-4)/4,.004 if i%3==1 else 0.))
    yield 'dense-64',64,dense
    for name in ('keys','pluck','pad','sine'):
        yield f'timbre-{name}',4,[note(i,i*.4,i*.4+.55,k,100+i*4,name,(i%3-1)*.35,.005 if name=='pad' else 0.) for i,k in enumerate((57,65,69,62,67,74))]


def pcm_measurement(path):
    with wave.open(str(path),'rb') as f:
        rate=f.getframerate(); ch=f.getnchannels(); frames=f.getnframes(); raw=f.readframes(frames)
    b=np.frombuffer(raw,dtype=np.uint8).reshape(-1,3).astype(np.int32)
    x=b[:,0]+(b[:,1]<<8)+(b[:,2]<<16); x=(x ^ 0x800000)-0x800000
    y=x.reshape(-1,ch)/8388607.
    return {'pcm_peak':float(np.max(np.abs(y))),'pcm_rms':float(np.sqrt(np.mean(y*y))),
            'pcm_rail_count':int(np.count_nonzero(np.abs(x)>=8388607)), 'dc_per_channel':y.mean(axis=0).tolist(),
            'decoded_frames':len(y),'decoded_sample_rate':rate,'decoded_channels':ch}


def spectral_measurements():
    rows=[]
    flat=Timbre((1.,),0.,0.,0.,Envelope(0.,0.,1.,0.))
    for rate in (24000,44100,48000,96000):
        for key in (24,48,69,96,119):
            n=Note('pitch',0,rate,key,127,'sine')
            y=np.concatenate(list(PolyphonicRenderer([n],Settings(rate,1,1),timbres={'sine':flat}).blocks()))[:,0]
            bins=np.abs(np.fft.rfft(y*np.hanning(rate))); k=int(np.argmax(bins[1:])+1)
            a,b,c=np.log(np.maximum(bins[k-1:k+2],1e-300)); f=k+.5*(a-c)/(a-2*b+c)
            rows.append({'kind':'pitch','rate':rate,'key':key,'estimated_hz':f,'expected_hz':note_frequency(key),'error_cents':1200*math.log2(f/note_frequency(key))})
    for rate in (44100,48000,96000):
        n=Note('high',0,rate,117,127,'sine'); s=Settings(rate,1,1)
        timbre=Timbre((1.,.7,.5,.4,.3,.2,.1,.1),0.,0.,0.,Envelope(0.,0.,1.,0.))
        v=_compile(n,0,s,timbre)
        y=np.concatenate(list(PolyphonicRenderer([n],s,timbres={'sine':timbre}).blocks()))[:,0]
        bins=np.abs(np.fft.rfft(y*np.hanning(rate))); mask=np.ones(bins.shape,dtype=bool)
        for k,_,_ in v.partials:
            i=round(k*v.frequency); mask[i-4:i+5]=False
        rows.append({'kind':'high_note','rate':rate,'partials':len(v.partials),'unwanted_energy_db':float(10*np.log10(np.sum(bins[mask]**2)/np.sum(bins**2))),'dc':float(y.mean())})
    return rows


def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,required=True); p.add_argument('--plans',type=Path,required=True); a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True); a.plans.mkdir(parents=True,exist_ok=True); manifest=[]
    for name,voices,notes in sequences():
        settings=asdict(Settings(polyphony=voices,seed=5705))
        # Keep historical v1 scores byte-identical; newly optional fields
        # are omitted from these compatibility fixtures.
        settings.pop('gain_mode')
        rows=[asdict(n) for n in notes]
        for row in rows: row.pop('pitch_curve')
        plan={'format':FORMAT,'settings':settings, 'notes':rows}
        raw=(json.dumps(plan,indent=2,allow_nan=False)+'\n').encode(); (a.plans/(name+'.json')).write_bytes(raw)
        data,report=render_wav(parse_plan(raw)); path=a.output/(name+'.wav'); path.write_bytes(data)
        manifest.append({'file':path.name,'plan':name+'.json','score_sha256':sha256(raw).hexdigest(),**report,**pcm_measurement(path)})
    (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    (a.output/'spectral-measurements.json').write_text(json.dumps(spectral_measurements(),indent=2,allow_nan=False)+'\n')

if __name__=='__main__': main()
