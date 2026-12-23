"""Original expressive score, matched gain comparison and high-register glide."""
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import argparse
import json

from sonumio.audio_core.polyphonic_synthesis import Note, Settings
from sonumio.audio_core.polyphonic_pitch import PitchPoint
from sonumio.audio_core.polyphonic_synthesis_io import FORMAT, parse_plan, render_wav
from generate_polyphonic_samples import pcm_measurement

RATE=48000


def fixtures():
    # A small original two-part phrase with overlapping releases and glides.
    notes=[]
    for i,(key,bend) in enumerate(((57,300),(62,-200),(65,500),(69,-300),(63,200),(71,-400))):
        start=i*24000
        notes.append(Note(f'lead-{i}',start,start+21000,key,110,'keys',-.25,
                          vibrato_depth=.006,pitch_curve=(PitchPoint(0,0),PitchPoint(9000,bend),PitchPoint(19000,0))))
    for i,key in enumerate((45,50,53,47,48,43)):
        start=i*24000
        notes.append(Note(f'bass-{i}',start,start+26000,key,96,'pad',.35))
    for mode in ('fixed','score'):
        yield 'expressive-'+mode, Settings(polyphony=16,seed=29,gain_mode=mode),notes
    yield 'high-register-glide', Settings(polyphony=2,gain_mode='score',seed=17),[
        Note('high-1',0,48000,105,115,'keys',-.5,vibrato_depth=.02,vibrato_hz=7,
             pitch_curve=(PitchPoint(0,-600),PitchPoint(12000,400),PitchPoint(24000,-200),PitchPoint(44000,500))),
        Note('high-2',48000,96000,112,105,'pad',.5,vibrato_depth=.01,
             pitch_curve=(PitchPoint(0,-300),PitchPoint(24000,200),PitchPoint(42000,-600)))]


def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,required=True); p.add_argument('--plans',type=Path,required=True); a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True); a.plans.mkdir(parents=True,exist_ok=True)
    manifest=[]
    for name,settings,notes in fixtures():
        plan={'format':FORMAT,'settings':asdict(settings),'notes':[asdict(n) for n in notes]}
        raw=(json.dumps(plan,indent=2,allow_nan=False)+'\n').encode(); (a.plans/(name+'.json')).write_bytes(raw)
        wav,report=render_wav(parse_plan(raw)); out=a.output/(name+'.wav'); out.write_bytes(wav)
        manifest.append({'file':out.name,'plan':name+'.json','score_sha256':sha256(raw).hexdigest(),**report,**pcm_measurement(out)})
    (a.output/'advanced-manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')

if __name__=='__main__': main()
