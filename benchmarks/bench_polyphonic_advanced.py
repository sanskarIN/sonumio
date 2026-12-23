"""Synthesis-only sparse and automated workload measurements.

Run sparse mode against both handoffs using the corresponding PYTHONPATH.
Timing excludes constructor, WAV encoding, file operations and warm-up.
"""
import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from sonumio.audio_core.polyphonic_synthesis import Envelope, Note, Settings, Timbre, PolyphonicRenderer


def workload(count, dense, mode):
    rate=48000
    notes=[]
    for j in range(4 if dense else 1):
        for i in range(count):
            start=j*6000 if dense else 0
            stop=start+(5000 if dense else 24000)
            options={}
            if mode=='automation':
                from sonumio.audio_core.polyphonic_pitch import PitchPoint
                options['pitch_curve']=(PitchPoint(0,-100),PitchPoint((stop-start)//2,300),PitchPoint(stop-start,-200))
                options['vibrato_depth']=.008
            notes.append(Note(f'{j}-{i}',start,stop,36+i%12,100+i%28,'sine',pan=(i%9-4)/4,**options))
    coefficients=(1.,)+(0.,)*30+(-.7,) if mode=='sparse' else (1.,.5,.3,.2,.1,.05,.03,.02)
    bank={'sine':Timbre(coefficients,0.,0.,0.,Envelope(.004,.015,.8,.08))}
    settings=Settings(rate,2,count,**({'gain_mode':'score'} if mode=='automation' else {}))
    return notes,settings,bank


def main():
    p=argparse.ArgumentParser(); p.add_argument('--mode',choices=['sparse','automation'],required=True)
    p.add_argument('--output',type=Path,required=True); p.add_argument('--runs',type=int,default=5); a=p.parse_args()
    if not 1<=a.runs<=50: p.error('runs must be 1..50')
    rows=[]
    for dense in (False,True):
        for count in (1,8,16,32,64):
            notes,settings,bank=workload(count,dense,a.mode)
            wall=[]; cpu=[]; prep=[]
            for rep in range(a.runs+1):
                t=time.perf_counter(); r=PolyphonicRenderer(notes,settings,timbres=bank); prepared=time.perf_counter()-t
                duration=r.frames/settings.sample_rate
                t=time.perf_counter(); c=time.process_time()
                for _ in r.blocks(): pass
                w=time.perf_counter()-t; elapsed=time.process_time()-c
                if rep: wall.append(w); cpu.append(elapsed); prep.append(prepared)
            rows.append({'mode':a.mode,'workload':'dense' if dense else 'sustained','voices':count,
                         'duration':duration,'wall_runs':wall,'cpu_runs':cpu,'prepare_runs':prep,
                         'median_wall':statistics.median(wall),'median_cpu':statistics.median(cpu),
                         'throughput':duration/statistics.median(wall),'stats':r.stats.summary()})
    try:
        import resource
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except ImportError: rss=None
    a.output.write_text(json.dumps({'python':sys.version,'numpy':np.__version__,'platform':platform.platform(),
                                     'peak_rss_native_units':rss,'rows':rows},indent=2))

if __name__=='__main__': main()
