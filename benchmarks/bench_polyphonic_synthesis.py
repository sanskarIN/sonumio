"""Repeatable synthesis-only CPU benchmarks; no WAV encoding in timings."""
import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from sonumio.audio_core.polyphonic_synthesis import Note, Settings, PolyphonicRenderer


def workload(voices, dense):
    notes = []
    for j in range(8 if dense else 1):
        start = j*4800 if dense else 0
        stop = start+(4400 if dense else 48000)
        for k in range(voices):
            notes.append(Note(f'{j}-{k}',start,stop,48+k%36,80+k%40,
                              ('keys','pluck','pad')[k%3],pan=(k%9-4)/4,
                              vibrato_depth=.007 if k%3==2 else 0.))
    return notes,Settings(polyphony=voices)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,required=True); p.add_argument('--runs',type=int,default=3)
    args=p.parse_args(); rows=[]
    for dense in (False,True):
        for count in (1,8,16,32,64):
            notes,settings=workload(count,dense); times=[]; cpus=[]; duration=0; summary=None
            for i in range(args.runs+1):
                renderer=PolyphonicRenderer(notes,settings); duration=renderer.frames/48000
                t=time.perf_counter(); cpu=time.process_time()
                for _ in renderer.blocks(): pass
                elapsed=time.perf_counter()-t; cpu_elapsed=time.process_time()-cpu
                summary=renderer.stats.summary()
                if i: times.append(elapsed); cpus.append(cpu_elapsed)
            rows.append({'workload':'dense' if dense else 'sustained','voices':count,'notes':len(notes),'seconds':duration,
                         'wall_runs':times,'cpu_runs':cpus,'median_wall':statistics.median(times),
                         'median_cpu':statistics.median(cpus),'throughput':duration/statistics.median(times),'stats':summary})
    try:
        import resource
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except ImportError: rss=None
    args.output.write_text(json.dumps({'python':sys.version,'numpy':np.__version__,'platform':platform.platform(),
          'peak_rss_native_units':rss,'rows':rows},indent=2))

if __name__=='__main__': main()
