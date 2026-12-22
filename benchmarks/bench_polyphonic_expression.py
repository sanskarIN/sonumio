"""Absolute CPU/clock benchmarks for expressive + adaptive DSP.

Runs with no output I/O and no WAV encoding in the timed loop. This is an
offline renderer benchmark; these numbers cannot establish realtime deadlines.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

from sonumio.audio_core.polyphonic_synthesis import Note, Settings, PolyphonicRenderer
from sonumio.audio_core.polyphonic_pitch import PitchPoint
from sonumio.audio_core.polyphonic_expression import ExpressionPoint

RATE=48000
VOICE_COUNTS=(1,8,16,32,64)


def workload(voices:int,dense:bool):
    scores=[]
    for section in range(3 if dense else 1):
        onset=section*4000 if dense else 0
        gate=3600 if dense else 12000
        for i in range(voices):
            scores.append(Note(f'{section}-{i}',onset,onset+gate,40+i%40,100,'keys',
                pan=(i%9-4)/4,vibrato_depth=.007 if i%2 else 0.,
                pitch_curve=(PitchPoint(0,-300),PitchPoint(gate//2,450),PitchPoint(gate,-100)),
                expression_curve=(ExpressionPoint(0,.30),ExpressionPoint(gate//2,1.),
                                  ExpressionPoint(gate,.45))))
    return scores


def main(argv=None):
    ap=argparse.ArgumentParser()
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--repeats',type=int,default=5)
    args=ap.parse_args(argv)
    if not 2<=args.repeats<=20: ap.error('--repeats must be 2..20')
    try:
        cpu_name=next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                       if line.startswith('model name')),None)
    except OSError: cpu_name=None
    results=[]
    for mode in ('conservative','adaptive'):
        for dense in (False,True):
            for voices in VOICE_COUNTS:
                notes=workload(voices,dense)
                settings=Settings(RATE,2,voices,seed=289,gain_mode='score',bandlimit_mode=mode)
                wall=[];cpu=[];prepares=[]
                for trial in range(args.repeats+1):
                    start=time.perf_counter()
                    renderer=PolyphonicRenderer(notes,settings)
                    prep=time.perf_counter()-start
                    start=time.perf_counter(); process=time.process_time()
                    for block in renderer.blocks(1024):
                        if not np.isfinite(block).all(): raise RuntimeError('invalid render')
                    run=time.perf_counter()-start; cpu_run=time.process_time()-process
                    if trial:
                        wall.append(run);cpu.append(cpu_run);prepares.append(prep)
                duration=renderer.frames/RATE
                results.append({'mode':mode,'workload':'dense' if dense else 'sustained',
                    'voices':voices,'notes':len(notes),'duration_seconds':duration,
                    'synthesis_wall_seconds':wall,'synthesis_cpu_seconds':cpu,
                    'setup_wall_seconds':prepares,'wall_median_seconds':statistics.median(wall),
                    'wall_min_seconds':min(wall),'wall_max_seconds':max(wall),
                    'wall_mean_seconds':statistics.mean(wall),
                    'cpu_median_seconds':statistics.median(cpu),
                    'throughput_audio_seconds_per_wall_second':duration/statistics.median(wall),
                    'peak':renderer.stats.peak,'clipping':renderer.stats.clipping})
    try:
        import resource
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except ImportError: rss=None
    description={ 'test':'absolute offline DSP CPU throughput, no baseline release speedup',
        'python':sys.version,'numpy':np.__version__,'platform':platform.platform(),
        'cpu_model':cpu_name,'cpu_logical_count':os.cpu_count(),
        'sample_rate':RATE,'channels':2,'method':'repeat once for warmup; synthesis timing excludes construction and WAV I/O',
        'block_frames':1024,'repeats':args.repeats,
        'peak_process_rss_linux_kib_else_native_units':rss,
        'realtime_callback_percentiles':'not applicable: offline-only renderer',
        'workload_sha256':hashlib.sha256(repr([workload(k,False) for k in VOICE_COUNTS]).encode()).hexdigest(),
        'results':results}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(description,indent=2,allow_nan=False)+'\n')


if __name__=='__main__': main()
