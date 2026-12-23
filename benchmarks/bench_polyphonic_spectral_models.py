"""Repeatable offline benchmarks for Sonumio's polyphonic DSP lane.

The same checkout-independent harness also runs against the pre-change
engine: set PYTHONPATH to that checkout's src and select --suite legacy.
No file decoding, WAV encoding or analysis is included in timed loops.
"""

import argparse
import hashlib
import json
import os
import platform
import statistics
import time
from pathlib import Path

import numpy as np

from sonumio.audio_core.polyphonic_synthesis import Note, PolyphonicRenderer, Settings, SynthesisError


def workload(instruments, rate, count):
    # Dense but staggered onsets; three useful registers and stereo positions.
    return [
        Note(
            f'voice-{i}', (i % 8)*rate//1600, rate//5+(i % 11)*rate//1600,
            44+i % 30, 86+i % 42, instruments[i % len(instruments)],
            (i % 13-6)/6, vibrato_depth=.006 if i % 2 else 0.,
        )
        for i in range(count)
    ]


def process(notes, settings, block_frames, repeats):
    setup_ns, wall_ns, cpu_ns = [], [], []
    for iteration in range(repeats+1):
        start = time.perf_counter_ns()
        renderer = PolyphonicRenderer(notes, settings)
        prepared = time.perf_counter_ns()
        cstart = time.process_time_ns()
        for _ in renderer.blocks(block_frames):
            pass
        end = time.perf_counter_ns()
        cpu = time.process_time_ns()-cstart
        if iteration:
            setup_ns.append(prepared-start)
            wall_ns.append(end-prepared)
            cpu_ns.append(cpu)

    # Untimed functional qualification; retain only the current buffer.
    renderer = PolyphonicRenderer(notes, settings)
    digest = hashlib.sha256()
    for block in renderer.blocks(block_frames):
        if not np.isfinite(block).all():
            raise RuntimeError('the synthesis workload produced non-finite samples')
        digest.update(block.astype('<f8', copy=False).tobytes())
    if renderer.stats.clipping or renderer.stats.peak_active != len(notes):
        raise RuntimeError('the synthesis workload clipped or did not reach its specified polyphony')
    return {
        'voices': len(notes), 'sample_rate': settings.sample_rate,
        'audio_seconds': renderer.frames/settings.sample_rate,
        'samples_sha256_le_f64': digest.hexdigest(),
        'elapsed_synthesis_ns': wall_ns, 'cpu_synthesis_ns': cpu_ns,
        'setup_ns': setup_ns, 'median_setup_ns': statistics.median(setup_ns),
        'median_synthesis_ns': statistics.median(wall_ns),
        'offline_audio_seconds_per_wall_second': (
            renderer.frames/settings.sample_rate / (statistics.median(wall_ns)*1e-9)
        ),
        'signal_statistics': renderer.stats.summary(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--suite', choices=['legacy', 'spectral'], required=True)
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--block', type=int, default=1024)
    ap.add_argument('--source-label', required=True, help='Exact source commit or candidate patch digest')
    args = ap.parse_args()
    if not 2 <= args.repeats <= 20 or not 1 <= args.block <= 16384:
        ap.error('expected 2..20 repeats and block size 1..16384')
    sets = (
        (('legacy', ('keys', 'pluck', 'pad', 'sine')),) if args.suite == 'legacy' else
        (('fm', ('fm_keys',)), ('modal', ('bell',)), ('combined', ('fm_keys', 'bell')))
    )
    rows = []
    for rate in (24000, 48000, 96000):
        for scenario, instruments in sets:
            for count in (8, 16, 32, 64, 128, 256):
                notes = workload(instruments, rate, count)
                settings = None
                try:
                    settings = Settings(rate, 2, count, seed=839, gain_mode='score')
                except SynthesisError as exc:
                    rows.append({'sample_rate': rate, 'voices': count, 'model': scenario,
                                 'status': 'rejected-by-settings', 'error': str(exc)})
                if settings is not None:
                    rows.append({'model': scenario, 'status': 'rendered',
                                 **process(notes, settings, args.block, args.repeats)})
    try:
        import resource
        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except ImportError:
        peak_rss = None
    try:
        cpu = next(
            line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
            if line.startswith('model name')
        )
    except (OSError, StopIteration):
        cpu = None
    args.output.write_text(json.dumps({
        'source': args.source_label, 'suite': args.suite, 'block_frames': args.block,
        'repeats': args.repeats, 'warmups': 1, 'python': platform.python_version(),
        'numpy': np.__version__, 'platform': platform.platform(), 'cpu': cpu,
        'logical_cpus_visible': os.cpu_count(), 'peak_rss_linux_kib_else_native_units': peak_rss,
        'workload': 'deterministic dense stereo notes; elapsed excludes setup, validation and WAV I/O',
        'results': rows,
    }, indent=2, allow_nan=False)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
