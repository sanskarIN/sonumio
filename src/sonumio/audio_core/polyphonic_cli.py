"""Standalone qualification entry point for Sonumio's one polyphonic DSP engine.

This module is intentionally an additional way to exercise the SAME renderer,
not a second synthesizer or a replacement for sonumio-instrument integration.
Use `python -m sonumio.audio_core.polyphonic_cli --help` before integration.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import sys
import tempfile

from .polyphonic_synthesis import MAX_BLOCK, SynthesisError
from .polyphonic_synthesis_io import MAX_PLAN_BYTES, parse_plan, render_wav


def _read_score(path: Path) -> bytes:
    """Take a bounded regular-file snapshot; reject symlinks and changes."""
    if path.is_symlink() or not path.is_file():
        raise SynthesisError('score must be a regular non-symlink file')
    flags = os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0)
    fd=os.open(path,flags)
    with os.fdopen(fd,'rb') as source:
        before=os.fstat(source.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_size>MAX_PLAN_BYTES:
            raise SynthesisError('invalid or oversized score file')
        raw=source.read(MAX_PLAN_BYTES+1)
        after=os.fstat(source.fileno())
        if ((before.st_size,before.st_mtime_ns,before.st_ctime_ns) !=
                (after.st_size,after.st_mtime_ns,after.st_ctime_ns) or
                len(raw)!=before.st_size):
            raise SynthesisError('score file changed during snapshot')
    return raw


def _publish(destination: Path, data: bytes, *, overwrite: bool):
    """Atomic visibility through same-directory temp file and hard-link/replace.

    This does not promise power-fail durability on every filesystem, and the
    destination parent must exist. For --overwrite, existing symlinks are
    replaced as directory entries, never followed. For no-overwrite, os.link
    ensures no data is silently replaced during a race.
    """
    if destination.suffix.lower() != '.wav' or destination.is_symlink():
        raise SynthesisError('destination must be a non-symlink .wav path')
    if not destination.parent.is_dir():
        raise SynthesisError('destination parent directory does not exist')
    fd, temp = tempfile.mkstemp(prefix='.sonumio-poly-',suffix='.tmp',dir=destination.parent)
    try:
        with os.fdopen(fd,'wb') as out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        if overwrite:
            if destination.is_symlink():
                raise SynthesisError('destination became a symlink')
            os.replace(temp,destination)
        else:
            os.link(temp,destination)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def main(argv=None) -> int:
    parser=argparse.ArgumentParser(description='Original, deterministic polyphonic DSP (not AI inference)')
    parser.add_argument('plan',type=Path,help='bounded sonumio-polyphonic-score-v1 JSON')
    parser.add_argument('--output',type=Path,required=True,help='destination WAV')
    parser.add_argument('--overwrite',action='store_true')
    parser.add_argument('--block-frames',type=int,default=4096)
    parser.add_argument('--expected-output-sha256')
    args=parser.parse_args(argv)
    try:
        if not 1<=args.block_frames<=MAX_BLOCK:
            raise SynthesisError('block-frames must be between 1 and 16384')
        if args.expected_output_sha256 is not None and not re.fullmatch(r'[0-9a-f]{64}',args.expected_output_sha256):
            raise SynthesisError('expected SHA-256 must be 64 lowercase hexadecimal digits')
        if args.plan.resolve()==args.output.resolve():
            raise SynthesisError('source score and WAV destination must be different')
        raw=_read_score(args.plan)
        data, report=render_wav(parse_plan(raw), args.block_frames)
        if args.expected_output_sha256 is not None and report['sha256']!=args.expected_output_sha256:
            raise SynthesisError('rendered WAV SHA-256 does not match expected digest')
        _publish(args.output, data,overwrite=args.overwrite)
        print(json.dumps({**report,'score_sha256':sha256(raw).hexdigest(),
                          'output':str(args.output)},sort_keys=True,allow_nan=False))
        return 0
    except (SynthesisError,OSError,OverflowError) as exc:
        print(f'polyphonic DSP failed: {exc}',file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
