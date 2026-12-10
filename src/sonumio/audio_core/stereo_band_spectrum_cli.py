"""Read one SHA-pinned PCM WAV and evaluate frequency-dependent stereo fold-down."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .stereo_band_spectrum import (
    StereoBandPlan, StereoBandLimits, inspect_verified_stereo_bands,
)


def main(argv:list[str]|None=None)->int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path,help='Canonical 48 kHz stereo PCM WAV')
    parser.add_argument('--expected-sha256',help='Optional trusted full-file SHA-256 pin')
    parser.add_argument('--fft-frames',type=int,default=1024)
    parser.add_argument('--hop-frames',type=int,default=512)
    parser.add_argument('--packet-frames',type=int,default=8192)
    parser.add_argument('--include-partial-tail',action='store_true',
                        help='Also analyze the remaining final samples in a zero-padded window')
    parser.add_argument('--min-mono-retention',type=float)
    parser.add_argument('--min-coherence',type=float)
    parser.add_argument('--min-band-rms',type=float,default=.0001)
    parser.add_argument('--fail-on-warnings',action='store_true')
    args=parser.parse_args(argv)
    try:
        result=inspect_verified_stereo_bands(
            args.input,expected_sha256=args.expected_sha256,
            packet_frames=args.packet_frames,
            plan=StereoBandPlan(fft_frames=args.fft_frames,
                                hop_frames=args.hop_frames,
                                include_partial_tail=args.include_partial_tail),
            limits=StereoBandLimits(args.min_mono_retention,args.min_coherence,
                                    args.min_band_rms),
        )
        payload=json.dumps(result.as_dict(),sort_keys=True,allow_nan=False)
    except (OSError,ValueError,TypeError,RuntimeError) as exc:
        print('Sonumio stereo band inspection: '+str(exc),file=sys.stderr)
        return 2
    print(payload)
    return 1 if args.fail_on_warnings and not result.passed else 0


if __name__=='__main__':
    raise SystemExit(main())
