"""Review symbolic harmonic evidence on exact MIDI measures without audio."""
from __future__ import annotations
import argparse
from hashlib import sha256 as _sha256
import json
from pathlib import Path
import sys

from .contracts import MidiIntegrityError,MidiWorkstationError
from .midi_harmonic_timeline import HarmonicTimelineOptions,analyze_harmonic_timeline
from .publish import PublicationOptions,publish_bytes,_distinct
from .smf import read_smf


def make_parser():
    parser=argparse.ArgumentParser(prog='sonumio-midi-harmonic-timeline')
    parser.add_argument('source',type=Path)
    parser.add_argument('--source-sha256')
    parser.add_argument('--track',type=int)
    parser.add_argument('--channel',type=int)
    parser.add_argument('--first-bar',type=int,default=1)
    parser.add_argument('--maximum-bars',type=int,default=64)
    parser.add_argument('--candidates',type=int,default=3)
    parser.add_argument('--minimum-distinct-pitches',type=int,default=3)
    parser.add_argument('--audible-notes',action='store_true')
    parser.add_argument('--qualities',nargs='+',default=['major','minor','diminished','dominant7'])
    parser.add_argument('--json-output',type=Path)
    parser.add_argument('--output-sha256')
    parser.add_argument('--previous-sha256')
    parser.add_argument('--overwrite',action='store_true')
    parser.add_argument('--create-parent',action='store_true')
    return parser


def _run(args):
    source=read_smf(args.source,expected_sha256=args.source_sha256)
    options=HarmonicTimelineOptions(
        track=args.track,channel=args.channel,first_bar=args.first_bar,
        maximum_bars=args.maximum_bars,candidates=args.candidates,
        minimum_distinct_pitches=args.minimum_distinct_pitches,
        audible_notes=args.audible_notes,qualities=tuple(args.qualities))
    report=analyze_harmonic_timeline(source,options).as_dict()
    if args.json_output is None:
        if args.output_sha256 or args.previous_sha256:
            raise MidiWorkstationError('Output pin requires an explicit JSON destination')
        return report
    _distinct(args.source,args.json_output)
    raw=json.dumps(report,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')
    result=publish_bytes(args.json_output,raw,PublicationOptions(
        overwrite=args.overwrite,create_parent=args.create_parent,
        expected_sha256=args.output_sha256,
        expected_previous_sha256=args.previous_sha256),
        input_path=args.source,expected_extension='.json')
    if result.output_sha256!=_sha256(raw).hexdigest():
        raise MidiIntegrityError('Published harmonic report differs from computed result')
    return {'protocol':'sonumio-midi-harmonic-publication-v1',
            'inspection':report,'publication':result.as_dict(),
            'source_file_modified':False,'remote_publication':False}


def main(argv=None):
    args=make_parser().parse_args(argv)
    try:obj=_run(args)
    except (MidiWorkstationError,OSError,OverflowError,RecursionError) as exc:
        print('Sonumio harmonic timeline: '+str(exc),file=sys.stderr)
        return 2
    print(json.dumps(obj,sort_keys=True,ensure_ascii=True,allow_nan=False))
    return 0


if __name__=='__main__':raise SystemExit(main())
