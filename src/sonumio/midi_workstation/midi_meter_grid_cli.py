"""Read-only exact MIDI bar/beat navigation and score-clock compatibility audit."""
from __future__ import annotations
import argparse
import json
from fractions import Fraction
from pathlib import Path
import sys

from .contracts import MidiWorkstationError,read_regular_file,MAX_MIDI_BYTES
from .midi_meter_grid import build_musical_grid,compare_grid_positions
from .smf import read_smf
from .publish import _distinct,PublicationOptions,publish_bytes


def make_parser():
    parser=argparse.ArgumentParser(prog='sonumio-midi-meter-grid')
    sub=parser.add_subparsers(dest='command',required=True)
    for name in ('inspect','bars','locate','snap','compare'):
        cmd=sub.add_parser(name)
        cmd.add_argument('source',type=Path)
        cmd.add_argument('--source-sha256')
        cmd.add_argument('--track',type=int)
        if name=='bars':
            cmd.add_argument('--first',type=int,default=1)
            cmd.add_argument('--limit',type=int,default=64)
        if name in ('locate','snap'):
            cmd.add_argument('--tick',type=int,required=True)
        if name=='snap':
            cmd.add_argument('--unit',choices=('bar','beat'),default='beat')
            cmd.add_argument('--rounding',choices=('floor','nearest','ceil'),default='nearest')
        if name=='compare':
            cmd.add_argument('--other',required=True,type=Path)
            cmd.add_argument('--other-sha256')
            cmd.add_argument('--ticks',type=int,nargs='+',required=True)
        cmd.add_argument('--json-output',type=Path)
        cmd.add_argument('--output-sha256')
        cmd.add_argument('--overwrite',action='store_true')
        cmd.add_argument('--create-parent',action='store_true')
    return parser


def operation(args):
    snap=read_smf(args.source,expected_sha256=args.source_sha256)
    grid=build_musical_grid(snap,track=args.track)
    if args.command=='inspect':
        result=grid.statistics()
    elif args.command=='bars':
        result=grid.list_bars(first=args.first,limit=args.limit)
    elif args.command=='locate':
        location=grid.at_tick(args.tick)
        result={'protocol':'sonumio-midi-meter-locate-cli-v1',
                'source_sha256':snap.sha256,'tick':args.tick,
                'location':location.as_dict(),'file_published':False}
    elif args.command=='snap':
        chosen=grid.nearest_boundary(args.tick,unit=args.unit,rounding=args.rounding)
        result={'protocol':'sonumio-midi-meter-snap-cli-v1',
                'source_sha256':snap.sha256,'original_tick':args.tick,
                'snapped_tick':chosen,'shift_ticks':chosen-args.tick,
                'unit':args.unit,'rounding':args.rounding,
                'file_published':False}
    else:
        _distinct(args.source,args.other)
        compare=read_smf(args.other,expected_sha256=args.other_sha256)
        other=build_musical_grid(compare,track=args.track)
        result=compare_grid_positions(grid,other,tuple(args.ticks))
    if args.json_output is not None:
        _distinct(args.source,args.json_output)
        if args.command=='compare':_distinct(args.other,args.json_output)
        raw=json.dumps(result,sort_keys=True,ensure_ascii=True,
                       allow_nan=False,separators=(',',':')).encode('utf-8')
        published=publish_bytes(args.json_output,raw,PublicationOptions(
            overwrite=args.overwrite,create_parent=args.create_parent,
            expected_sha256=args.output_sha256),input_path=args.source,
            expected_extension='.json')
        return {'protocol':'sonumio-midi-meter-grid-publication-v1',
                'inspection':result,'publication':published.as_dict(),
                'input_unchanged':True}
    if args.output_sha256 is not None:
        raise MidiWorkstationError('Output digest requires explicit --json-output')
    return result


def main(argv=None):
    args=make_parser().parse_args(argv)
    try:
        report=operation(args)
        text=json.dumps(report,sort_keys=True,ensure_ascii=True,allow_nan=False)
    except (MidiWorkstationError,OSError,OverflowError,RecursionError) as exc:
        print('Sonumio meter grid: '+str(exc),file=sys.stderr)
        return 2
    print(text)
    return 0


if __name__=='__main__':raise SystemExit(main())
