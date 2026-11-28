"""Three complete source MIDI files to one reviewed, exact-replayed revision."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .contracts import MidiIntegrityError,MidiWorkstationError
from .midi_semantic_diff import SemanticDiffOptions
from .midi_threeway import ThreeWayOptions,merge_midi_revisions
from .publish import PublicationOptions,publish_bytes,_distinct
from .smf import read_smf


def make_parser():
    parser=argparse.ArgumentParser(prog='sonumio-midi-threeway')
    sub=parser.add_subparsers(dest='action',required=True)
    for name in ('inspect','merge'):
        cmd=sub.add_parser(name)
        cmd.add_argument('base',type=Path)
        cmd.add_argument('left',type=Path)
        cmd.add_argument('right',type=Path)
        cmd.add_argument('--base-sha256')
        cmd.add_argument('--left-sha256')
        cmd.add_argument('--right-sha256')
        cmd.add_argument('--allow-conductor-edits',action='store_true')
        cmd.add_argument('--allow-sysex-edits',action='store_true')
        cmd.add_argument('--allow-stateful-controller-edits',action='store_true')
        cmd.add_argument('--no-deduplicate-identical-edits',action='store_true')
        cmd.add_argument('--maximum-operations',type=int,default=1024)
        if name=='merge':
            cmd.add_argument('--output',required=True,type=Path)
            cmd.add_argument('--output-sha256')
            cmd.add_argument('--previous-sha256')
            cmd.add_argument('--overwrite',action='store_true')
            cmd.add_argument('--create-parent',action='store_true')
    return parser


def _merge(args):
    for a,b in ((args.base,args.left),(args.base,args.right),(args.left,args.right)):
        _distinct(a,b)
    base=read_smf(args.base,expected_sha256=args.base_sha256)
    left=read_smf(args.left,expected_sha256=args.left_sha256)
    right=read_smf(args.right,expected_sha256=args.right_sha256)
    policies=ThreeWayOptions(SemanticDiffOptions(
          allow_conductor_edits=args.allow_conductor_edits,
          allow_sysex_edits=args.allow_sysex_edits,
          allow_stateful_controller_edits=args.allow_stateful_controller_edits,
          maximum_operations=args.maximum_operations),
          not args.no_deduplicate_identical_edits,args.maximum_operations)
    result=merge_midi_revisions(base,left,right,policies)
    if args.action=='inspect':
        return {'protocol':'sonumio-midi-threeway-inspection-v1',
                'receipt':result.report.as_dict(),'file_published':False}
    for src in (args.base,args.left,args.right):_distinct(src,args.output)
    published=publish_bytes(args.output,result.encoded,PublicationOptions(
       overwrite=args.overwrite,create_parent=args.create_parent,
       expected_sha256=args.output_sha256,
       expected_previous_sha256=args.previous_sha256),
       input_path=args.base,expected_extension='.mid')
    if published.output_sha256!=result.report.output_sha256:
        raise MidiIntegrityError('Published MIDI merge differs from validated merged revision')
    return {'protocol':'sonumio-midi-threeway-merge-v1',
            'receipt':result.report.as_dict(),
            'publication':published.as_dict(),'all_sources_unchanged':True}


def main(argv=None):
    args=make_parser().parse_args(argv)
    try:report=_merge(args)
    except (MidiWorkstationError,OSError,OverflowError,RecursionError) as exc:
        print('Sonumio threeway: '+str(exc),file=sys.stderr)
        return 2
    print(json.dumps(report,sort_keys=True,ensure_ascii=True,allow_nan=False))
    return 0


if __name__=='__main__':raise SystemExit(main())
