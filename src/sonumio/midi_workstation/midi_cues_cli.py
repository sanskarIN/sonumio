"""Local read-only cue review and atomic source-pinned marker editing."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

from .contracts import MidiIntegrityError,MidiWorkstationError,read_regular_file
from .midi_cues import MAX_CUE_PLAN_BYTES,decode_cue_plan,inspect_cues,cue_sections,apply_cue_plan
from .publish import PublicationOptions,publish_bytes,_distinct
from .smf import read_smf


def make_parser():
    parser=argparse.ArgumentParser(prog='sonumio-midi-rehearsal-cues')
    sub=parser.add_subparsers(dest='action',required=True)
    for action in ('inspect','sections','plan','apply'):
        cmd=sub.add_parser(action)
        cmd.add_argument('source',type=Path)
        cmd.add_argument('--source-sha256')
        if action in ('inspect','sections'):
            cmd.add_argument('--include-labels',action='store_true')
            if action=='inspect':
                cmd.add_argument('--first',type=int,default=0)
                cmd.add_argument('--limit',type=int,default=128)
                cmd.add_argument('--no-bar-positions',action='store_true')
        else:
            cmd.add_argument('--cue-plan',type=Path,required=True)
            cmd.add_argument('--cue-plan-sha256')
            if action=='apply':
                cmd.add_argument('--output',required=True,type=Path)
                cmd.add_argument('--output-sha256')
                cmd.add_argument('--previous-sha256')
                cmd.add_argument('--overwrite',action='store_true')
                cmd.add_argument('--create-parent',action='store_true')
    return parser


def _execute(args):
    source=read_smf(args.source,expected_sha256=args.source_sha256)
    if args.action=='inspect':
        return inspect_cues(source,include_labels=args.include_labels,
            first=args.first,limit=args.limit,
            include_bar_positions=not args.no_bar_positions)
    if args.action=='sections':
        return cue_sections(source,include_labels=args.include_labels)
    _distinct(args.source,args.cue_plan)
    plan_raw=read_regular_file(args.cue_plan,limit=MAX_CUE_PLAN_BYTES,
                               expected_sha256=args.cue_plan_sha256)
    plan=decode_cue_plan(plan_raw.content)
    out,report=apply_cue_plan(source,plan)
    if args.action=='plan':
        return {'protocol':'sonumio-midi-rehearsal-cues-preflight-v1',
                'receipt':report,'output_published':False}
    _distinct(args.source,args.output)
    _distinct(args.cue_plan,args.output)
    published=publish_bytes(args.output,out.encoded,PublicationOptions(
      overwrite=args.overwrite,create_parent=args.create_parent,
      expected_sha256=args.output_sha256,
      expected_previous_sha256=args.previous_sha256,
    ),input_path=args.source,expected_extension='.mid')
    if published.output_sha256!=report['output_sha256']:
        raise MidiIntegrityError('Published MIDI cues changed after validation')
    return {'protocol':'sonumio-midi-rehearsal-cues-apply-v1',
           'receipt':report,'publication':published.as_dict(),
           'source_unchanged':True,'remote_publication':False}


def main(argv=None):
    args=make_parser().parse_args(argv)
    try:payload=_execute(args)
    except (MidiWorkstationError,OSError,OverflowError,RecursionError) as exc:
        print('Sonumio rehearsal cues: '+str(exc),file=sys.stderr)
        return 2
    print(json.dumps(payload,sort_keys=True,ensure_ascii=True,allow_nan=False))
    return 0


if __name__=='__main__':raise SystemExit(main())
