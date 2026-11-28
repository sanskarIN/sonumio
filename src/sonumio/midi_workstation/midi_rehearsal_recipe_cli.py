"""All-or-nothing local MIDI rehearsal recipe CLI and source-bound receipts."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

from .contracts import MidiIntegrityError,MidiWorkstationError,read_regular_file
from .midi_rehearsal_recipe import MAX_RECIPE_BYTES,decode_rehearsal_recipe,rehearse_midi
from .publish import PublicationOptions,publish_bytes,_distinct
from .smf import read_smf


def make_parser():
    parser=argparse.ArgumentParser(prog='sonumio-midi-rehearsal')
    sub=parser.add_subparsers(dest='action',required=True)
    for name in ('inspect','render'):
        cmd=sub.add_parser(name)
        cmd.add_argument('source',type=Path)
        cmd.add_argument('--source-sha256')
        cmd.add_argument('--recipe',required=True,type=Path)
        cmd.add_argument('--recipe-sha256')
        if name=='render':
            cmd.add_argument('--output',required=True,type=Path)
            cmd.add_argument('--output-sha256')
            cmd.add_argument('--previous-sha256')
            cmd.add_argument('--overwrite',action='store_true')
            cmd.add_argument('--create-parent',action='store_true')
    return parser


def _run(args):
    _distinct(args.source,args.recipe)
    source=read_smf(args.source,expected_sha256=args.source_sha256)
    saved=read_regular_file(args.recipe,limit=MAX_RECIPE_BYTES,
                            expected_sha256=args.recipe_sha256)
    recipe=decode_rehearsal_recipe(saved.content)
    result=rehearse_midi(source,recipe)
    if args.action=='inspect':
        return {'protocol':'sonumio-midi-rehearsal-preflight-v1',
                'receipt':result.receipt,'output_published':False}
    _distinct(args.source,args.output)
    _distinct(args.recipe,args.output)
    published=publish_bytes(args.output,result.encoded,PublicationOptions(
       overwrite=args.overwrite,create_parent=args.create_parent,
       expected_sha256=args.output_sha256,
       expected_previous_sha256=args.previous_sha256),
       input_path=args.source,expected_extension='.mid')
    if published.output_sha256!=result.receipt['output_sha256']:
        raise MidiIntegrityError('Published rehearsal differs from in-memory transaction')
    return {'protocol':'sonumio-midi-rehearsal-render-cli-v1',
            'receipt':result.receipt,'publication':published.as_dict(),
            'source_unchanged':True,'remote_publication':False}


def main(argv=None):
    args=make_parser().parse_args(argv)
    try:result=_run(args)
    except (MidiWorkstationError,OSError,OverflowError,RecursionError) as exc:
        print('Sonumio rehearsal: '+str(exc),file=sys.stderr)
        return 2
    print(json.dumps(result,sort_keys=True,ensure_ascii=True,allow_nan=False))
    return 0


if __name__=='__main__':raise SystemExit(main())
