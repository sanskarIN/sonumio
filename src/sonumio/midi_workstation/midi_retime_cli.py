"""Explicit, offline PPQN/SMPTE-to-PPQN conversion with audited publication."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .contracts import MidiIntegrityError,MidiWorkstationError,read_regular_file
from .midi_retime import (
    MAX_RETIME_PLAN_BYTES,decode_retime_plan,retime_midi,
)
from .publish import PublicationOptions,_distinct,publish_bytes
from .smf import read_smf


def make_parser():
    parser=argparse.ArgumentParser(prog='sonumio-midi-retime',
           description='Exact-rational MIDI clock remapping without hardware playback')
    sub=parser.add_subparsers(dest='action',required=True)
    for action in ('plan','apply'):
        cmd=sub.add_parser(action,help='Validate and compute no-write receipt'
                           if action=='plan' else 'Publish a complete retimed MIDI')
        cmd.add_argument('source',type=Path)
        cmd.add_argument('--source-sha256')
        cmd.add_argument('--plan',type=Path,required=True)
        cmd.add_argument('--plan-sha256')
        if action=='apply':
            cmd.add_argument('--output',type=Path,required=True)
            cmd.add_argument('--output-sha256')
            cmd.add_argument('--previous-sha256')
            cmd.add_argument('--overwrite',action='store_true')
            cmd.add_argument('--create-parent',action='store_true')
    return parser


def _load(args):
    _distinct(args.source,args.plan)
    source=read_smf(args.source,expected_sha256=args.source_sha256)
    raw=read_regular_file(args.plan,limit=MAX_RETIME_PLAN_BYTES,
                          expected_sha256=args.plan_sha256)
    plan=decode_retime_plan(raw.content)
    if source.sha256!=plan.source_sha256:
        raise MidiIntegrityError('Retime plan references stale source MIDI')
    return source,raw,plan


def _plan(args):
    source,raw,plan=_load(args)
    result=retime_midi(source,plan)
    return {'protocol':'sonumio-midi-retime-plan-cli-v1',
           'source_sha256':source.sha256,'plan_sha256':raw.sha256,
           'receipt':result.receipt.as_dict(),
           'file_published':False,'source_unchanged':True}


def _apply(args):
    _distinct(args.source,args.output)
    _distinct(args.plan,args.output)
    source,raw,plan=_load(args)
    result=retime_midi(source,plan)
    _distinct(args.source,args.output)
    _distinct(args.plan,args.output)
    output=publish_bytes(args.output,result.encoded,PublicationOptions(
        overwrite=args.overwrite,create_parent=args.create_parent,
        expected_sha256=args.output_sha256,
        expected_previous_sha256=args.previous_sha256,
    ),input_path=args.source,expected_extension='.mid')
    if output.output_sha256!=result.receipt.output_sha256:
        raise MidiIntegrityError('Retimed MIDI publication differs from verified content')
    return {'protocol':'sonumio-midi-retime-apply-cli-v1',
           'source_sha256':source.sha256,'plan_sha256':raw.sha256,
           'receipt':result.receipt.as_dict(),
           'publication':output.as_dict(),
           'source_unchanged':True,'remote_publication':False}


def main(argv=None):
    args=make_parser().parse_args(argv)
    try:
        result={'plan':_plan,'apply':_apply}[args.action](args)
        text=json.dumps(result,sort_keys=True,allow_nan=False,ensure_ascii=True)
    except (MidiWorkstationError,OSError,OverflowError,RecursionError) as exc:
        print('Sonumio retime: '+str(exc),file=sys.stderr)
        return 2
    print(text)
    return 0


if __name__=='__main__':raise SystemExit(main())
