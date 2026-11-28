"""Checksum-pinned offline MIDI format-0/1 track-routing command line."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .contracts import MidiIntegrityError,MidiWorkstationError,read_regular_file
from .midi_track_router import (
    MAX_ROUTING_PLAN_BYTES,decode_track_route_plan,route_midi_tracks,
)
from .publish import PublicationOptions,_distinct,publish_bytes
from .smf import read_smf


def make_parser():
    parser=argparse.ArgumentParser(prog='sonumio-midi-track-router',
        description='Atomic exact-event MIDI channel split/merge with audit')
    sub=parser.add_subparsers(dest='action',required=True)
    for name in ('plan','apply'):
        cmd=sub.add_parser(name)
        cmd.add_argument('source',type=Path)
        cmd.add_argument('--source-sha256')
        cmd.add_argument('--route-plan',required=True,type=Path)
        cmd.add_argument('--plan-sha256')
        if name=='apply':
            cmd.add_argument('--output',required=True,type=Path)
            cmd.add_argument('--output-sha256')
            cmd.add_argument('--previous-sha256')
            cmd.add_argument('--overwrite',action='store_true')
            cmd.add_argument('--create-parent',action='store_true')
    return parser


def _load(args):
    _distinct(args.source,args.route_plan)
    src=read_smf(args.source,expected_sha256=args.source_sha256)
    raw=read_regular_file(args.route_plan,limit=MAX_ROUTING_PLAN_BYTES,
                          expected_sha256=args.plan_sha256)
    plan=decode_track_route_plan(raw.content)
    if src.sha256!=plan.source_sha256:
        raise MidiIntegrityError('Routing plan pins an obsolete MIDI input')
    return src,raw,plan


def _plan(args):
    src,raw,plan=_load(args)
    result=route_midi_tracks(src,plan)
    return {'protocol':'sonumio-midi-track-routing-plan-cli-v1',
       'source_sha256':src.sha256,'plan_sha256':raw.sha256,
       'receipt':result.receipt.as_dict(),
       'file_published':False,'original_unchanged':True}


def _apply(args):
    _distinct(args.source,args.output)
    _distinct(args.route_plan,args.output)
    src,raw,plan=_load(args)
    result=route_midi_tracks(src,plan)
    _distinct(args.source,args.output)
    _distinct(args.route_plan,args.output)
    publication=publish_bytes(args.output,result.encoded,PublicationOptions(
        overwrite=args.overwrite,create_parent=args.create_parent,
        expected_sha256=args.output_sha256,
        expected_previous_sha256=args.previous_sha256,
    ),input_path=args.source,expected_extension='.mid')
    if publication.output_sha256!=result.receipt.output_sha256:
        raise MidiIntegrityError('Published MIDI differs from routing verification')
    return {'protocol':'sonumio-midi-track-routing-apply-cli-v1',
       'source_sha256':src.sha256,'plan_sha256':raw.sha256,
       'receipt':result.receipt.as_dict(),
       'publication':publication.as_dict(),
       'original_unchanged':True,'remote_publication':False}


def main(argv=None):
    args=make_parser().parse_args(argv)
    try:
        report={'plan':_plan,'apply':_apply}[args.action](args)
        encoded=json.dumps(report,sort_keys=True,ensure_ascii=True,allow_nan=False)
    except (MidiWorkstationError,OSError,OverflowError,RecursionError) as exc:
        print('Sonumio track router: '+str(exc),file=sys.stderr)
        return 2
    print(encoded)
    return 0


if __name__=='__main__':raise SystemExit(main())
