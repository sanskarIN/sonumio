"""Explicit local MIDI tempo/meter/key-signature edits with review-first CLI.

Conductor edits never silently move notes, retime audio, import plugins, or
write outside the requested destination. Preflight returns the *exact* new
MIDI SHA256 and the clock change without writing an artifact.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .contracts import MidiIntegrityError,MidiWorkstationError,read_regular_file
from .midi_conductor import (
    MAX_CONDUCTOR_PLAN_BYTES,decode_conductor_plan,
    edit_conductor,conductor_inspection,
)
from .publish import PublicationOptions,_distinct,publish_bytes
from .smf import read_smf


def make_parser():
    parser=argparse.ArgumentParser(prog='sonumio-midi-conductor',
                description='Source-pinned explicit conductor metadata operations')
    sub=parser.add_subparsers(dest='action',required=True)
    inspect=sub.add_parser('inspect',help='Read MIDI tempo, meter, key metadata')
    inspect.add_argument('source',type=Path)
    inspect.add_argument('--source-sha256')
    inspect.add_argument('--track',type=int)
    for action in ('plan','apply'):
        cmd=sub.add_parser(action,help='Audit edit without writing' if action=='plan'
                           else 'Publish one edited MIDI file')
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


def _read(args):
    source=read_smf(args.source,expected_sha256=args.source_sha256)
    plan=read_regular_file(args.plan,limit=MAX_CONDUCTOR_PLAN_BYTES,
                           expected_sha256=args.plan_sha256)
    _distinct(args.source,args.plan)
    parsed=decode_conductor_plan(plan.content)
    if parsed.source_sha256!=source.sha256:
        raise MidiIntegrityError('Conductor edit plan references stale MIDI input')
    return source,plan,parsed


def _inspect(args):
    source=read_smf(args.source,expected_sha256=args.source_sha256)
    return {'report':conductor_inspection(source,track=args.track),
            'file_published':False}


def _plan(args):
    source,plan,parsed=_read(args)
    result=edit_conductor(source,parsed)
    return {'protocol':'sonumio-conductor-preflight-cli-v1',
            'source_sha256':source.sha256,'plan_sha256':plan.sha256,
            'output_sha256':result.receipt.output_sha256,
            'output_bytes':len(result.raw),'receipt':result.receipt.as_dict(),
            'file_published':False}


def _apply(args):
    source,plan,parsed=_read(args)
    _distinct(args.plan,args.output)
    result=edit_conductor(source,parsed)
    publication=publish_bytes(args.output,result.raw,PublicationOptions(
        overwrite=args.overwrite,create_parent=args.create_parent,
        expected_sha256=args.output_sha256,
        expected_previous_sha256=args.previous_sha256,
    ),input_path=args.source,expected_extension='.mid')
    if publication.output_sha256!=result.receipt.output_sha256:
        raise MidiIntegrityError('Published conductor MIDI changed after audit')
    return {'protocol':'sonumio-conductor-apply-cli-v1',
            'source_sha256':source.sha256,'plan_sha256':plan.sha256,
            'receipt':result.receipt.as_dict(),
            'publication':publication.as_dict(),
            'source_unchanged':True,'remote_publication':False}


_ACTIONS={'inspect':_inspect,'plan':_plan,'apply':_apply}


def main(argv=None):
    args=make_parser().parse_args(argv)
    try:
        report=_ACTIONS[args.action](args)
        output=json.dumps(report,sort_keys=True,ensure_ascii=True,allow_nan=False)
    except (MidiWorkstationError,OSError,OverflowError,RecursionError) as exc:
        print('Sonumio MIDI conductor: '+str(exc),file=sys.stderr)
        return 2
    print(output)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
