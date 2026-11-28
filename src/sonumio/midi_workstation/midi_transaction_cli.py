"""Single-publication CLI for exact source-pinned MIDI transaction chains."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .contracts import MidiIntegrityError,MidiWorkstationError,read_regular_file
from .midi_transaction import (
    MAX_PLAN_BYTES,decode_transaction_plan,run_midi_transaction,
)
from .publish import PublicationOptions,_distinct,publish_bytes
from .smf import read_smf


def make_parser():
    parser=argparse.ArgumentParser(prog='sonumio-midi-transaction',
             description='Run offline MIDI edits as one audited no-clobber revision')
    sub=parser.add_subparsers(dest='action',required=True)
    for action in ('plan','apply'):
        cmd=sub.add_parser(action,help='Dry-run and inspect all stages' if action=='plan'
                           else 'Publish one fully audited MIDI result')
        cmd.add_argument('source',type=Path)
        cmd.add_argument('--source-sha256')
        cmd.add_argument('--transaction',type=Path,required=True)
        cmd.add_argument('--transaction-sha256')
        if action=='apply':
            cmd.add_argument('--output',required=True,type=Path)
            cmd.add_argument('--output-sha256')
            cmd.add_argument('--previous-sha256')
            cmd.add_argument('--overwrite',action='store_true')
            cmd.add_argument('--create-parent',action='store_true')
    return parser


def _read(args):
    source=read_smf(args.source,expected_sha256=args.source_sha256)
    plan=read_regular_file(args.transaction,limit=MAX_PLAN_BYTES,
        expected_sha256=args.transaction_sha256)
    _distinct(args.source,args.transaction)
    parsed=decode_transaction_plan(plan.content)
    if parsed.source_sha256!=source.sha256:
        raise MidiIntegrityError('Transaction plan references stale input MIDI')
    return source,plan,parsed


def _plan(args):
    src,plan,parsed=_read(args)
    result=run_midi_transaction(src,parsed)
    return {'protocol':'sonumio-midi-transaction-preflight-cli-v1',
            'source_sha256':src.sha256,'transaction_sha256':plan.sha256,
            'result_sha256':result.receipt.output_sha256,
            'result_bytes':len(result.binary),
            'receipt':result.receipt.as_dict(),'file_published':False}


def _apply(args):
    src,plan,parsed=_read(args)
    _distinct(args.transaction,args.output)
    result=run_midi_transaction(src,parsed)
    published=publish_bytes(args.output,result.binary,PublicationOptions(
        overwrite=args.overwrite,create_parent=args.create_parent,
        expected_sha256=args.output_sha256,
        expected_previous_sha256=args.previous_sha256),
        input_path=args.source,expected_extension='.mid')
    if published.output_sha256!=result.receipt.output_sha256:
        raise MidiIntegrityError('Transaction publication differs from verified result')
    return {'protocol':'sonumio-midi-transaction-apply-cli-v1',
            'source_sha256':src.sha256,
            'transaction_sha256':plan.sha256,
            'receipt':result.receipt.as_dict(),
            'publication':published.as_dict(),
            'source_unchanged':True,'remote_publication':False}


def main(argv=None):
    args=make_parser().parse_args(argv)
    try:
        result=(_plan if args.action=='plan' else _apply)(args)
        payload=json.dumps(result,sort_keys=True,ensure_ascii=True,allow_nan=False)
    except (MidiWorkstationError,OSError,OverflowError,RecursionError) as exc:
        print('Sonumio MIDI transaction: '+str(exc),file=sys.stderr)
        return 2
    print(payload)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
