"""Apply, dry-run and merge SHA-pinned raw MIDI event revisions locally."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .contracts import MidiIntegrityError,MidiWorkstationError,read_regular_file
from .midi_event_patch import (
    MAX_PATCH_BYTES,decode_event_patch,encode_event_patch,
    apply_event_patch,merge_event_patches,
)
from .publish import PublicationOptions,_distinct,publish_bytes
from .smf import read_smf


def make_parser():
    parser=argparse.ArgumentParser(prog='sonumio-midi-event-patch',
         description='Exact-original-index MIDI patches with transaction-only output')
    sub=parser.add_subparsers(dest='action',required=True)
    for name in ('plan','apply','merge'):
        cmd=sub.add_parser(name)
        if name!='merge':
            cmd.add_argument('source',type=Path)
            cmd.add_argument('--source-sha256')
            cmd.add_argument('--patch',type=Path,required=True)
            cmd.add_argument('--patch-sha256')
        else:
            cmd.add_argument('--left',type=Path,required=True)
            cmd.add_argument('--left-sha256')
            cmd.add_argument('--right',type=Path,required=True)
            cmd.add_argument('--right-sha256')
        if name!='plan':
            cmd.add_argument('--output',type=Path,required=True)
            cmd.add_argument('--output-sha256')
            cmd.add_argument('--previous-sha256')
            cmd.add_argument('--overwrite',action='store_true')
            cmd.add_argument('--create-parent',action='store_true')
    return parser


def _opts(args):
    return PublicationOptions(overwrite=args.overwrite,
      create_parent=args.create_parent,expected_sha256=args.output_sha256,
      expected_previous_sha256=args.previous_sha256)


def _load(args):
    _distinct(args.source,args.patch)
    source=read_smf(args.source,expected_sha256=args.source_sha256)
    patch=read_regular_file(args.patch,limit=MAX_PATCH_BYTES,
                            expected_sha256=args.patch_sha256)
    plan=decode_event_patch(patch.content)
    if source.sha256!=plan.source_sha256:
        raise MidiIntegrityError('Event patch refers to obsolete source MIDI')
    return source,patch,plan


def _plan(args):
    source,patch,plan=_load(args)
    result=apply_event_patch(source,plan)
    return {'protocol':'sonumio-midi-event-patch-plan-cli-v1',
          'source_sha256':source.sha256,'patch_sha256':patch.sha256,
          'receipt':result.receipt.as_dict(),
          'source_modified':False,'output_published':False}


def _apply(args):
    source,patch,plan=_load(args)
    _distinct(args.source,args.output)
    _distinct(args.patch,args.output)
    result=apply_event_patch(source,plan)
    _distinct(args.source,args.output)
    _distinct(args.patch,args.output)
    out=publish_bytes(args.output,result.encoded,_opts(args),
            input_path=args.source,expected_extension='.mid')
    if out.output_sha256!=result.receipt.output_sha256:
        raise MidiIntegrityError('Published MIDI differs from patched revision')
    return {'protocol':'sonumio-midi-event-patch-apply-cli-v1',
           'source_sha256':source.sha256,'patch_sha256':patch.sha256,
           'receipt':result.receipt.as_dict(),
           'publication':out.as_dict(),
           'source_unchanged':True,'remote_publication':False}


def _merge(args):
    _distinct(args.left,args.right)
    _distinct(args.left,args.output)
    _distinct(args.right,args.output)
    left=read_regular_file(args.left,limit=MAX_PATCH_BYTES,
                           expected_sha256=args.left_sha256)
    right=read_regular_file(args.right,limit=MAX_PATCH_BYTES,
                            expected_sha256=args.right_sha256)
    combined=merge_event_patches(decode_event_patch(left.content),
                                 decode_event_patch(right.content))
    raw=encode_event_patch(combined)
    _distinct(args.left,args.output)
    _distinct(args.right,args.output)
    published=publish_bytes(args.output,raw,_opts(args),
              input_path=args.left,expected_extension='.json')
    if published.output_sha256!=combined.sha256:
        raise MidiIntegrityError('Published semantic merge differs from canonical plan')
    return {'protocol':'sonumio-midi-event-patch-merge-cli-v1',
       'left_sha256':left.sha256,'right_sha256':right.sha256,
       'merged_patch_sha256':combined.sha256,
       'operations':len(combined.operations),
       'publication':published.as_dict(),
       'source_files_unchanged':True,'audio_rendered':False}


def main(argv=None):
    args=make_parser().parse_args(argv)
    try:
        report={'plan':_plan,'apply':_apply,'merge':_merge}[args.action](args)
        output=json.dumps(report,sort_keys=True,ensure_ascii=True,allow_nan=False)
    except (MidiWorkstationError,OSError,OverflowError,RecursionError) as exc:
        print('Sonumio semantic patch: '+str(exc),file=sys.stderr)
        return 2
    print(output)
    return 0


if __name__=='__main__':raise SystemExit(main())
