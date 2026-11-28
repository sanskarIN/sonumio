"""Offline explicit-take comp publication with complete digest provenance.

Take IDs map to an individual bounded .mid file; the plan is pathless and
carries only IDs and SHA256 digests, so file locations are never executed or
trusted from a retrieved project document. The result is published once,
only after all alternate takes and regions pass validation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .contracts import (
    MidiFormatError,MidiIntegrityError,MidiWorkstationError,read_regular_file,
)
from .midi_take_comp import (
    MAX_COMP_PLAN_BYTES,MidiCompPlan,decode_comp_plan,compose_takes,
)
from .publish import PublicationOptions,_distinct,publish_bytes
from .smf import read_smf


def make_parser():
    parser=argparse.ArgumentParser(prog='sonumio-midi-take-comp',
        description='Manual source-pinned alternate MIDI take comping, never auto-scored')
    sub=parser.add_subparsers(dest='action',required=True)
    for name in ('plan','apply'):
        cmd=sub.add_parser(name)
        cmd.add_argument('source',type=Path)
        cmd.add_argument('--source-sha256')
        cmd.add_argument('--plan',type=Path,required=True)
        cmd.add_argument('--plan-sha256')
        cmd.add_argument('--take',action='append',required=True,
               help='Declared take in ID:PATH form; repeat for all take references')
        if name=='apply':
            cmd.add_argument('--output',type=Path,required=True)
            cmd.add_argument('--output-sha256')
            cmd.add_argument('--previous-sha256')
            cmd.add_argument('--overwrite',action='store_true')
            cmd.add_argument('--create-parent',action='store_true')
    return parser


def _take_specs(items):
    if type(items) is not list or not 1<=len(items)<=16:
        raise MidiFormatError('Must declare 1..16 bounded alternate MIDI takes')
    sources={}
    for text in items:
        if type(text) is not str or ':' not in text:
            raise MidiFormatError('Take argument must contain identifier and path')
        ident,path=text.split(':',1)
        if not ident or not path or ident in sources:
            raise MidiFormatError('Take identifiers must be unique and nonempty')
        value=Path(path)
        if value.suffix.lower()!='.mid':
            raise MidiFormatError('Take source must have .mid extension')
        sources[ident]=value
    return sources


def _load(args):
    _distinct(args.source,args.plan)
    source=read_smf(args.source,expected_sha256=args.source_sha256)
    raw=read_regular_file(args.plan,limit=MAX_COMP_PLAN_BYTES,
                          expected_sha256=args.plan_sha256)
    plan=decode_comp_plan(raw.content)
    if source.sha256!=plan.source_sha256:
        raise MidiIntegrityError('Comp plan refers to stale source revision')
    chosen=_take_specs(args.take)
    if set(chosen)!={r.identifier for r in plan.takes}:
        raise MidiFormatError('Take files must cover exact declared IDs')
    digests={r.identifier:r.sha256 for r in plan.takes}
    alternatives={}
    paths=[]
    for ident,path in sorted(chosen.items()):
        _distinct(args.source,path)
        _distinct(args.plan,path)
        for prev in paths:_distinct(prev,path)
        alternatives[ident]=read_smf(path,expected_sha256=digests[ident])
        paths.append(path)
    return source,raw,plan,alternatives,tuple(paths)


def _plan(args):
    original,raw,plan,alternates,paths=_load(args)
    compiled=compose_takes(original,alternates,plan)
    return {'protocol':'sonumio-midi-take-comp-plan-cli-v1',
            'source_sha256':original.sha256,'plan_sha256':raw.sha256,
            'take_sha256':{key:source.sha256 for key,source in sorted(alternates.items())},
            'result':compiled.receipt.as_dict(),
            'file_published':False,'source_files_modified':False}


def _apply(args):
    original,raw,plan,alternates,paths=_load(args)
    _distinct(args.source,args.output)
    _distinct(args.plan,args.output)
    for path in paths:_distinct(path,args.output)
    compiled=compose_takes(original,alternates,plan)
    _distinct(args.source,args.output)
    _distinct(args.plan,args.output)
    for path in paths:_distinct(path,args.output)
    published=publish_bytes(args.output,compiled.encoded,PublicationOptions(
        overwrite=args.overwrite,create_parent=args.create_parent,
        expected_sha256=args.output_sha256,
        expected_previous_sha256=args.previous_sha256,
    ),input_path=args.source,expected_extension='.mid')
    if published.output_sha256!=compiled.receipt.output_sha256:
        raise MidiIntegrityError('Published comp MIDI differs from rendered bytes')
    return {'protocol':'sonumio-midi-take-comp-apply-cli-v1',
           'source_sha256':original.sha256,'plan_sha256':raw.sha256,
           'take_sha256':{key:source.sha256 for key,source in sorted(alternates.items())},
           'result':compiled.receipt.as_dict(),
           'publication':published.as_dict(),
           'original_sources_modified':False,'remote_publication':False}


def main(argv=None):
    args=make_parser().parse_args(argv)
    try:
        response={'plan':_plan,'apply':_apply}[args.action](args)
        encoded=json.dumps(response,sort_keys=True,ensure_ascii=True,allow_nan=False)
    except (MidiWorkstationError,OSError,OverflowError,RecursionError) as exc:
        print('Sonumio MIDI take comp: '+str(exc),file=sys.stderr)
        return 2
    print(encoded)
    return 0


if __name__=='__main__':raise SystemExit(main())
