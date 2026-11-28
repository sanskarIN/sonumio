"""Local-only MIDI library pack/inspect/select with explicit asset paths.

Only allowlisted MIDI workstation file formats are accepted, no executable
assets or network references. A selection is verified before a caller-chosen
local destination receives an atomic, no-clobber file publication.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .contracts import MidiFormatError,MidiIntegrityError,MidiWorkstationError,read_regular_file
from .midi_library import (
    MAX_ITEM_BYTES,MAX_LIBRARY_BYTES,EXTENSIONS,LibraryItem,
    encode_library,verify_library,select_library_item,
)
from .publish import PublicationOptions,_distinct,publish_bytes


def make_parser():
    parser=argparse.ArgumentParser(prog='sonumio-midi-library',
             description='Portable verified original MIDI workstation assets')
    sub=parser.add_subparsers(dest='action',required=True)
    pack=sub.add_parser('pack',help='Create deterministic canonical ZIP asset library')
    pack.add_argument('--item',action='append',required=True,metavar='KIND:ID:PATH')
    pack.add_argument('--output',type=Path,required=True)
    inspect=sub.add_parser('inspect',help='Read and verify member checksums')
    inspect.add_argument('source',type=Path)
    inspect.add_argument('--source-sha256')
    select=sub.add_parser('select',help='Verify and publish exactly one asset')
    select.add_argument('source',type=Path)
    select.add_argument('--source-sha256')
    select.add_argument('--kind',required=True,choices=sorted(EXTENSIONS))
    select.add_argument('--id',required=True)
    select.add_argument('--output',type=Path,required=True)
    for cmd in (pack,select):
        cmd.add_argument('--output-sha256')
        cmd.add_argument('--previous-sha256')
        cmd.add_argument('--overwrite',action='store_true')
        cmd.add_argument('--create-parent',action='store_true')
    return parser


def _options(args):
    return PublicationOptions(
        overwrite=args.overwrite,create_parent=args.create_parent,
        expected_sha256=args.output_sha256,
        expected_previous_sha256=args.previous_sha256,
    )


def _unpack_spec(text):
    if type(text) is not str or text.count(':')<2:
        raise MidiFormatError('Asset argument requires KIND:ID:PATH')
    kind,identifier,original_path=text.split(':',2)
    if kind not in EXTENSIONS or not original_path:
        raise MidiFormatError('Unknown library asset type or missing source path')
    path=Path(original_path)
    if path.suffix.lower()!=EXTENSIONS[kind]:
        raise MidiFormatError('Asset source extension disagrees with declared kind')
    return kind,identifier,path


def _pack(args):
    if len(args.item)>32:
        raise MidiFormatError('Library exceeds 32 input assets')
    gathered=[]
    inputs=[]
    for spec in args.item:
        kind,name,path=_unpack_spec(spec)
        _distinct(path,args.output)
        content=read_regular_file(path,limit=MAX_ITEM_BYTES)
        gathered.append(LibraryItem(name,kind,content.content))
        inputs.append(path)
    # Stable member-name ordering permits callers to pass assets in any
    # command-line order without changing the generated library digest.
    gathered.sort(key=lambda a:a.member)
    raw,inspection=encode_library(tuple(gathered))
    for source in inputs:_distinct(source,args.output)
    result=publish_bytes(args.output,raw,_options(args),expected_extension='.zip')
    if result.output_sha256!=inspection.library_sha256:
        raise MidiIntegrityError('Published library digest differs from verified ZIP')
    return {'protocol':'sonumio-midi-library-pack-cli-v1',
            'library':inspection.as_dict(),
            'publication':result.as_dict(),
            'source_files_modified':False,'remote_publication':False}


def _read(path,expected=None):
    data=read_regular_file(path,limit=MAX_LIBRARY_BYTES,expected_sha256=expected)
    return data,verify_library(data.content,expected_sha256=data.sha256)


def _inspect(args):
    _,inspection=_read(args.source,args.source_sha256)
    return {'protocol':'sonumio-midi-library-inspect-cli-v1',
            'library':inspection.as_dict(),'file_published':False}


def _select(args):
    source,inspection=_read(args.source,args.source_sha256)
    selected=select_library_item(source.content,args.id,args.kind,
                expected_library_sha256=inspection.library_sha256)
    _distinct(args.source,args.output)
    publication=publish_bytes(args.output,selected.content,_options(args),
          input_path=args.source,expected_extension=selected.file_extension)
    if publication.output_sha256!=selected.member_sha256:
        raise MidiIntegrityError('Selected asset publication digest differs from verified member')
    return {'protocol':'sonumio-midi-library-select-cli-v1',
            'selection':selected.as_dict(),
            'publication':publication.as_dict(),
            'archive_unchanged':True,'remote_publication':False}


_ACTIONS={'pack':_pack,'inspect':_inspect,'select':_select}


def main(argv=None):
    args=make_parser().parse_args(argv)
    try:
        result=_ACTIONS[args.action](args)
        text=json.dumps(result,sort_keys=True,ensure_ascii=True,allow_nan=False)
    except (MidiWorkstationError,OSError,OverflowError,RecursionError) as exc:
        print('Sonumio MIDI library: '+str(exc),file=sys.stderr)
        return 2
    print(text)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
