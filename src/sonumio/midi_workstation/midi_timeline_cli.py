"""Standalone read-only event timeline queries with optional canonical JSON export.

The tool never interprets opaque SysEx/text as commands, opens arbitrary
media assets, or performs network I/O. A provided output path receives only
bounded JSON after an explicit no-clobber atomic local publication.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .contracts import MAX_JSON_BYTES, MidiWorkstationError, canonical_json
from .midi_timeline import (
    KIND_NAMES, MidiTimelineIndex, MidiTimelineQuery, NoteTimelineQuery,
)
from .publish import PublicationOptions, _distinct, publish_bytes
from .smf import read_smf


def make_parser():
    parser=argparse.ArgumentParser(prog='sonumio-midi-timeline',
             description='Source-verified MIDI timeline query without playback')
    sub=parser.add_subparsers(dest='action',required=True)
    for kind in ('events','notes','summary'):
        cmd=sub.add_parser(kind,help='Query read-only '+kind)
        cmd.add_argument('source',type=Path)
        cmd.add_argument('--source-sha256')
        cmd.add_argument('--track',type=int)
        if kind!='summary':
            cmd.add_argument('--start',type=int,default=0)
            cmd.add_argument('--stop',type=int,default=0x0fffffff)
            cmd.add_argument('--channel',type=int)
            cmd.add_argument('--minimum-pitch',type=int,default=0)
            cmd.add_argument('--maximum-pitch',type=int,default=127)
            cmd.add_argument('--page-size',type=int,default=100)
            cmd.add_argument('--cursor')
        if kind=='events':
            cmd.add_argument('--kind',action='append',choices=sorted(KIND_NAMES))
            cmd.add_argument('--controller-number',type=int)
            cmd.add_argument('--include-end-marker',action='store_true')
            cmd.add_argument('--reveal-opaque-payload',action='store_true')
        if kind=='notes':
            cmd.add_argument('--onsets-only',action='store_true')
            cmd.add_argument('--physical-duration',action='store_true')
        cmd.add_argument('--output',type=Path)
        cmd.add_argument('--output-sha256')
        cmd.add_argument('--previous-sha256')
        cmd.add_argument('--overwrite',action='store_true')
        cmd.add_argument('--create-parent',action='store_true')
    return parser


def query_file(args):
    snapshot=read_smf(args.source,expected_sha256=args.source_sha256)
    index=MidiTimelineIndex(snapshot)
    if args.action=='summary':
        report=index.summary(track=args.track)
    elif args.action=='events':
        query=MidiTimelineQuery(
            start_tick=args.start,stop_tick=args.stop,
            track=args.track,channel=args.channel,
            kinds=tuple(sorted(set(args.kind or ()))),
            minimum_pitch=args.minimum_pitch,maximum_pitch=args.maximum_pitch,
            controller_number=args.controller_number,
            include_end_marker=args.include_end_marker,
            include_opaque_payload=args.reveal_opaque_payload,
            page_size=args.page_size)
        report=index.query_events(query,cursor=args.cursor).as_dict()
    else:
        query=NoteTimelineQuery(
            start_tick=args.start,stop_tick=args.stop,
            track=args.track,channel=args.channel,
            minimum_pitch=args.minimum_pitch,maximum_pitch=args.maximum_pitch,
            note_overlap=not args.onsets_only,
            include_sustain=not args.physical_duration,
            page_size=args.page_size)
        report=index.query_notes(query,cursor=args.cursor).as_dict()
    if args.output is None:
        if (args.output_sha256 is not None or args.previous_sha256 is not None
                or args.overwrite or args.create_parent):
            raise MidiWorkstationError('Timeline output flags require --output')
        return {'result':report,'file_published':False}
    _distinct(args.source,args.output)
    output=canonical_json(report,limit=MAX_JSON_BYTES)
    published=publish_bytes(args.output,output,PublicationOptions(
        overwrite=args.overwrite,create_parent=args.create_parent,
        expected_sha256=args.output_sha256,
        expected_previous_sha256=args.previous_sha256),
        input_path=args.source,expected_extension='.json')
    return {'result':report,'publication':published.as_dict()}


def main(argv=None):
    args=make_parser().parse_args(argv)
    try:
        body=query_file(args)
        payload=json.dumps(body,ensure_ascii=True,sort_keys=True,allow_nan=False)
    except (MidiWorkstationError,OSError,OverflowError,RecursionError) as exc:
        print('Sonumio MIDI timeline: '+str(exc),file=sys.stderr)
        return 2
    print(payload)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
