"""Read-only performance comparison across independently verified MIDI files.

No file changes occur unless an explicit JSON output destination is supplied.
No grade, model inference, audio recognition, or instrument fidelity is claimed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .contracts import MAX_JSON_BYTES, MidiWorkstationError, canonical_json
from .midi_compare import MidiCompareOptions, compare_midi_performances
from .publish import PublicationOptions, _distinct, publish_bytes
from .smf import read_smf


def make_parser():
    parser=argparse.ArgumentParser(prog='sonumio-midi-compare',
        description='Compare verified MIDI performances on exact independent tempo clocks')
    parser.add_argument('reference',type=Path)
    parser.add_argument('recorded',type=Path)
    parser.add_argument('--reference-sha256')
    parser.add_argument('--recorded-sha256')
    parser.add_argument('--onset-tolerance-us',type=int,default=40000)
    parser.add_argument('--offset-tolerance-us',type=int,default=75000)
    parser.add_argument('--match-mode',choices=('pitch','channel_pitch','track_channel_pitch'),
                        default='channel_pitch')
    parser.add_argument('--duration-mode',choices=('physical','sustained'),default='physical')
    parser.add_argument('--velocity-weight',type=int,default=20)
    parser.add_argument('--reference-track',type=int)
    parser.add_argument('--recorded-track',type=int)
    parser.add_argument('--minimum-pitch',type=int,default=0)
    parser.add_argument('--maximum-pitch',type=int,default=127)
    parser.add_argument('--allow-unmatched-note-offs',action='store_true')
    parser.add_argument('--allow-dangling-notes',action='store_true')
    parser.add_argument('--max-states',type=int,default=1000000)
    parser.add_argument('--max-reported-pairs',type=int,default=8192)
    parser.add_argument('--output',type=Path,help='Optionally atomically publish canonical JSON')
    parser.add_argument('--output-sha256')
    parser.add_argument('--previous-sha256')
    parser.add_argument('--overwrite',action='store_true')
    parser.add_argument('--create-parent',action='store_true')
    return parser


def compare_files(args):
    if args.reference.resolve()==args.recorded.resolve():
        raise MidiWorkstationError('Comparison requires independently supplied MIDI file paths')
    reference=read_smf(args.reference,expected_sha256=args.reference_sha256)
    recorded=read_smf(args.recorded,expected_sha256=args.recorded_sha256)
    options=MidiCompareOptions(
        onset_tolerance_us=args.onset_tolerance_us,
        offset_tolerance_us=args.offset_tolerance_us,
        match_mode=args.match_mode,duration_mode=args.duration_mode,
        velocity_weight=args.velocity_weight,
        max_states=args.max_states,max_reported_pairs=args.max_reported_pairs,
        reference_track=args.reference_track,recorded_track=args.recorded_track,
        minimum_pitch=args.minimum_pitch,maximum_pitch=args.maximum_pitch,
        allow_unmatched_note_offs=args.allow_unmatched_note_offs,
        allow_dangling_notes=args.allow_dangling_notes,
    )
    report=compare_midi_performances(reference,recorded,options)
    body=report.as_dict()
    if args.output is not None:
        _distinct(args.reference,args.output)
        _distinct(args.recorded,args.output)
        raw=canonical_json(body,limit=MAX_JSON_BYTES)
        publication=publish_bytes(args.output,raw,PublicationOptions(
            overwrite=args.overwrite,create_parent=args.create_parent,
            expected_sha256=args.output_sha256,
            expected_previous_sha256=args.previous_sha256,
        ),input_path=args.reference,expected_extension='.json')
        return {'report':body,'publication':publication.as_dict()}
    if (args.output_sha256 is not None or args.previous_sha256 is not None
            or args.overwrite or args.create_parent):
        raise MidiWorkstationError('Output-specific flags require --output')
    return {'report':body,'file_published':False}


def main(argv=None):
    args=make_parser().parse_args(argv)
    try:
        result=compare_files(args)
        output=json.dumps(result,ensure_ascii=True,sort_keys=True,allow_nan=False)
    except (MidiWorkstationError,OSError,OverflowError,RecursionError) as exc:
        print('Sonumio MIDI compare: '+str(exc),file=sys.stderr)
        return 2
    print(output)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
