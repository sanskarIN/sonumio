"""Produce local MIDI rehearsal click tracks, with explicit opt-in routing."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

from .contracts import MidiIntegrityError,MidiWorkstationError
from .midi_click_track import ClickTrackOptions,append_click_track
from .publish import PublicationOptions,_distinct,publish_bytes
from .smf import read_smf


def make_parser():
    parser=argparse.ArgumentParser(prog='sonumio-midi-click-track')
    sub=parser.add_subparsers(dest='action',required=True)
    for action in ('inspect','export'):
        cmd=sub.add_parser(action)
        cmd.add_argument('source',type=Path)
        cmd.add_argument('--source-sha256')
        cmd.add_argument('--accent-pitch',type=int,default=37)
        cmd.add_argument('--ordinary-pitch',type=int,default=42)
        cmd.add_argument('--accent-velocity',type=int,default=115)
        cmd.add_argument('--ordinary-velocity',type=int,default=82)
        cmd.add_argument('--gate-ticks',type=int,default=24)
        cmd.add_argument('--rounding',choices=('exact','nearest','floor','ceil'),default='nearest')
        cmd.add_argument('--allow-existing-percussion',action='store_true')
        cmd.add_argument('--promote-format0',action='store_true')
        cmd.add_argument('--track-name',default='Sonumio rehearsal click')
        cmd.add_argument('--maximum-notes',type=int,default=8192)
        if action=='export':
            cmd.add_argument('--output',required=True,type=Path)
            cmd.add_argument('--output-sha256')
            cmd.add_argument('--previous-sha256')
            cmd.add_argument('--overwrite',action='store_true')
            cmd.add_argument('--create-parent',action='store_true')
    return parser


def _run(args):
    source=read_smf(args.source,expected_sha256=args.source_sha256)
    cfg=ClickTrackOptions(accent_pitch=args.accent_pitch,
      ordinary_pitch=args.ordinary_pitch,accent_velocity=args.accent_velocity,
      ordinary_velocity=args.ordinary_velocity,gate_ticks=args.gate_ticks,
      rounding=args.rounding,allow_existing_percussion=args.allow_existing_percussion,
      promote_format0=args.promote_format0,target_track_name=args.track_name,
      maximum_notes=args.maximum_notes)
    produced=append_click_track(source,cfg)
    if args.action=='inspect':
        return {'protocol':'sonumio-midi-click-inspection-cli-v1',
                'receipt':produced.receipt.as_dict(),'file_published':False}
    _distinct(args.source,args.output)
    out=publish_bytes(args.output,produced.encoded,PublicationOptions(
        overwrite=args.overwrite,create_parent=args.create_parent,
        expected_sha256=args.output_sha256,
        expected_previous_sha256=args.previous_sha256,
    ),input_path=args.source,expected_extension='.mid')
    if out.output_sha256!=produced.receipt.output_sha256:
        raise MidiIntegrityError('Published rehearsal MIDI differs from computed click track')
    return {'protocol':'sonumio-midi-click-export-cli-v1',
            'receipt':produced.receipt.as_dict(),
            'publication':out.as_dict(),'input_unchanged':True,
            'device_output':False}


def main(argv=None):
    args=make_parser().parse_args(argv)
    try:receipt=_run(args)
    except (MidiWorkstationError,OSError,RecursionError,OverflowError) as exc:
        print('Sonumio click: '+str(exc),file=sys.stderr)
        return 2
    print(json.dumps(receipt,sort_keys=True,ensure_ascii=True,allow_nan=False))
    return 0


if __name__=='__main__':raise SystemExit(main())
