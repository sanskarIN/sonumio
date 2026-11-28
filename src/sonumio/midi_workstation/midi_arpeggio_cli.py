"""Source-verified original MIDI arpeggio CLI; no audio or hardware output."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
from .contracts import MidiIntegrityError,MidiWorkstationError
from .midi_arpeggio import ArpeggioOptions,arpeggiate_midi
from .publish import PublicationOptions,_distinct,publish_bytes
from .smf import read_smf


def make_parser():
    parser=argparse.ArgumentParser(prog='sonumio-midi-arpeggio')
    sub=parser.add_subparsers(dest='action',required=True)
    for action in ('inspect','export'):
        cmd=sub.add_parser(action)
        cmd.add_argument('source',type=Path)
        cmd.add_argument('--source-sha256')
        cmd.add_argument('--track',type=int,required=True)
        cmd.add_argument('--channel',type=int,required=True)
        cmd.add_argument('--step-ticks',type=int,default=120)
        cmd.add_argument('--gate-ticks',type=int,default=90)
        cmd.add_argument('--pattern',choices=('up','down','updown','seeded-random'),default='up')
        cmd.add_argument('--octaves',type=int,default=1)
        cmd.add_argument('--onset-window-ticks',type=int,default=0)
        cmd.add_argument('--velocity-milli',type=int,default=1000)
        cmd.add_argument('--minimum-chord-size',type=int,default=2)
        cmd.add_argument('--maximum-chord-size',type=int,default=16)
        cmd.add_argument('--output-channel',type=int)
        cmd.add_argument('--output-program',type=int,default=24)
        cmd.add_argument('--seed',type=int,default=0)
        cmd.add_argument('--promote-format0',action='store_true')
        cmd.add_argument('--maximum-output-notes',type=int,default=8192)
        if action=='export':
            cmd.add_argument('--output',required=True,type=Path)
            cmd.add_argument('--output-sha256')
            cmd.add_argument('--previous-sha256')
            cmd.add_argument('--overwrite',action='store_true')
            cmd.add_argument('--create-parent',action='store_true')
    return parser


def _run(args):
    input_=read_smf(args.source,expected_sha256=args.source_sha256)
    options=ArpeggioOptions(args.track,args.channel,
       step_ticks=args.step_ticks,gate_ticks=args.gate_ticks,
       pattern=args.pattern,octaves=args.octaves,
       onset_window_ticks=args.onset_window_ticks,
       velocity_milli=args.velocity_milli,
       minimum_chord_size=args.minimum_chord_size,
       maximum_chord_size=args.maximum_chord_size,
       output_channel=args.output_channel,output_program=args.output_program,
       seed=args.seed,promote_format0=args.promote_format0,
       maximum_output_notes=args.maximum_output_notes)
    result=arpeggiate_midi(input_,options)
    if args.action=='inspect':
        return {'protocol':'sonumio-original-midi-arpeggio-inspection-v1',
                'receipt':result.receipt.as_dict(),'output_published':False}
    _distinct(args.source,args.output)
    published=publish_bytes(args.output,result.encoded,PublicationOptions(
       overwrite=args.overwrite,create_parent=args.create_parent,
       expected_sha256=args.output_sha256,
       expected_previous_sha256=args.previous_sha256),
       input_path=args.source,expected_extension='.mid')
    if published.output_sha256!=result.receipt.output_sha256:
        raise MidiIntegrityError('Published arpeggio does not match preflight digest')
    return {'protocol':'sonumio-original-midi-arpeggio-export-v1',
            'receipt':result.receipt.as_dict(),
            'publication':published.as_dict(),'original_source_unchanged':True,
            'model_inference':False,'hardware_midi_output':False}


def main(argv=None):
    args=make_parser().parse_args(argv)
    try:result=_run(args)
    except (MidiWorkstationError,OSError,OverflowError,RecursionError) as exc:
        print('Sonumio arpeggio: '+str(exc),file=sys.stderr)
        return 2
    print(json.dumps(result,sort_keys=True,ensure_ascii=True,allow_nan=False))
    return 0


if __name__=='__main__':raise SystemExit(main())
