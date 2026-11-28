"""Explicit consent-bound local MIDI sharing sanitization CLI."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .contracts import MidiIntegrityError,MidiWorkstationError
from .publish import PublicationOptions,_distinct,publish_bytes
from .midi_safeshare import SafeSharePolicy,safe_share_midi
from .smf import read_smf


def make_parser():
    parser=argparse.ArgumentParser(prog='sonumio-midi-safe-share',
                description='Remove private score annotations without changing MIDI notes')
    subs=parser.add_subparsers(dest='action',required=True)
    for name in ('inspect','export'):
        cmd=subs.add_parser(name)
        cmd.add_argument('source',type=Path)
        cmd.add_argument('--source-sha256')
        cmd.add_argument('--keep-track-names',action='store_true')
        cmd.add_argument('--keep-markers',action='store_true')
        cmd.add_argument('--keep-lyrics',action='store_true')
        cmd.add_argument('--keep-copyright',action='store_true')
        cmd.add_argument('--allow-remove-sysex',action='store_true')
        cmd.add_argument('--allow-remove-device-routing',action='store_true')
        cmd.add_argument('--allow-remove-other-meta',action='store_true')
        cmd.add_argument('--maximum-removed-events',type=int,default=8192)
        if name=='export':
            cmd.add_argument('--output',required=True,type=Path)
            cmd.add_argument('--output-sha256')
            cmd.add_argument('--previous-sha256')
            cmd.add_argument('--overwrite',action='store_true')
            cmd.add_argument('--create-parent',action='store_true')
    return parser


def _execute(args):
    snapshot=read_smf(args.source,expected_sha256=args.source_sha256)
    policy=SafeSharePolicy(
        keep_track_names=args.keep_track_names,keep_markers=args.keep_markers,
        keep_lyrics=args.keep_lyrics,keep_copyright=args.keep_copyright,
        allow_remove_sysex=args.allow_remove_sysex,
        allow_remove_device_routing=args.allow_remove_device_routing,
        allow_remove_other_meta=args.allow_remove_other_meta,
        maximum_removed_events=args.maximum_removed_events)
    result=safe_share_midi(snapshot,policy)
    if args.action=='inspect':
        return {'protocol':'sonumio-midi-safe-share-inspection-cli-v1',
                'receipt':result.receipt.as_dict(),'output_published':False}
    _distinct(args.source,args.output)
    published=publish_bytes(args.output,result.encoded,PublicationOptions(
        overwrite=args.overwrite,create_parent=args.create_parent,
        expected_sha256=args.output_sha256,
        expected_previous_sha256=args.previous_sha256,
    ),input_path=args.source,expected_extension='.mid')
    if published.output_sha256!=result.receipt.output_sha256:
        raise MidiIntegrityError('Published safe-share MIDI digest mismatch')
    return {'protocol':'sonumio-midi-safe-share-export-cli-v1',
            'receipt':result.receipt.as_dict(),
            'publication':published.as_dict(),
            'source_unchanged':True,'privacy_guaranteed':False}


def main(argv=None):
    args=make_parser().parse_args(argv)
    try:body=_execute(args)
    except (MidiWorkstationError,OSError,OverflowError,RecursionError) as exc:
        print('Sonumio safe-share: '+str(exc),file=sys.stderr)
        return 2
    print(json.dumps(body,sort_keys=True,ensure_ascii=True,allow_nan=False))
    return 0


if __name__=='__main__':raise SystemExit(main())
