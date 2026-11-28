"""Local, source-pinned, atomic compilation of multiregion MIDI playlists.

No partial playback MIDI is exposed: all placement validation and rendering
complete in memory before the existing no-clobber publisher is invoked.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .contracts import (
    MAX_MIDI_BYTES,MidiIntegrityError,MidiWorkstationError,read_regular_file,
)
from .midi_playlist import (
    MAX_PLAYLIST_BYTES,decode_playlist,preflight_playlist,compile_playlist,
)
from .publish import PublicationOptions,publish_bytes,_distinct
from .smf import read_smf


def make_parser():
    parser=argparse.ArgumentParser(prog='sonumio-midi-playlist',
        description='Offline compile of canonical SHA-pinned MIDI clip playlists')
    commands=parser.add_subparsers(dest='action',required=True)
    for name in ('inspect','plan','apply'):
        p=commands.add_parser(name,help={
            'inspect':'Inspect canonical playlist and source digests',
            'plan':'Validate placement geometry without writing MIDI',
            'apply':'Compile and atomically publish the completed MIDI file',
        }[name])
        p.add_argument('source',type=Path,help='Existing target MIDI')
        p.add_argument('--source-sha256',help='Expected source MIDI SHA-256')
        p.add_argument('--playlist',type=Path,required=True)
        p.add_argument('--playlist-sha256',help='Expected canonical playlist SHA-256')
        if name=='apply':
            p.add_argument('--output',type=Path,required=True)
            p.add_argument('--output-sha256',help='Expected generated MIDI SHA-256')
            p.add_argument('--previous-sha256',help='Digest pin for overwrite target')
            p.add_argument('--overwrite',action='store_true')
            p.add_argument('--create-parent',action='store_true')
    return parser


def _load(args):
    _distinct(args.source,args.playlist)
    original=read_smf(args.source,expected_sha256=args.source_sha256)
    raw=read_regular_file(args.playlist,limit=MAX_PLAYLIST_BYTES,
                          expected_sha256=args.playlist_sha256)
    playlist=decode_playlist(raw.content)
    if raw.sha256!=playlist.sha256:
        raise MidiIntegrityError('Playlist bytes changed during source read')
    geometry=preflight_playlist(original,playlist)
    return original,raw,playlist,geometry


def _inspect(args):
    source,raw,playlist,geometry=_load(args)
    return {'protocol':'sonumio-midi-playlist-inspect-cli-v1',
        'source_sha256':source.sha256,'playlist_sha256':raw.sha256,
        'placements':[{'track':p.track,'channel':p.channel,'tick':p.tick,
            'repeats':p.repeats,'source_clip_sha256':p.clip_sha256,
            'clip_stop_tick':p.end_tick,'notes':p.note_count,
            'controllers':p.control_count} for p in playlist.placements],
        'geometry':geometry.as_dict(),'source_modified':False,
        'file_published':False}


def _plan(args):
    source,raw,playlist,geometry=_load(args)
    # A dry run performs the real MIDI edits so it also catches note overlaps,
    # routing conflicts and noncanonical binary roundtrip failures.
    compiled=compile_playlist(source,playlist)
    return {'protocol':'sonumio-midi-playlist-plan-cli-v1',
            'source_sha256':source.sha256,'playlist_sha256':raw.sha256,
            'geometry':geometry.as_dict(),
            'result':compiled.receipt.as_dict(),
            'source_modified':False,'file_published':False}


def _apply(args):
    _distinct(args.source,args.output)
    _distinct(args.playlist,args.output)
    source,raw,playlist,geometry=_load(args)
    compiled=compile_playlist(source,playlist)
    # Recheck path aliases after completing the expensive in-memory plan.
    _distinct(args.source,args.output)
    _distinct(args.playlist,args.output)
    options=PublicationOptions(
        overwrite=args.overwrite,create_parent=args.create_parent,
        expected_sha256=args.output_sha256,
        expected_previous_sha256=args.previous_sha256,
    )
    published=publish_bytes(args.output,compiled.binary,options,
            input_path=args.source,expected_extension='.mid')
    if published.output_sha256!=compiled.receipt.resulting_sha256:
        raise MidiIntegrityError('Published playlist differs from compiled MIDI digest')
    return {'protocol':'sonumio-midi-playlist-apply-cli-v1',
        'source_sha256':source.sha256,'playlist_sha256':raw.sha256,
        'geometry':geometry.as_dict(),
        'result':compiled.receipt.as_dict(),
        'publication':published.as_dict(),
        'source_modified':False,'playlist_modified':False,
        'remote_publication':False}


_ACTIONS={'inspect':_inspect,'plan':_plan,'apply':_apply}


def main(argv=None):
    args=make_parser().parse_args(argv)
    try:
        result=_ACTIONS[args.action](args)
        encoded=json.dumps(result,ensure_ascii=True,sort_keys=True,allow_nan=False)
    except (MidiWorkstationError,OSError,OverflowError,RecursionError) as exc:
        print('Sonumio MIDI playlist: '+str(exc),file=sys.stderr)
        return 2
    print(encoded)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
