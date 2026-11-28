"""Publish an exact, replay-validated MIDI semantic patch between two source files.

The original and target are each read from a checked descriptor, not from
untrusted inline JSON. Only the explicit user-picked destination is written.
The patch itself is a canonical machine-checkable review artifact; it is not
a model-generated judgment about the musical quality of the revision.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .contracts import MidiIntegrityError, MidiWorkstationError, read_regular_file
from .midi_event_patch import (
    MAX_PATCH_BYTES, apply_event_patch, decode_event_patch, encode_event_patch,
)
from .midi_semantic_diff import SemanticDiffOptions, semantic_diff
from .publish import PublicationOptions, _distinct, publish_bytes
from .smf import encode_smf, read_smf


def make_parser():
    parser = argparse.ArgumentParser(
        prog='sonumio-midi-semantic-diff',
        description='Create or independently verify an exact source-pinned MIDI revision patch',
    )
    sub = parser.add_subparsers(dest='action', required=True)
    for name in ('inspect', 'create', 'verify'):
        cmd = sub.add_parser(name)
        cmd.add_argument('source', type=Path)
        cmd.add_argument('target', type=Path)
        cmd.add_argument('--source-sha256')
        cmd.add_argument('--target-sha256')
        if name == 'verify':
            cmd.add_argument('--patch', required=True, type=Path)
            cmd.add_argument('--patch-sha256')
        else:
            cmd.add_argument('--allow-conductor-edits', action='store_true')
            cmd.add_argument('--allow-stateful-controller-edits', action='store_true')
            cmd.add_argument('--allow-sysex-edits', action='store_true')
            cmd.add_argument('--maximum-operations', type=int, default=1024)
        if name == 'create':
            cmd.add_argument('--output', required=True, type=Path)
            cmd.add_argument('--output-sha256')
            cmd.add_argument('--previous-sha256')
            cmd.add_argument('--overwrite', action='store_true')
            cmd.add_argument('--create-parent', action='store_true')
    return parser


def _sources(args):
    _distinct(args.source, args.target)
    source = read_smf(args.source, expected_sha256=args.source_sha256)
    target = read_smf(args.target, expected_sha256=args.target_sha256)
    return source, target


def _generation(args):
    source, target = _sources(args)
    opts = SemanticDiffOptions(
        allow_conductor_edits=args.allow_conductor_edits,
        allow_stateful_controller_edits=args.allow_stateful_controller_edits,
        allow_sysex_edits=args.allow_sysex_edits,
        maximum_operations=args.maximum_operations,
    )
    result = semantic_diff(source, target, opts)
    if args.action == 'inspect':
        return {
            'protocol':'sonumio-midi-semantic-diff-inspection-v1',
            'source_sha256':source.sha256,'target_sha256':target.sha256,
            'report':result.report.as_dict(),
            'patch_bytes':len(encode_event_patch(result.patch)),
            'file_published':False,'source_files_modified':False,
        }
    _distinct(args.source,args.output)
    _distinct(args.target,args.output)
    raw=encode_event_patch(result.patch)
    published=publish_bytes(args.output,raw,PublicationOptions(
        overwrite=args.overwrite,create_parent=args.create_parent,
        expected_sha256=args.output_sha256,
        expected_previous_sha256=args.previous_sha256,
    ),input_path=args.source,expected_extension='.json')
    if published.output_sha256!=result.patch.sha256:
        raise MidiIntegrityError('Published semantic patch checksum differs from generated plan')
    return {'protocol':'sonumio-midi-semantic-diff-create-v1',
            'source_sha256':source.sha256,'target_sha256':target.sha256,
            'report':result.report.as_dict(),'publication':published.as_dict(),
            'source_files_modified':False,'external_hardware_used':False}


def _verification(args):
    _distinct(args.source,args.patch)
    _distinct(args.target,args.patch)
    source,target=_sources(args)
    raw=read_regular_file(args.patch,limit=MAX_PATCH_BYTES,
                          expected_sha256=args.patch_sha256)
    patch=decode_event_patch(raw.content)
    if patch.source_sha256!=source.sha256:
        raise MidiIntegrityError('Semantic patch source digest is stale')
    result=apply_event_patch(source,patch)
    encoded=encode_smf(target.midi)
    if result.encoded!=encoded or result.midi!=target.midi:
        raise MidiIntegrityError('Semantic patch output does not exactly match the target MIDI')
    return {'protocol':'sonumio-midi-semantic-diff-verify-v1',
        'source_sha256':source.sha256,'target_sha256':target.sha256,
        'patch_sha256':raw.sha256,'output_sha256':result.receipt.output_sha256,
        'byte_identical_target':True,'source_files_modified':False,
        'file_published':False}


def main(argv=None):
    args=make_parser().parse_args(argv)
    try:
        obj=_verification(args) if args.action=='verify' else _generation(args)
        output=json.dumps(obj,sort_keys=True,ensure_ascii=True,allow_nan=False)
    except (MidiWorkstationError,OSError,OverflowError,RecursionError) as exc:
        print('Sonumio semantic diff: '+str(exc),file=sys.stderr)
        return 2
    print(output)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
