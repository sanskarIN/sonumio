"""Local source-pinned MIDI clip cut/copy/paste with explicit output paths.

Unlike a live sequencer this tool does not send MIDI messages or play audio;
all input artifacts are ordinary bounded files, and publication is atomic.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .contracts import MidiIntegrityError, MidiWorkstationError, read_regular_file
from .midi_regions import (
    MAX_CLIP_BYTES, MidiRegionExtractOptions, MidiRegionPasteOptions,
    decode_region, encode_region, extract_midi_region, paste_midi_region,
)
from .publish import PublicationOptions, _distinct, publish_bytes
from .smf import read_smf


def make_parser():
    parser = argparse.ArgumentParser(
        prog="sonumio-midi-regions",
        description="Deterministic copy/paste of bounded source-pinned MIDI regions",
    )
    sub = parser.add_subparsers(dest="action", required=True)
    extract = sub.add_parser("extract", help="Publish canonical clip JSON from a MIDI source")
    extract.add_argument("source", type=Path)
    extract.add_argument("--source-sha256")
    extract.add_argument("--track", type=int, required=True)
    extract.add_argument("--channel", type=int, required=True)
    extract.add_argument("--start", type=int, required=True)
    extract.add_argument("--stop", type=int, required=True)
    extract.add_argument("--boundary", choices=("reject", "trim"), default="reject")
    extract.add_argument("--notes-only", action="store_true")
    inspect = sub.add_parser("inspect", help="Inspect an already verified canonical clip")
    inspect.add_argument("clip", type=Path)
    inspect.add_argument("--clip-sha256")
    paste = sub.add_parser("paste", help="Paste a pinned clip to one new MIDI file")
    paste.add_argument("source", type=Path)
    paste.add_argument("--source-sha256")
    paste.add_argument("--clip", required=True, type=Path)
    paste.add_argument("--clip-sha256")
    paste.add_argument("--track", type=int, required=True)
    paste.add_argument("--channel", type=int, required=True)
    paste.add_argument("--tick", type=int, required=True)
    paste.add_argument("--repeats", type=int, default=1)
    paste.add_argument("--transpose", type=int, default=0)
    paste.add_argument("--velocity-percent", type=int, default=100)
    paste.add_argument("--clip-velocity", action="store_true")
    paste.add_argument("--policy", choices=("overdub", "replace"), default="overdub")
    for cmd in (extract, paste):
        cmd.add_argument("--output", type=Path, required=True)
        cmd.add_argument("--output-sha256")
        cmd.add_argument("--previous-sha256")
        cmd.add_argument("--overwrite", action="store_true")
        cmd.add_argument("--create-parent", action="store_true")
    return parser


def _publication(args):
    return PublicationOptions(
        overwrite=args.overwrite, create_parent=args.create_parent,
        expected_sha256=args.output_sha256,
        expected_previous_sha256=args.previous_sha256,
    )


def _clip(path, expected_sha256=None):
    content = read_regular_file(path, limit=MAX_CLIP_BYTES,
                                expected_sha256=expected_sha256)
    parsed = decode_region(content.content)
    if parsed.sha256 != content.sha256:
        raise MidiIntegrityError("Clip digest mismatches canonical source bytes")
    return content, parsed


def _extract(args):
    original = read_smf(args.source, expected_sha256=args.source_sha256)
    clip = extract_midi_region(original, MidiRegionExtractOptions(
        args.track, args.channel, args.start, args.stop,
        boundary=args.boundary, include_controls=not args.notes_only,
    ))
    published = publish_bytes(args.output, encode_region(clip), _publication(args),
                              input_path=args.source, expected_extension=".json")
    if published.output_sha256 != clip.sha256:
        raise MidiIntegrityError("Published clip differs from extracted result")
    return {"protocol":"sonumio-midi-region-extract-cli-v1",
            "source_sha256":original.sha256,
            "clip_sha256":clip.sha256,
            "notes":len(clip.notes),
            "controllers":len(clip.controls),
            "trimmed_boundary_notes":clip.clipped_boundary_notes,
            "publication":published.as_dict(),"source_unchanged":True}


def _inspect(args):
    source,clip = _clip(args.clip, args.clip_sha256)
    return {"protocol":"sonumio-midi-region-inspect-cli-v1",
            "source_sha256":clip.source_sha256,
            "clip_sha256":source.sha256,
            "duration":clip.duration,
            "source_track":clip.source_track,
            "source_channel":clip.source_channel,
            "notes":len(clip.notes),"controllers":len(clip.controls),
            "trimmed_boundary_notes":clip.clipped_boundary_notes,
            "file_published":False}


def _paste(args):
    original = read_smf(args.source, expected_sha256=args.source_sha256)
    _distinct(args.source, args.clip)
    source,clip = _clip(args.clip, args.clip_sha256)
    _distinct(args.clip, args.output)
    result = paste_midi_region(original, clip, MidiRegionPasteOptions(
        original.sha256, args.track, args.channel, args.tick,
        repeats=args.repeats, transpose=args.transpose,
        velocity_percent=args.velocity_percent,
        policy=args.policy, clip_velocity=args.clip_velocity,
    ))
    published = publish_bytes(args.output, result.encoded, _publication(args),
                              input_path=args.source, expected_extension=".mid")
    if published.output_sha256 != result.receipt.resulting_midi_sha256:
        raise MidiIntegrityError("Published MIDI differs from verified pasted result")
    return {"protocol":"sonumio-midi-region-paste-cli-v1",
            "clip_sha256":source.sha256,
            "source_sha256":original.sha256,
            "receipt":result.receipt.as_dict(),
            "publication":published.as_dict(),
            "source_unchanged":True,"clip_unchanged":True}


_ACTIONS = {"extract":_extract,"inspect":_inspect,"paste":_paste}


def main(argv=None):
    args=make_parser().parse_args(argv)
    try:
        report=_ACTIONS[args.action](args)
        result=json.dumps(report,sort_keys=True,ensure_ascii=True,allow_nan=False)
    except (MidiWorkstationError,OSError,OverflowError,RecursionError) as exc:
        print(f"Sonumio MIDI regions: {exc}",file=sys.stderr)
        return 2
    print(result)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
