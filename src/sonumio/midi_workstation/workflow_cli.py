"""Standalone source-only local MIDI capture/transport CLI.

Tools accept immutable user-created MIDI files and canonical captured take
records; they never record live devices, execute MIDI commands, play audio,
or initiate a network request. Every mutating operation specifies its own
output destination, source identity, and optional output checksum pin.

    python -m sonumio.midi_workstation.workflow_cli seek input.mid --tick 480
    python -m sonumio.midi_workstation.workflow_cli transport input.mid --start 0 --stop 960
    python -m sonumio.midi_workstation.workflow_cli transport-export input.mid ... --output clip.json
    python -m sonumio.midi_workstation.workflow_cli take-audit input.mid --take take.json
    python -m sonumio.midi_workstation.workflow_cli take-apply input.mid --take take.json --output take.mid
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .contracts import (
    MAX_JSON_BYTES, MidiIntegrityError, MidiWorkstationError,
    canonical_json, read_regular_file,
)
from .midi_seek import MidiSeekOptions, inspect_midi_seek
from .midi_take import MAX_TAKE_JSON_BYTES, decode_take, import_take
from .midi_transport import TransportClip, repeat_schedule, schedule_midi
from .publish import PublicationOptions, _distinct, publish_bytes
from .smf import read_smf


MAX_TRANSPORT_EXPORT_BYTES = min(MAX_JSON_BYTES, 2 * 1024 * 1024)


def _source_flags(parser):
    parser.add_argument("source", type=Path)
    parser.add_argument("--source-sha256", metavar="SHA256")


def _output_flags(parser):
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--output-sha256", metavar="SHA256")
    parser.add_argument("--previous-sha256", metavar="SHA256")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--create-parent", action="store_true")


def _clip_flags(parser):
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--stop", type=int, required=True)
    parser.add_argument("--sample-rate", type=int, default=24000)
    parser.add_argument("--track", type=int)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--no-chase", action="store_true")
    parser.add_argument("--notes-only", action="store_true")
    parser.add_argument("--allow-channel-modes", action="store_true")
    parser.add_argument("--keep-orphan-note-offs", action="store_true")
    parser.add_argument("--no-boundary-flush", action="store_true")
    parser.add_argument("--maximum-packets", type=int, default=90000)


def _capture_flags(parser):
    parser.add_argument("--take", type=Path, required=True)
    parser.add_argument("--take-sha256", metavar="SHA256")


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sonumio-midi-workflow",
             description="Offline timestamped MIDI planning and capture import")
    sub = parser.add_subparsers(dest="action", required=True)
    seek = sub.add_parser("seek", help="Inspect safe MIDI state before one tick")
    _source_flags(seek)
    seek.add_argument("--tick", required=True, type=int)
    seek.add_argument("--track", type=int)
    seek.add_argument("--without-held-notes", action="store_true")
    for action in ("transport", "transport-export"):
        cmd = sub.add_parser(action, help="Plan offline MIDI playback (no device I/O)")
        _source_flags(cmd)
        _clip_flags(cmd)
        if action == "transport":
            cmd.add_argument("--offset", type=int, default=0)
            cmd.add_argument("--limit", type=int, default=64)
        else:
            _output_flags(cmd)
    for action in ("take-audit", "take-apply"):
        cmd = sub.add_parser(action, help="Validate and apply recorded offline MIDI take")
        _source_flags(cmd)
        _capture_flags(cmd)
        if action == "take-apply":
            _output_flags(cmd)
    return parser


def _publication(args):
    return PublicationOptions(
        overwrite=args.overwrite, create_parent=args.create_parent,
        expected_sha256=args.output_sha256,
        expected_previous_sha256=args.previous_sha256,
    )


def _seek(args):
    source = read_smf(args.source, expected_sha256=args.source_sha256)
    result = inspect_midi_seek(source,
             MidiSeekOptions(args.tick, track=args.track,
                             report_held_notes=not args.without_held_notes))
    return {"protocol": "sonumio-midi-workflow-seek-cli-v1",
            **result.as_dict(), "file_published": False}


def _schedule(args):
    source = read_smf(args.source, expected_sha256=args.source_sha256)
    options = TransportClip(
        args.start, args.stop, sample_rate=args.sample_rate,
        selected_track=args.track,
        include_state_chase=not args.no_chase,
        include_channel_controls=not args.notes_only,
        skip_channel_modes=not args.allow_channel_modes,
        drop_unmatched_note_offs=not args.keep_orphan_note_offs,
        flush_unreleased_notes=not args.no_boundary_flush,
        maximum_packets=args.maximum_packets,
    )
    base = schedule_midi(source, options)
    result = repeat_schedule(base, args.repeats, maximum_packets=args.maximum_packets)
    return source, result


def _transport(args):
    source, result = _schedule(args)
    if type(args.offset) is not int or args.offset < 0:
        raise MidiWorkstationError("Transport page offset must be nonnegative integer")
    if type(args.limit) is not int or not 1 <= args.limit <= 256:
        raise MidiWorkstationError("Transport page limit must be in [1,256]")
    packets = result.packets[args.offset:args.offset + args.limit]
    return {"protocol": "sonumio-midi-workflow-transport-cli-v1",
            "source_sha256": source.sha256,
            "report": result.receipt.as_dict(),
            "page": {"offset": args.offset, "limit": args.limit,
                     "total": len(result.packets),
                     "next_offset": (args.offset + len(packets))
                        if args.offset + len(packets) < len(result.packets) else None,
                     "packets": [packet.to_json_obj() for packet in packets]},
            "file_published": False}


def _transport_export(args):
    source, result = _schedule(args)
    content = canonical_json(result.to_json_obj(), limit=MAX_TRANSPORT_EXPORT_BYTES)
    published = publish_bytes(args.output, content, _publication(args),
                              input_path=args.source, expected_extension=".json")
    return {"protocol": "sonumio-midi-workflow-transport-export-v1",
            "source_sha256": source.sha256,
            "schedule_report": result.receipt.as_dict(),
            "publication": published.as_dict(),
            "external_hardware_accessed": False}


def _read_take(args):
    source = read_smf(args.source, expected_sha256=args.source_sha256)
    taken = read_regular_file(args.take, limit=MAX_TAKE_JSON_BYTES,
                              expected_sha256=args.take_sha256)
    _distinct(args.take, args.source)
    item = decode_take(taken.content)
    if item.source_sha256 != source.sha256:
        raise MidiIntegrityError("Offline recorded take no longer pins source MIDI")
    return source, taken, item


def _take_audit(args):
    source, taken, item = _read_take(args)
    result = import_take(source, item)
    return {"protocol": "sonumio-midi-workflow-take-audit-v1",
            "source_sha256": source.sha256, "take_sha256": taken.sha256,
            "result_sha256": result.receipt.output_sha256,
            "result_bytes": len(result.encoded),
            "receipt": result.receipt.as_dict(),
            "file_published": False}


def _take_apply(args):
    source, taken, item = _read_take(args)
    _distinct(args.take, args.output)
    result = import_take(source, item)
    publication = publish_bytes(args.output, result.encoded, _publication(args),
                                input_path=args.source, expected_extension=".mid")
    if publication.output_sha256 != result.receipt.output_sha256:
        raise MidiIntegrityError("Offline take published hash does not match verification")
    return {"protocol": "sonumio-midi-workflow-take-apply-v1",
            "source_sha256": source.sha256, "take_sha256": taken.sha256,
            "receipt": result.receipt.as_dict(),
            "publication": publication.as_dict(),
            "source_unchanged": True, "model_inference": False}


_ACTIONS = {
    "seek": _seek, "transport": _transport,
    "transport-export": _transport_export,
    "take-audit": _take_audit, "take-apply": _take_apply,
}


def main(argv: list[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    try:
        value = _ACTIONS[args.action](args)
        output = json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False)
    except (MidiWorkstationError, OSError, RecursionError, OverflowError) as exc:
        print(f"Sonumio MIDI offline workflow: {exc}", file=sys.stderr)
        return 2
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
