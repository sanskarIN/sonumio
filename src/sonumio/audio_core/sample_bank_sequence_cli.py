"""Read-only CLI for compiling a digest-pinned sample sequence JSON plan.

No audio is loaded or written. The caller supplies declared slice lengths;
actual source geometry is checked separately by render_arrangement.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import os
from pathlib import Path
import re
import stat
import sys

from .sample_bank_sequence import SequenceError, SequenceLimitError, MAX_SLICES, compile_sequence
from .sample_bank_sequence_io import (
    MAX_JSON_BYTES, parse_arrangement, canonical_bytes, arrangement_sha256,
    schedule_sha256, schedule_record, validate_digest,
)

def read_plan_bytes(path: Path, *, expected_sha256: str | None = None) -> tuple[bytes, str]:
    """Capture bounded bytes from one ordinary file descriptor and hash them.

    Metadata checks catch common concurrent modifications, not every hostile
    rewrite. An external trusted SHA pin authenticates the captured bytes
    against that pin, not the identity or rights of the author.
    """
    if expected_sha256 is not None:
        validate_digest(expected_sha256)
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise SequenceError("Plan must be an ordinary, non-symlink local file")
    flags = (os.O_RDONLY | getattr(os, "O_BINARY", 0) |
             getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    try:
        fd = os.open(path, flags)
        with os.fdopen(fd, "rb") as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode):
                raise SequenceError("Plan descriptor is not a regular file")
            if not 1 <= before.st_size <= MAX_JSON_BYTES:
                raise SequenceLimitError("Plan file exceeds size budget or is empty")
            data = stream.read(MAX_JSON_BYTES + 1)
            after = os.fstat(stream.fileno())
    except OSError as exc:
        raise SequenceError("Unable to read local plan") from exc
    if len(data) > MAX_JSON_BYTES:
        raise SequenceLimitError("Plan grew beyond size budget")
    if (len(data) != before.st_size or
        (before.st_size, before.st_mtime_ns, before.st_ctime_ns) !=
            (after.st_size, after.st_mtime_ns, after.st_ctime_ns)):
        raise SequenceError("Plan changed while being read")
    actual = sha256(data).hexdigest()
    if expected_sha256 is not None and actual != expected_sha256:
        raise SequenceError("Plan SHA-256 mismatch")
    return data, actual


def parse_slice_lengths(value: str) -> tuple[int, ...]:
    # Cap the text before splitting or integer conversion. Each valid
    # slice is at most 23,040,000 frames; zero and leading signs are invalid.
    if type(value) is not str or not 1 <= len(value) <= MAX_SLICES * 10:
        raise SequenceError("Invalid slice length list size")
    parts = value.split(",")
    if not 1 <= len(parts) <= MAX_SLICES:
        raise SequenceError("Too many slice lengths")
    if any(not re.fullmatch(r"[1-9][0-9]{0,7}", part) for part in parts):
        raise SequenceError("Slice lengths must be comma-separated positive integers")
    return tuple(int(part) for part in parts)


def compile_file(path, *, sample_rate: int, source_channels: int,
                 slice_lengths: tuple[int, ...], expected_sha256: str | None = None,
                 expected_schedule_sha256: str | None = None) -> dict:
    if expected_schedule_sha256 is not None:
        validate_digest(expected_schedule_sha256)
    data, raw_digest = read_plan_bytes(path, expected_sha256=expected_sha256)
    plan = parse_arrangement(data)
    schedule = compile_sequence(plan, sample_rate=sample_rate, source_channels=source_channels,
                                slice_lengths=slice_lengths)
    event_digest = schedule_sha256(schedule)
    if expected_schedule_sha256 is not None and event_digest != expected_schedule_sha256:
        raise SequenceError("Compiled schedule SHA-256 mismatch")
    return {
        "schema": "sonumio-sample-schedule-receipt-v1",
        "input_bytes_sha256": raw_digest,
        "canonical_arrangement_sha256": arrangement_sha256(plan),
        "schedule_sha256": event_digest,
        "declared_slice_lengths": list(slice_lengths),
        "input_sha256_pinned": expected_sha256 is not None,
        "schedule_sha256_pinned": expected_schedule_sha256 is not None,
        "source_audio_verified": False,
        "audio_rendered": False,
        "schedule": schedule_record(schedule),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("plan", type=Path)
    parser.add_argument("--sample-rate", type=int, required=True)
    parser.add_argument("--source-channels", type=int, choices=(1, 2), required=True)
    parser.add_argument("--slice-frames", required=True, help="Comma-separated source slice lengths")
    parser.add_argument("--expected-sha256")
    parser.add_argument("--expected-schedule-sha256")
    args = parser.parse_args(argv)
    try:
        result = compile_file(args.plan, sample_rate=args.sample_rate,
                              source_channels=args.source_channels,
                              slice_lengths=parse_slice_lengths(args.slice_frames),
                              expected_sha256=args.expected_sha256,
                              expected_schedule_sha256=args.expected_schedule_sha256)
        output = canonical_bytes(result).decode("ascii")
    except SequenceError as exc:
        print(f"sample-sequence: {exc}", file=sys.stderr)
        return 2
    # Emit no partial JSON when validation fails.
    print(output, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
