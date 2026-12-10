"""Cross-platform *installed-CLI* qualification for the v0.0.4 stereo stack.

No preexisting music, private WAVs or model weights are read or included.
The test synthesizes 48 kHz signed-integer PCM in a disposable directory,
then invokes the four real installed console scripts, checking source
identity and exact nested-report equivalence.

Use: python scripts/v004_stereo_qualification.py --pcm-bits 16
The final JSON reports wall time for observability, NOT a speed guarantee.
Success is synthetic engineering evidence; it does not authorize release.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
from time import perf_counter
import wave


SAMPLE_RATE = 48_000
COMMANDS = (
    "sonumio-wav-stereo-bands",
    "sonumio-wav-stereo-tail",
    "sonumio-wav-stereo-timeline",
    "sonumio-wav-stereo-qa",
)
EXPECTED_SCHEMA = "sonumio-verified-stereo-joint-qa-v1"


class QualificationError(RuntimeError):
    """Source, installed entrypoint, output, numerical or policy discrepancy."""


def _check(condition: bool, reason: str) -> None:
    if not condition:
        raise QualificationError(reason)


def _pcm_encode(sample: int, bits: int) -> bytes:
    if bits == 8:
        # Canonical RIFF/WAVE 8-bit samples are unsigned on disk.
        return bytes((sample + 128,))
    if bits == 16:
        return struct.pack("<h", sample)
    if bits == 24:
        return sample.to_bytes(3, "little", signed=True)
    if bits == 32:
        return struct.pack("<i", sample)
    raise QualificationError("Only 8, 16, 24 and 32 bit integer PCM is qualified")


def _write_original_fixture(
    path: Path, *, frames: int, bits: int, faulty: bool,
) -> str:
    """Emit a self-owned deterministic sinusoid with two known fault spans.

    The exact middle 256-frame inverted block is *outside* the final
    48,000 frames. The final 128 frames have another inversion. No input
    media, samples or network requests are needed.
    """
    _check(96_000 <= frames <= 192_000, "Fixture frame budget must be 96k..192k")
    _check(bits in (8, 16, 24, 32), "Unsupported fixture bit depth")
    middle_start = frames // 4
    # All supported frames are divisible by 4 and the middle-start is
    # divisible by 256 at the default fixture length.
    _check(middle_start % 256 == 0, "Expected aligned mid-source test fault")
    scale = 1 << (bits - 1)
    frame_bytes = bytearray()
    for frame in range(frames):
        amp = 0.35 * math.sin(2.0 * math.pi * 1000.0 * frame / SAMPLE_RATE)
        value = round(amp * (scale - 1))
        right = (
            -value if faulty and (
                middle_start <= frame < middle_start + 256
                or frames - 128 <= frame
            ) else value
        )
        frame_bytes.extend(_pcm_encode(value, bits))
        frame_bytes.extend(_pcm_encode(right, bits))
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(2)
        writer.setsampwidth(bits // 8)
        writer.setframerate(SAMPLE_RATE)
        writer.writeframes(frame_bytes)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run(
    command: str, path: Path, *,
    digest: str, options: tuple[str, ...] = (),
    status: int = 0,
) -> tuple[dict | None, float]:
    """Launch only an installed, fixed-name Sonumio console script."""
    _check(command in COMMANDS, "Unexpected qualification CLI command")
    executable = shutil.which(command)
    _check(executable is not None, f"Missing installed console entrypoint: {command}")
    args = [
        executable, str(path), "--expected-sha256", digest,
        *options,
    ]
    start = perf_counter()
    process = subprocess.run(
        args, capture_output=True, text=True,
        timeout=60, check=False,
    )
    duration = perf_counter() - start
    _check(
        process.returncode == status,
        f"{command}: expected exit {status}, got {process.returncode}; stderr={process.stderr[:500]!r}",
    )
    if status == 2:
        _check(not process.stdout.strip(), f"{command} exposed unverified JSON")
        _check(bool(process.stderr.strip()), f"{command} did not report a source error")
        return None, duration
    _check(not process.stderr.strip(), f"{command} wrote unexpected stderr")
    try:
        report = json.loads(process.stdout, parse_constant=lambda x: (_ for _ in ()).throw(
            QualificationError(f"Nonfinite JSON value {x!r}")))
    except (ValueError, TypeError) as exc:
        raise QualificationError(f"{command}: invalid JSON") from exc
    _check(type(report) is dict and report.get("source_verified") is True,
           f"{command} did not return an authenticated report")
    _check(report.get("source_sha256") == digest,
           f"{command} returned another source SHA")
    return report, duration


def _inspect_case(path: Path, digest: str, *, faulty: bool, frames: int) -> dict:
    """Compare four real CLI payloads, not just internal module imports."""
    gate = ("--fail-on-warnings",)
    whole, seconds_whole = _run(COMMANDS[0], path, digest=digest)
    tail, seconds_tail = _run(
        COMMANDS[1], path, digest=digest,
        options=(
            "--min-temporal-retention", ".9",
            "--min-temporal-rms", ".01",
            *gate,
        ),
        status=1 if faulty else 0,
    )
    timeline, seconds_timeline = _run(
        COMMANDS[2], path, digest=digest,
        options=(
            "--window-frames", "256",
            "--min-mono-retention", ".9",
            "--min-reference-rms", ".01",
            *gate,
        ),
        status=1 if faulty else 0,
    )
    joint, seconds_joint = _run(
        COMMANDS[3], path, digest=digest,
        options=(
            "--include-timeline", "--timeline-window-frames", "256",
            "--min-timeline-retention", ".9",
            "--min-timeline-rms", ".01",
            "--min-temporal-retention", ".9",
            "--min-temporal-rms", ".01",
            *gate,
        ),
        status=1 if faulty else 0,
    )
    _check(joint["protocol"] == EXPECTED_SCHEMA, "Combined QA schema changed")
    _check(joint["source_frames"] == frames, "Source frame count is inconsistent")
    _check(joint["whole"] == whole, "Joint whole report differs from installed CLI")
    _check(joint["tail"] == tail, "Joint tail report differs from installed CLI")
    _check(joint["timeline"] == timeline, "Joint timeline differs from installed CLI")
    _check(joint["passed"] is (not faulty), "Unexpected combined numerical status")
    _check(whole["passed"] is True, "Whole-track unconfigured spectrum failed")
    if faulty:
        start = frames // 4
        _check(
            any(x["start_frame"] == start and x["stop_frame"] == start + 256
                for x in timeline["findings"]),
            "Aligned middle-of-source anti-phase fault was not detected",
        )
        _check(
            any(x["stop_frame"] == frames for x in tail["temporal_findings"]),
            "Final 128-frame anti-phase fault was not detected",
        )
        _check(
            all(x["start_frame"] >= frames - 48_000
                for x in tail["temporal_findings"]),
            "Tail local findings extended beyond the selected final window",
        )
    else:
        _check(not tail["temporal_findings"], "False positive tail finding in clean fixture")
        _check(not timeline["findings"], "False positive timeline finding in clean fixture")

    # Every supported installed command must reject an incorrect trusted
    # SHA-256 with no source-derived stdout.
    if faulty:
        for tool in COMMANDS:
            _run(tool, path, digest="0" * 64, status=2)

    return {
        "source_frames": frames,
        "source_sha256": digest,
        "faults_injected": faulty,
        "joint_passed": joint["passed"],
        "timeline_windows": timeline["window_count"],
        "tail_temporal_findings": len(tail["temporal_findings"]),
        "timeline_findings": len(timeline["findings"]),
        "duration_seconds": {
            "whole": round(seconds_whole, 6),
            "tail": round(seconds_tail, 6),
            "timeline": round(seconds_timeline, 6),
            "joint_single_pass": round(seconds_joint, 6),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=98_304)
    parser.add_argument("--pcm-bits", type=int, choices=(8, 16, 24, 32), default=16)
    args = parser.parse_args(argv)
    try:
        _check(96_000 <= args.frames <= 192_000 and args.frames % 1024 == 0,
               "--frames must be a multiple of 1024 within [96000, 192000]; default 98304")
        with tempfile.TemporaryDirectory(prefix="sonumio-stereo-qa-") as location:
            root = Path(location)
            clean_path = root / "synthetic-clean.wav"
            faulty_path = root / "synthetic-inverted.wav"
            clean_sha = _write_original_fixture(
                clean_path, frames=args.frames, bits=args.pcm_bits, faulty=False,
            )
            faulty_sha = _write_original_fixture(
                faulty_path, frames=args.frames, bits=args.pcm_bits, faulty=True,
            )
            _check(clean_sha != faulty_sha, "Synthetic fixtures have the same SHA")
            clean = _inspect_case(
                clean_path, clean_sha, faulty=False, frames=args.frames,
            )
            faulty = _inspect_case(
                faulty_path, faulty_sha, faulty=True, frames=args.frames,
            )
            summary = {
                "protocol": "sonumio-v004-stereo-installed-cli-qualification-v1",
                "qualification": "synthetic_engineering_only",
                "source_only": True,
                "sample_rate": SAMPLE_RATE,
                "pcm_bits": args.pcm_bits,
                "frames": args.frames,
                "cases": [clean, faulty],
                "installed_entrypoints": list(COMMANDS),
                "all_checks_passed": True,
                "listening_quality_assessed": False,
                "recording_rights_verified": False,
                "release_approved": False,
            }
            print(json.dumps(summary, sort_keys=True, allow_nan=False))
            return 0
    except (QualificationError, OSError, ValueError, subprocess.TimeoutExpired) as exc:
        print(f"Sonumio v004 qualification failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
