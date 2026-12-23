"""Render original review scenes with an installed Sonumio console script.

This produces review evidence, not a released bundle or perceptual results.
Run with an empty output directory on a machine with NumPy and Sonumio installed.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import wave

import numpy as np

RATES = (24000, 44100, 48000, 96000)
RATE = 48000
SEED = 570523


def note(key, onset, length, *, rate=RATE, velocity=96, instrument="keys", pan=0, **kw):
    return {"key": key, "start": round(onset * rate), "stop": round((onset + length) * rate),
            "velocity": velocity, "instrument": instrument, "pan": pan, **kw}


def score(notes, rate=RATE, channels=2, voices=16, **settings):
    return {"format": "sonumio-polyphonic-score-v1",
            "settings": {"sample_rate": rate, "channels": channels, "polyphony": voices,
                         "seed": SEED, "gain_mode": "score", **settings},
            "notes": [{"identity": str(i), **row} for i, row in enumerate(notes)]}


def midi_vlq(delta):
    chunks = [delta & 127]
    while delta >= 128:
        delta >>= 7
        chunks.append(128 | (delta & 127))
    return bytes(reversed(chunks))


def midi_track(events, end_tick):
    payload = bytearray()
    last = 0
    for tick, _, data in sorted(events):
        payload.extend(midi_vlq(tick - last) + data)
        last = tick
    payload.extend(midi_vlq(end_tick - last) + b"\xff\x2f\x00")
    return b"MTrk" + len(payload).to_bytes(4, "big") + payload


def midi_score(parts, tempos, end_tick):
    channels = []
    for channel, part in enumerate(parts):
        events = []
        for onset, gate, key, vel in part:
            events.extend(((onset, 1, bytes((0x90 | channel, key, vel))),
                           (onset + gate, 0, bytes((0x80 | channel, key, 0)))))
        channels.append(midi_track(events, end_tick))
    conductor = midi_track([(tick, 0, b"\xff\x51\x03" + tempo.to_bytes(3, "big"))
                            for tick, tempo in tempos], end_tick)
    return (b"MThd\x00\x00\x00\x06\x00\x01"
            + (len(parts) + 1).to_bytes(2, "big") + b"\x01\xe0"
            + conductor + b"".join(channels))


def scenes():
    yield "01-timbres", "keys-velocity-ladder", "Listen for velocity-dependent attack and brightness.", score(
        [note(64, i*.39, .27, velocity=v) for i, v in enumerate((26, 48, 70, 92, 114, 127))])
    yield "01-timbres", "pluck-traveling-arpeggio", "Compare decay and left/right movement, including overlapping tails.", score(
        [note(k, i*.18, .24, instrument="pluck", pan=(i % 5-2)/3, velocity=(110 if i%3==0 else 82))
         for i, k in enumerate((45, 52, 57, 60, 64, 69, 67, 59, 55, 60, 64, 72))])
    yield "01-timbres", "pad-long-short", "Listen to the difference between a short gate and a held voice.", score(
        [note(57, 0, .16, instrument="pad"), note(57, .9, 1.8, instrument="pad", vibrato_depth=.008)])
    yield "01-timbres", "sine-registers-mono", "Check the low, mid, and high register, including the quiet release.", score(
        [note(k, i*.48, .29, instrument="sine", velocity=104) for i,k in enumerate((33, 45, 69, 93, 117))],
        channels=1)
    repeated = [note(67, i*.098, .19, instrument="keys", velocity=60 + 10*(i%6)) for i in range(13)]
    yield "02-articulation", "repeated-note-poly8", "Independent repeated notes at the same pitch, not a MIDI retrigger claim.", score(
        repeated, voices=8)
    yield "02-articulation", "repeated-note-poly2", "Compare with poly8 for the shape of stolen-note tails under overload.", score(
        repeated, voices=2)
    for mode in ("conservative", "adaptive"):
        yield "02-articulation", f"glide-{mode}", "Compare bandlimit modes on the same expressive upper-register glide.", score(
            [note(100, 0, 1.8, instrument="pad", vibrato_depth=.007, pitch_curve=[
                {"frame": 0, "cents": -900}, {"frame": 30000, "cents": 760},
                {"frame": 70000, "cents": -310}], expression_curve=[
                {"frame": 0, "level": .2}, {"frame": 27500, "level": .85},
                {"frame": 74000, "level": .35}])], bandlimit_mode=mode)
    chords = ((45,57,60,64), (41,53,57,60), (48,55,59,64), (43,55,62,67))
    arrangements = []
    for i, chord in enumerate(chords):
        arrangements += [note(k, i+.03*j, .8, instrument="pad", pan=(j-1.5)/2,
                              velocity=64+5*j) for j,k in enumerate(chord)]
        arrangements += [note(chord[0]-12, i, .65, instrument="sine", velocity=94)]
        for j, k in enumerate((chord[2]+12, chord[1]+12, chord[3]+12, chord[2]+12)):
            arrangements.append(note(k, i+.25*j, .29, instrument="pluck", pan=(-1)**j*.3,
                                     velocity=106-8*j))
    yield "03-compositions", "evening-courtyard", "Original four-bar arrangement: pluck melody, sine bass, panned pads.", score(
        arrangements)
    yield "03-compositions", "railway-lanterns", "Original syncopated MIDI duet with variable tempo and held harmony.", (
        midi_score([[(i*180, 142+(i%3)*29, k, 80+(i%4)*11) for i, k in enumerate(
                    (57, 60, 64, 67, 65, 62, 57, 55, 59, 62, 67, 69, 67, 62, 59, 55))],
                    [(i*720, 630, k, 83) for i, k in enumerate((45, 48, 50, 43))]],
                   [(0, 540000), (1440, 395000), (2520, 650000)], 3120),
        {"instrument": "keys", "sample-rate": RATE, "channels": 2, "polyphony": 8})
    yield "03-compositions", "stepwell-echo", "Original PPQ pluck melody with genuine note overlap across channels.", (
        midi_score([[(i*154, 220, k, 103-i%5*7) for i,k in enumerate(
                    (64, 67, 71, 74, 69, 67, 64, 62, 59, 62, 64, 67, 71, 74))],
                    [(0, 460, 40, 82), (630, 465, 43, 76), (1260, 437, 45, 90),
                     (1870, 430, 47, 86)]],
                   [(0, 480000), (1100, 580000), (1930, 432000)], 2500),
        {"instrument": "pluck", "sample-rate": 44100, "channels": 1, "polyphony": 8})

    for rate in RATES:
        yield "04-rate-comparison", f"matched-upper-register-{rate}", "Same upper-register chord at each supported rate; monitor alias-like tones.", score(
            [note(k, i*.18, .70, rate=rate, instrument="pluck", pan=(i-1.5)/2)
             for i,k in enumerate((93, 98, 105, 110))], rate, voices=4)
    for voices in (8, 16, 32, 64):
        yield "05-polyphony", f"sustained-capacity-{voices}", f"{voices} simultaneous starts; offline capacity and tails only.", score(
            [note(36+i%44, 0, .55+(i%5)*.034, instrument=("keys","pluck","pad")[i%3],
                  velocity=68+i%48, pan=(i%9-4)/5) for i in range(voices)], voices=voices)


def measurements(path):
    data = path.read_bytes()
    with wave.open(str(path), "rb") as source:
        rate, channels, frames = source.getframerate(), source.getnchannels(), source.getnframes()
        if source.getsampwidth() != 3 or source.getcomptype() != "NONE":
            raise RuntimeError("expected PCM24 WAV")
        raw = source.readframes(frames)
    if not 0 < frames <= rate*10 or rate not in RATES or channels not in (1,2):
        raise RuntimeError("unexpected WAV geometry")
    if len(raw) != frames * channels * 3:
        raise RuntimeError("truncated PCM payload")
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
    pcm = b[:,0] | (b[:,1] << 8) | (b[:,2] << 16)
    pcm = ((pcm ^ 0x800000) - 0x800000).reshape(-1, channels)
    signal = pcm / 8388607.
    rms = np.sqrt(np.mean(signal**2, axis=0))
    peak = np.max(np.abs(signal), axis=0)
    dc = np.mean(signal, axis=0)
    if not np.any(pcm) or np.any(np.abs(pcm) >= 8388607):
        raise RuntimeError("silent or full-scale audio in review scene")
    stereo = None
    if channels == 2:
        centered = signal - dc
        denom = np.linalg.norm(centered[:,0]) * np.linalg.norm(centered[:,1])
        if denom > 0:
            stereo = float(centered[:,0] @ centered[:,1] / denom)
    return {"sha256": sha256(data).hexdigest(), "frames": frames, "sample_rate": rate,
            "channels": channels, "bits": 24, "seconds": frames/rate, "bytes": len(data),
            "peak_per_channel": peak.tolist(), "rms_per_channel": rms.tolist(),
            "whole_file_mean_per_channel": dc.tolist(), "pcm_rail_count": 0,
            "stereo_correlation": stereo,
            "max_abs_sample_step": float(np.max(np.abs(np.diff(signal, axis=0))))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--console", type=Path, required=True)
    parser.add_argument("--source-commit", required=True, help="Exact Git revision used to install the supplied console")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch("[0-9a-f]{40}", args.source_commit):
        parser.error("--source-commit must be the full source commit SHA")
    console = args.console.resolve(strict=True)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error("output directory must be empty")
    rows = []
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    guide = ["# Sonumio original listening review", "",
             f"Console installed from source revision `{args.source_commit}`.", "",
             "This package uses original short compositions and procedural synthesis only. No recordings or model inference.",
             "Listen at a fixed comfortable playback gain. Use the matched pairs for direct comparisons; stress clips are not compositions.",
             "PCM measurements check export and signal properties only. They do not substitute for a human listening pass.",
             "The current procedural renderer caps polyphony at 64 and exports PCM24, at 24/44.1/48/96 kHz.",
             "88.2 and 192 kHz, MIDI sustain/control/program/percussion, and shipped release qualification are not demonstrated.",
             ""]
    for folder, name, listen, plan in scenes():
        group = out / folder
        group.mkdir(exist_ok=True)
        midi = isinstance(plan, tuple)
        source = group / (name + (".mid" if midi else ".json"))
        audio = group / (name + ".wav")
        if midi:
            data, opts = plan
            params = [str(v) for item in opts.items() for v in ("--"+item[0], item[1])]
        else:
            data = (json.dumps(plan, indent=2, allow_nan=False) + "\n").encode()
            opts = plan["settings"]
            params = []
        source.write_bytes(data)
        command = ["synthesize-midi" if midi else "synthesize", source.relative_to(out).as_posix(),
                   "--output", audio.relative_to(out).as_posix(), *params]
        result = subprocess.run([str(console), *command], cwd=out, env=env, check=True,
                                capture_output=True, text=True, timeout=40)
        report = json.loads(result.stdout)
        measured = measurements(audio)
        input_digest = sha256(data).hexdigest()
        if (any(report.get(k) != measured[k] for k in ("sha256","frames","sample_rate","channels","bits"))
                or report.get("model_inference") is not False or report.get("clipping") != 0
                or report.get("midi_sha256" if midi else "score_sha256") != input_digest
                or report.get("peak_active", 0) < 1):
            raise RuntimeError(f"render receipt does not match file: {name}")
        if folder == "05-polyphony" and (
            report.get("peak_active") != opts["polyphony"] or report.get("dropped") != 0
            or report.get("stolen") != 0
        ):
            raise RuntimeError(f"simultaneous voice capacity not reached: {name}")
        if name == "repeated-note-poly2" and report.get("stolen", 0) < 1:
            raise RuntimeError("repeated-note overload did not reach the stealing path")
        if name == "repeated-note-poly8" and (report.get("dropped") or report.get("stolen")):
            raise RuntimeError("unconstrained repeated notes did not render as planned")
        instrument = (
            [opts["instrument"]] if midi else sorted({note["instrument"] for note in plan["notes"]})
        )
        rows.append({"audio": audio.relative_to(out).as_posix(), "input": command[1],
                     "input_sha256": input_digest, "source_commit": args.source_commit,
                     "command": ["sonumio-instrument", *command], "parameters": opts,
                     "instrument": instrument, "method": "analytic additive synthesis", "listening_prompt": listen,
                     "encoded_pcm_measurements": measured,
                     "render_counts": {k: report.get(k) for k in
                                       ("started","stolen","dropped","peak_active","peak_tails","midi_tempo_changes")},
                     "limitation": "Offline, original procedural fixture; no perceptual judgment implied."})
        guide.append(f"- **{folder}/{name}**: {listen}")
    manifest = {"protocol": "sonumio-original-listening-review-v1", "samples": rows,
                "source_commit": args.source_commit, "sample_count": len(rows)}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    (out / "LISTENING-GUIDE.md").write_text("\n".join(guide)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
