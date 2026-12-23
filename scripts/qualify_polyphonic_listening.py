"""Generate and qualify original Sonumio listening pairs using the installed CLI."""
from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
import struct
import subprocess
import time


REFERENCE_TREE = "21935c65"
RATE = 24000
CHANNELS = 2
FRAMES = 12000
TAIL = 24000
MAX_BYTES = 256 + (FRAMES + TAIL) * CHANNELS * 3
PEAK_LIMIT = .95
TIMEOUT = 30
MODES = ("sustain", "fm", "filter", "reverb", "compressor", "pcm24")


def _note(identity, key, start, stop, instrument, velocity=92, pan=0.):
    return dict(identity=identity, key=key, start=start, stop=stop,
                instrument=instrument, velocity=velocity, pan=pan)


def _score(notes, **options):
    return dict(format="sonumio-polyphonic-score-v1", duration_frames=FRAMES,
                settings=dict(sample_rate=RATE, channels=CHANNELS, polyphony=4,
                              master_gain=.72, gain_mode="fixed", seed=2387),
                notes=notes, **options)


def pair(mode):
    """Return two fresh documents; each pair isolates one comparison."""
    if mode == "sustain":
        score = _score([
            _note("sustain", 54, 97, 8651, "sine"),
            _note("reply", 61, 2303, 5351, "sine", 64, -.28),
        ])
        changed = deepcopy(score)
        changed["notes"][0]["stop"] = 4213
    elif mode == "fm":
        score = _score([
            _note("glass", 58, 37, 4151, "fm_keys", 101, -.23),
            _note("refract", 65, 3383, 7801, "fm_keys", 81, .40),
        ], timbres={"fm_keys": dict(
            model="fm", index=0., carrier_ratio=1., modulator_ratio=2.,
            velocity_index=0., envelope=dict(attack=.005, decay=.10, sustain=.62, release=.09))})
        changed = deepcopy(score)
        changed["timbres"]["fm_keys"]["index"] = 2.25
    elif mode == "filter":
        score = _score([
            _note("ridge", 40, 41, 4657, "sub_bass", 94, -.16),
            _note("step", 45, 3899, 8549, "sub_bass", 82, .31),
        ], timbres={"sub_bass": dict(model="subtractive", waveform="saw",
            cutoff_hz=190., q=.78, harmonics=12,
            envelope=dict(attack=.008, decay=.07, sustain=.8, release=.09))})
        changed = deepcopy(score)
        changed["timbres"]["sub_bass"]["cutoff_hz"] = 1750.
    elif mode == "reverb":
        score = _score([
            _note("near", 59, 23, 1709, "keys", 99, -.61),
            _note("answer", 66, 2717, 3989, "keys", 88, .54),
            _note("dusk", 54, 7213, 9749, "keys", 92, -.21),
        ], timbres={"keys": dict(amplitudes=[1., .37, .18, .08],
            damping=.9, damping_power=.7, brightness=.75,
            envelope=dict(attack=.004, decay=.07, sustain=.68, release=.08))})
        changed = deepcopy(score)
        changed["reverb_bus"] = dict(
            wet=.44, rt60_seconds=.30, damping=.38, diffusion=.55,
            stereo_spread_seconds=.0015, comb_delays_seconds=[.0197, .0263, .0329, .0403],
            diffuser_delays_seconds=[.0041, .0023], tail_frames=TAIL)
    elif mode == "compressor":
        score = _score([
            _note("foreground", 53, 31, 7567, "sine", 119, -.2),
            _note("support", 60, 1493, 8507, "sine", 111, .27),
        ])
        changed = deepcopy(score)
        changed["compressor_bus"] = dict(threshold_dbfs=-36., ratio=4., knee_db=6.,
                                         attack_seconds=.004, release_seconds=.06)
    elif mode == "pcm24":
        score, _ = pair("fm")
        changed = deepcopy(score)
    else:
        raise ValueError(f"unknown listening mode: {mode}")
    return score, changed


def _verify(condition, message):
    if not condition:
        raise ValueError(message)


def _digest(raw):
    return sha256(raw).hexdigest()


def pcm_metrics(raw, expected_frames):
    """Check canonical PCM24 framing and measure decoded signed samples."""
    length = expected_frames * CHANNELS * 3
    _verify(len(raw) == 44 + length and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE",
            "unexpected PCM24 RIFF extent or magic")
    _verify(struct.unpack_from("<I", raw, 4)[0] == len(raw) - 8, "invalid RIFF extent")
    _verify(raw[12:16] == b"fmt " and raw[36:40] == b"data", "noncanonical chunk order")
    _verify(struct.unpack_from("<IHHIIHH", raw, 16) ==
            (16, 1, CHANNELS, RATE, RATE * CHANNELS * 3, CHANNELS * 3, 24),
            "incorrect PCM24 format/rate/alignment")
    _verify(struct.unpack_from("<I", raw, 40)[0] == length, "PCM24 frame mismatch")
    samples = [int.from_bytes(raw[i:i+3], "little", signed=True) / 8388608
               for i in range(44, len(raw), 3)]
    def window(start, stop):
        items = samples[start * CHANNELS:stop * CHANNELS]
        return math.sqrt(math.fsum(x * x for x in items) / len(items))

    peak = max(map(abs, samples))
    _verify(0 < peak <= PEAK_LIMIT, "decoded peak is silent or above listening headroom")
    metrics = dict(
        peak=peak, rms=window(0, expected_frames), frames=expected_frames,
        hold_rms=window(7900, 8350), wav_sha256=_digest(raw),
    )
    if expected_frames > FRAMES:
        metrics["early_wet_tail_rms"] = window(FRAMES, FRAMES + 2400)
        metrics["last_wet_tail_rms"] = window(expected_frames - 1200, expected_frames)
    return metrics


def _store(path, data):
    with path.open("xb") as stream:
        stream.write(data)


def _dump(path, document):
    raw = (json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    _store(path, raw)
    return raw


def run_mode(executable, folder, mode, *, plan_only):
    docs = pair(mode)
    records = []
    for index, score in enumerate(docs):
        label = f"{mode}-{'A' if index == 0 else 'B'}"
        path = folder / (label + ".json")
        payload = _dump(path, score)
        frames = FRAMES + (TAIL if mode == "reverb" and index == 1 else 0)
        target = folder / (label + ".wav")
        block = 701 if index == 0 else 199
        args = ["synthesize", str(path), "--output", str(target), "--block-frames", str(block)]
        if mode == "pcm24" and index == 1:
            args += ["--wav-format", "pcm24"]
        metadata = dict(score=path.name, score_sha256=_digest(payload), expected_frames=frames,
                        expected_sample_rate=RATE, expected_channels=CHANNELS,
                        max_decoded_peak=PEAK_LIMIT, expected_clipping=0,
                        block_frames=block, arguments=args, status="unrendered expectations")
        records.append(metadata)
        if plan_only:
            continue
        started = time.perf_counter()
        # All paths belong to an exclusive fresh folder. No overwrite fallback.
        process = subprocess.run([str(executable), *args], capture_output=True, text=True,
                                 check=False, timeout=TIMEOUT)
        elapsed = time.perf_counter() - started
        _store(folder / (label + ".stdout.txt"), process.stdout.encode())
        _store(folder / (label + ".stderr.txt"), process.stderr.encode())
        _verify(process.returncode == 0, f"{label} CLI failed; inspect its stderr")
        receipt = json.loads(process.stdout)
        _verify((receipt.get("sample_rate"), receipt.get("channels"), receipt.get("bits"),
                 receipt.get("frames"), receipt.get("clipping"), receipt.get("model_inference"))
                == (RATE, CHANNELS, 24, frames, 0, False), f"{label} CLI metadata does not match")
        with target.open("rb") as stream:
            raw = stream.read(MAX_BYTES + 1)
        metrics = pcm_metrics(raw, frames)
        _verify(receipt.get("score_sha256") == _digest(payload)
                and receipt.get("sha256") == metrics["wav_sha256"], f"{label} digest mismatch")
        reverb = receipt.get("post_mix_reverb")
        if mode == "reverb" and index == 1:
            _verify(reverb is not None and reverb.get("dry_frames") == FRAMES
                    and reverb.get("tail_frames") == TAIL
                    and 0 <= reverb["tail_peak_bound"] <= reverb["tail_peak_limit"] <= 1e-4,
                    "reverb tail receipt missing or out of bounds")
        else:
            _verify(reverb is None, f"{label} unexpectedly used reverb")
        if mode == "pcm24" and index == 1:
            _verify(receipt.get("wav_format") == "pcm24"
                    and receipt.get("wav_transport") == "exact-frame-stream-v1",
                    "PCM24 streaming path was not selected")
        metadata.update(metrics, elapsed_seconds=elapsed, output=target.name,
                        status="objective checks passed", cli_receipt=receipt)
    if not plan_only:
        a, b = records
        same = a["wav_sha256"] == b["wav_sha256"]
        _verify(same == (mode == "pcm24"), f"{mode} pair's expected digest relationship failed")
        if mode == "sustain":
            _verify(a["hold_rms"] >= .003 and b["hold_rms"] == 0,
                    "sustain/early-release hold window failed")
        if mode == "compressor":
            _verify(b["rms"] < a["rms"], "expected quieting with no compressor makeup gain")
        if mode == "reverb":
            _verify(b["early_wet_tail_rms"] > 2e-7
                    and b["last_wet_tail_rms"] < b["early_wet_tail_rms"],
                    "expected a measurable early wet tail followed by decay")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="must not already exist")
    parser.add_argument("--mode", choices=(*MODES, "all"), required=True)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--cli", type=Path, help="full path to the exact installed sonumio-instrument executable")
    args = parser.parse_args()
    if args.plan_only == (args.cli is not None):
        parser.error("choose exactly one of --plan-only or --cli")
    cli = args.cli.resolve(strict=True) if args.cli else None
    if cli is not None and (not cli.is_file() or cli.name.lower() not in
                            ("sonumio-instrument.exe", "sonumio-instrument")):
        parser.error("--cli must be the installed sonumio-instrument launcher")
    root = args.output_dir.resolve()
    root.mkdir(exist_ok=False)
    selected = MODES if args.mode == "all" else (args.mode,)
    _dump(root / "run-identity.json", dict(
        reference_tree_prefix=REFERENCE_TREE, launcher=str(cli) if cli else None,
        launcher_sha256=_digest(cli.read_bytes()) if cli else None,
        package_source_identity_verified=False, plan_only=args.plan_only,
        timeout_seconds=TIMEOUT, manual_listening="not performed by harness",
        expected_modes=selected))
    for mode in selected:
        records = run_mode(cli, root, mode, plan_only=args.plan_only)
        _dump(root / (mode + "-receipt.json"), records)
    _dump(root / "complete.json", dict(modes=selected, plan_only=args.plan_only))


if __name__ == "__main__":
    main()
