"""Original dry/wet stereo review. Run explicitly from a Sonumio environment."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import wave

import numpy as np

from sonumio.audio_core.bounded_stereo_reverb import StereoReverb, StereoReverbConfig


RATE = 24_000
PART = 257
TAIL_BUDGET = 24_000
THRESHOLD = 0.0001
PHRASE = (
    (0, 57, -.52), (1370, 64, .48), (3260, 60, -.25),
    (4940, 69, .61), (7200, 67, -.65), (8880, 72, .38),
    (10740, 64, -.28), (13280, 60, .50), (15620, 57, 0.0),
)


def make_original_phrase():
    out = np.zeros((2, 19_200), dtype=np.float64)
    t = np.arange(2900, dtype=np.float64) / RATE
    fade = np.minimum(t / .004, 1.0) * np.minimum((t[-1] - t) / .012, 1.0)
    for i, (start, key, pan) in enumerate(PHRASE):
        frequency = 440 * 2.0 ** ((key - 69) / 12)
        carrier = np.sin(2 * np.pi * frequency * t)
        harmonic = np.sin(4 * np.pi * frequency * t + i * .42)
        pluck = fade * (.28 * carrier * np.exp(-t * 42) + .085 * harmonic * np.exp(-t * 79))
        out[0, start:start + len(t)] += np.sqrt((1 - pan) / 2) * pluck
        out[1, start:start + len(t)] += np.sqrt((1 + pan) / 2) * pluck
    return out


def pcm24_wav(samples):
    peak = float(np.max(np.abs(samples)))
    if not np.isfinite(samples).all() or peak > 1.0:
        raise ValueError("demo output exceeds the PCM24 safety envelope")
    code = np.rint(samples.T * 8388607).astype(np.int32).ravel()
    packed = np.empty((code.size, 3), dtype=np.uint8)
    for byte in range(3):
        packed[:, byte] = (code >> (8 * byte)) & 0xff
    buffer = BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setparams((2, 3, RATE, samples.shape[1], "NONE", "not compressed"))
        audio.writeframes(packed.tobytes())
    data = buffer.getvalue()
    return data, {
        "sha256": sha256(data).hexdigest(), "peak": peak, "frames": samples.shape[1],
        "rms": float(np.sqrt(np.mean(samples * samples))),
        "pcm_rail_samples": int(np.count_nonzero(np.abs(code) >= 8388607)),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="fresh output directory, never overwritten")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("output directory must not exist")
    source = make_original_phrase()
    fx = StereoReverb(StereoReverbConfig(sample_rate=RATE, wet=.52, rt60_seconds=.72))
    processed = [fx.process(source[:, i:i + PART]) for i in range(0, source.shape[1], PART)]
    tail = list(fx.drain(TAIL_BUDGET, block_frames=PART, threshold=THRESHOLD))
    tail_frames = sum(chunk.shape[1] for chunk in tail)
    wet_data, wet_manifest = pcm24_wav(np.concatenate(processed + tail, axis=1))
    dry_data, dry_manifest = pcm24_wav(np.pad(source, ((0, 0), (0, tail_frames))))
    remaining = fx.remaining_tail_peak_bound()
    manifest = {
        "fixture": "Lantern Stair", "original_synthetic_audio": True, "runtime_numpy": np.__version__,
        "sample_rate": RATE, "channels": 2, "bits": 24, "block_frames": PART,
        "dry": dry_manifest, "processed": wet_manifest, "delay_state_bytes": fx.state_bytes,
        "tail_frames": tail_frames, "tail_budget_frames": TAIL_BUDGET,
        "tail_peak_bound": remaining, "tail_threshold": THRESHOLD,
        "tail_truncated": remaining > THRESHOLD,
    }
    args.output.mkdir(exist_ok=False)
    for filename, data in (("lantern-dry.wav", dry_data), ("lantern-processed.wav", wet_data)):
        with (args.output / filename).open("xb") as stream:
            stream.write(data)
    (args.output / "receipt.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
