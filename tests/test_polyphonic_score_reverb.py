import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
import wave

import numpy as np
import pytest

from sonumio.audio_core.bounded_stereo_reverb import StereoReverb
from sonumio.audio_core.polyphonic_reverb import (
    MAX_REVERB_STAGE_FRAMES, ReverbScoreRenderer, TAIL_PEAK_LIMIT, parse_reverb_bus,
)
from sonumio.audio_core.polyphonic_synthesis import PolyphonicRenderer, SynthesisError
from sonumio.audio_core.polyphonic_synthesis_io import FORMAT, parse_plan, render_wav


ROOT = Path(__file__).resolve().parents[1]


def score():
    return {
        "format": FORMAT,
        "settings": {"sample_rate": 24000, "channels": 2, "polyphony": 2},
        "notes": [
            {"identity": "pulse", "start": 0, "stop": 368, "key": 69,
             "instrument": "sine", "velocity": 96, "pan": -.4},
            {"identity": "reply", "start": 203, "stop": 574, "key": 76,
             "instrument": "pluck", "velocity": 83, "pan": .46},
        ],
    }


def room(**options):
    return {
        "wet": .56, "rt60_seconds": .065, "damping": .25, "diffusion": .35,
        "comb_delays_seconds": [.009, .013],
        "diffuser_delays_seconds": [.002],
        "stereo_spread_seconds": .001,
        "tail_frames": 6720,
    } | options


def parse(document):
    return parse_plan(json.dumps(document).encode())


def call_instrument(plan, output, *extra):
    env = os.environ | {"PYTHONPATH": str(ROOT / "src"), "PYTHONNOUSERSITE": "1"}
    return subprocess.run(
        [sys.executable, "-B", "-m", "sonumio.audio_core.sample_instrument_cli", "synthesize",
         str(plan), "--output", str(output), *extra],
        cwd=ROOT, env=env, check=False, capture_output=True, text=True, timeout=30,
    )


def test_reverb_is_post_mix_and_matches_direct_insert_across_blocks():
    raw = score()
    direct_renderer = parse(raw)
    raw_frames = direct_renderer.frames
    dry = np.concatenate(tuple(direct_renderer.blocks(223)), axis=0).T
    opts = room()
    cfg = parse_reverb_bus(opts, 24000)
    direct = StereoReverb(cfg.config)
    extended = np.pad(dry, ((0, 0), (0, opts["tail_frames"])))
    expected = direct.process(extended)
    rendered = parse(raw | {"reverb_bus": opts})
    assert isinstance(rendered, ReverbScoreRenderer)
    assert rendered.frames == raw_frames + opts["tail_frames"]
    with pytest.raises(SynthesisError, match="completed"):
        rendered.post_mix_reverb_receipt()
    observed = np.concatenate(tuple(rendered.blocks(337)), axis=0).T
    assert np.array_equal(observed, expected)
    assert rendered.render_block(3).shape == (0, 2)
    assert rendered.stats.samples == observed.size
    assert rendered.stats.peak == np.max(np.abs(observed))
    assert rendered.stats.summary()["rms"] == pytest.approx(np.sqrt(np.mean(observed**2)))
    assert rendered.stats.started == direct_renderer.stats.started == 2
    assert rendered.stats.clipping == 0
    receipt = rendered.post_mix_reverb_receipt()
    assert receipt["dry_frames"] == raw_frames
    assert receipt["tail_frames"] == opts["tail_frames"]
    assert receipt["tail_peak_bound"] == direct.remaining_tail_peak_bound() <= TAIL_PEAK_LIMIT
    assert receipt["state_bytes"] > 0


def test_pcm24_body_and_frame_count_are_partition_exact():
    doc = score() | {"reverb_bus": room()}
    wav_a, a = render_wav(parse(doc), 137)
    wav_b, b = render_wav(parse(doc), 509)
    assert wav_a == wav_b
    assert a["sha256"] == b["sha256"] == hashlib.sha256(wav_a).hexdigest()
    assert a["post_mix_reverb"] == b["post_mix_reverb"]
    tail = a["post_mix_reverb"]
    with wave.open(BytesIO(wav_a), "rb") as output:
        assert (output.getframerate(), output.getnchannels(), output.getsampwidth()) == (24000, 2, 3)
        assert output.getnframes() == a["frames"] == tail["dry_frames"] + tail["tail_frames"]
        assert len(output.readframes(output.getnframes())) == a["frames"] * 6
    assert a["frames"] > parse(score()).frames
    assert a["clipping"] == 0


@pytest.mark.parametrize("extra", [{}, {"delay_bus": {"frames": 137, "wet": .31, "feedback": .25}}])
def test_zero_wet_is_byte_and_report_identical_to_omitting_reverb(extra):
    raw = score() | extra
    old_wav, old_report = render_wav(parse(raw), 509)
    bypass = parse(raw | {"reverb_bus": {"wet": 0}})
    assert isinstance(bypass, PolyphonicRenderer)
    wav, report = render_wav(bypass, 509)
    assert wav == old_wav and report == old_report
    assert "post_mix_reverb" not in report


def test_zero_wet_delay_does_not_change_active_reverb():
    raw = score() | {"reverb_bus": room()}
    plain, _ = render_wav(parse(raw), 337)
    wet, _ = render_wav(parse(raw | {"delay_bus": {"frames": 100, "wet": 0}}), 337)
    assert wet == plain


@pytest.mark.parametrize(("bus", "diagnostic"), [
    (None, "must be an object"),
    ({"sample_rate": 24000}, "unexpected"),
    ({"tail_frames": True}, "tail_frames"),
    ({"wet": 0, "tail_frames": 1}, "requires zero"),
    ({"wet": .5}, "requires positive"),
    ({"wet": .5, "tail_frames": 192001}, "tail_frames"),
    ({"wet": .5, "tail_frames": 100, "comb_delays_seconds": "bad"}, "must be an array"),
    ({"wet": .5, "tail_frames": 100, "diffusion": 1}, "diffusion"),
])
def test_strict_reverb_options(bus, diagnostic):
    with pytest.raises(SynthesisError, match=diagnostic):
        parse(score() | {"reverb_bus": bus})


def test_active_dual_bus_mono_and_empty_scores_are_rejected():
    raw = score() | {"reverb_bus": room()}
    with pytest.raises(SynthesisError, match="cannot both be active"):
        parse(raw | {"delay_bus": {"frames": 128, "wet": .1}})
    with pytest.raises(SynthesisError, match="stereo score"):
        parse(raw | {"settings": raw["settings"] | {"channels": 1}})
    with pytest.raises(SynthesisError, match="with notes"):
        parse(raw | {"notes": [], "duration_frames": 50})


def test_reverb_budgets_are_checked_before_rendering():
    raw = score()
    with pytest.raises(SynthesisError, match="duration budget"):
        parse(raw | {"duration_frames": 120 * 24000, "reverb_bus": room()})
    raw["settings"]["sample_rate"] = 96000
    raw["duration_frames"] = MAX_REVERB_STAGE_FRAMES // 24 + 1
    with pytest.raises(SynthesisError, match="stage-frame work"):
        parse(raw | {"reverb_bus": room(
            comb_delays_seconds=[.02] * 8, diffuser_delays_seconds=[.004] * 4,
        )})


def short_room():
    return room(tail_frames=1, rt60_seconds=1.2, comb_delays_seconds=[.2],
                diffuser_delays_seconds=[], diffusion=0)


def test_truncated_tail_prevents_export_and_renderer_reuse():
    renderer = parse(score() | {"reverb_bus": short_room()})
    with pytest.raises(SynthesisError, match="exhausted above"):
        render_wav(renderer, 509)
    with pytest.raises(SynthesisError, match="cannot reuse"):
        renderer.render_block(1)
    with pytest.raises(SynthesisError, match="completed"):
        renderer.post_mix_reverb_receipt()


def test_failed_tail_preserves_existing_cli_output(tmp_path):
    source = tmp_path / "bad tail.json"
    destination = tmp_path / "already exists.wav"
    source.write_text(json.dumps(score() | {"reverb_bus": short_room()}), encoding="utf-8")
    destination.write_bytes(b"ORIGINAL")
    completed = call_instrument(source, destination, "--overwrite", "--block-frames", "509")
    assert completed.returncode == 2, completed.stderr
    assert not completed.stdout
    assert "reverb_bus tail_frames exhausted" in completed.stderr
    assert destination.read_bytes() == b"ORIGINAL"


def test_original_example_through_score_cli(tmp_path):
    source = ROOT / "examples" / "polyphonic_reverb_bus.json"
    destination = tmp_path / "room phrase.wav"
    completed = call_instrument(source, destination, "--block-frames", "509")
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    data = destination.read_bytes()
    assert report["score_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert report["sha256"] == hashlib.sha256(data).hexdigest()
    assert report["post_mix_reverb"]["tail_peak_bound"] <= TAIL_PEAK_LIMIT
    assert report["clipping"] == 0
