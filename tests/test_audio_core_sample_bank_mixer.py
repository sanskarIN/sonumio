"""Numerical mixer routing, control and resource regression tests."""
from dataclasses import replace
from hashlib import sha256
import json

import numpy as np
import pytest

from sonumio.audio_core.automation import AutomationCurve, Keyframe
from sonumio.audio_core.contracts import make_buffer
from sonumio.audio_core.dynamics import CompressorConfig, compress
from sonumio.audio_core.effects import DelayConfig, delay
from sonumio.audio_core.errors import AudioContractError
from sonumio.audio_core.filters import FilterSpec, biquad_filter
from sonumio.audio_core.hashing import digest_audio
from sonumio.audio_core.sample_bank_mixer import (
    FilterInsert, MixBus, MixControl, MixPlan, MixSend, MixTrack,
    compile_mix, render_mix, verify_mix_inputs,
)
from sonumio.audio_core.sample_bank_mixer_io import (
    encode_mix_plan, mix_plan_sha256, parse_mix_plan,
)
from sonumio.audio_core.sample_bank_sequence import SequenceError, SequenceLimitError
from sonumio.audio_core.sample_bank_sequence_io import canonical_bytes

ERRORS = (SequenceError, AudioContractError)


def pcm(value, *, channels=1, frames=100, rate=8000):
    return make_buffer(np.full((channels, frames), value, dtype=np.float32), rate)


def track(name, audio, *, sends=(MixSend("master"),), **options):
    return MixTrack(name, digest_audio(audio), sends, **options)


def plan(inputs, tracks=None, buses=(MixBus("master"),)):
    example = next(iter(inputs.values()))
    return MixPlan(example.sample_rate, example.frames, example.channels,
                   tuple(track(key, audio) for key, audio in inputs.items()) if tracks is None else tracks,
                   buses)


def test_identity_sum_and_order_independence():
    inputs = {"b": pcm(.125), "a": pcm(.25)}
    baseline = plan(inputs)
    result = render_mix(baseline, inputs)
    np.testing.assert_array_equal(result.audio.samples, .375)
    reordered = replace(baseline, tracks=baseline.tracks[::-1])
    assert encode_mix_plan(reordered) == encode_mix_plan(baseline)
    assert render_mix(reordered, dict(reversed(list(inputs.items())))).receipt() == result.receipt()


def test_bus_tree_and_parallel_sends():
    audio = pcm(.25)
    routes = (MixSend("dry"), MixSend("wet", .5))
    buses = (MixBus("master"), MixBus("wet", (MixSend("master"),), MixControl(gain=.5)),
             MixBus("dry", (MixSend("master"),)))
    config = plan({"a": audio}, (track("a", audio, sends=routes),), buses)
    assert compile_mix(config).bus_order == ("dry", "wet", "master")
    result = render_mix(config, {"a": audio})
    np.testing.assert_array_equal(result.audio.samples, .3125)
    assert [node.id for node in result.node_reports] == ["a", "dry", "wet", "master"]


def test_solo_mute_and_muted_master():
    inputs = {"a": pcm(.25), "b": pcm(.125)}
    tracks = (track("a", inputs["a"], solo=True),
              track("b", inputs["b"]))
    config = plan(inputs, tracks)
    result = render_mix(config, inputs)
    np.testing.assert_array_equal(result.audio.samples, .25)
    assert result.compiled.active_tracks == ("a",)
    muted = replace(config, tracks=(replace(tracks[0], control=MixControl(muted=True)), tracks[1]))
    np.testing.assert_array_equal(render_mix(muted, inputs).audio.samples, 0)
    master_mute = replace(config, buses=(MixBus("master", control=MixControl(muted=True)),))
    np.testing.assert_array_equal(render_mix(master_mute, inputs).audio.samples, 0)


def test_gain_curve_and_static_gain():
    audio = pcm(.5, frames=5)
    curve = AutomationCurve((Keyframe(0, 0), Keyframe(4, 1)))
    config = plan({"a": audio}, (track("a", audio, control=MixControl(gain=.5, gain_curve=curve)),))
    np.testing.assert_array_equal(render_mix(config, {"a": audio}).audio.samples[0],
                                  np.array([0, .0625, .125, .1875, .25], np.float32))


def test_stereo_balance_center_and_endpoints():
    audio = pcm(.5, channels=2, frames=3)
    curve = AutomationCurve((Keyframe(0, -1), Keyframe(2, 1)))
    config = plan({"a": audio}, (track("a", audio, control=MixControl(balance_curve=curve)),))
    np.testing.assert_array_equal(render_mix(config, {"a": audio}).audio.samples,
                                  np.array([[.5, .5, 0], [0, .5, .5]], np.float32))


def test_static_balance_offset_is_control_clamped():
    audio = pcm(.5, channels=2, frames=3)
    curve = AutomationCurve((Keyframe(0, .75),))
    config = plan({"a": audio}, (track("a", audio, control=MixControl(balance=.75, balance_curve=curve)),))
    result = render_mix(config, {"a": audio})
    np.testing.assert_array_equal(result.audio.samples[0], 0)
    np.testing.assert_array_equal(result.audio.samples[1], .5)


def test_dsp_inserts_reuse_existing_reference_processors():
    samples = np.sin(np.arange(256)*.1).astype(np.float32)*.25
    audio = make_buffer(samples, 8000)
    f = FilterInsert(FilterSpec(8000, 500, "lowpass"))
    c = CompressorConfig(threshold_dbfs=-20, ratio=2, attack_seconds=0)
    d = DelayConfig(delay_seconds=.005, wet=.25, taps=2)
    cfg = plan({"a": audio}, (track("a", audio, inserts=(f, c, d)),))
    result = render_mix(cfg, {"a": audio})
    expected = delay(compress(biquad_filter(audio, f.spec), c), d)
    np.testing.assert_array_equal(result.audio.samples, expected.samples)
    assert result.node_reports[0].insert_count == 3


def test_bus_cycle_and_unknown_destination_rejected():
    audio = pcm(.25)
    tracks = (track("a", audio, sends=(MixSend("a"),)),)
    with pytest.raises(SequenceError, match="cycle"):
        plan({"a": audio}, tracks,
             (MixBus("a", (MixSend("b"),)), MixBus("b", (MixSend("a"),)), MixBus("master")))
    with pytest.raises(SequenceError, match="unknown"):
        plan({"a": audio}, tracks, (MixBus("master"),))


def test_muted_bus_suppresses_all_routes():
    audio = pcm(.25)
    cfg = plan({"a": audio}, (track("a", audio, sends=(MixSend("group"),)),),
               (MixBus("group", (MixSend("master"),), MixControl(muted=True)), MixBus("master")))
    np.testing.assert_array_equal(render_mix(cfg, {"a": audio}).audio.samples, 0)


def test_input_digest_and_clock_pins():
    audio = pcm(.25)
    cfg = plan({"a": audio})
    with pytest.raises(SequenceError, match="PCM SHA-256"):
        render_mix(cfg, {"a": pcm(.125)})
    with pytest.raises(SequenceError, match="clock"):
        render_mix(cfg, {"a": pcm(.25, frames=99)})
    with pytest.raises(SequenceError, match="IDs"):
        render_mix(cfg, {})
    with pytest.raises(SequenceError, match="plan SHA-256"):
        render_mix(cfg, {"a": audio}, expected_plan_sha256="0"*64)
    result = render_mix(cfg, {"a": audio})
    assert render_mix(cfg, {"a": audio}, expected_output_pcm_sha256=result.output_pcm_sha256).receipt() == result.receipt()
    with pytest.raises(SequenceError, match="output PCM"):
        render_mix(cfg, {"a": audio}, expected_output_pcm_sha256="0"*64)


def test_muted_input_still_requires_integrity():
    audio = pcm(.25)
    cfg = plan({"a": audio}, (track("a", audio, control=MixControl(muted=True)),))
    with pytest.raises(SequenceError, match="PCM SHA-256"):
        render_mix(cfg, {"a": pcm(.5)})


def test_reject_mono_balance_outside_clock_and_filter_clock():
    audio = pcm(.25)
    for control in (MixControl(balance=.1),
                    MixControl(gain_curve=AutomationCurve((Keyframe(100, 1),)))):
        with pytest.raises(SequenceError):
            plan({"a": audio}, (track("a", audio, control=control),))
    f = FilterInsert(FilterSpec(16000, 500, "lowpass"))
    with pytest.raises(SequenceError, match="Filter insert clock"):
        plan({"a": audio}, (track("a", audio, inserts=(f,)),))


def test_exponential_invalid_endpoints_rejected():
    with pytest.raises(SequenceError, match="exponential"):
        MixControl(gain_curve=AutomationCurve((Keyframe(0, 0, "exponential"), Keyframe(5, 1))))


def test_work_budget_counts_muted_inserts():
    audio = pcm(.25, frames=300000)
    f = FilterInsert(FilterSpec(8000, 500, "lowpass"), passes=4)
    with pytest.raises(SequenceLimitError, match="work"):
        plan({"a": audio}, (track("a", audio, control=MixControl(muted=True), inserts=(f, f)),))


def test_overrange_remains_explicit_not_clipped():
    audio = pcm(.75)
    cfg = plan({"a": audio}, (track("a", audio, control=MixControl(gain=2)),))
    result = render_mix(cfg, {"a": audio})
    np.testing.assert_array_equal(result.audio.samples, 1.5)
    assert result.receipt()["normalized"] is False


def test_zero_track_master_is_silent():
    cfg = MixPlan(8000, 100, 1, (), (MixBus("master"),))
    result = render_mix(cfg, {})
    np.testing.assert_array_equal(result.audio.samples, 0)
    assert result.input_digests == ()


def test_canonical_interchange_with_all_dsp_types():
    audio = pcm(.25, channels=2)
    cfg = plan({"a": audio}, (track("a", audio, inserts=(
        FilterInsert(FilterSpec(8000, 500, "lowpass")),
        CompressorConfig(), DelayConfig(),
    ), control=MixControl(gain_curve=AutomationCurve((Keyframe(0, .5), Keyframe(99, 1))))),))
    encoded = encode_mix_plan(cfg)
    decoded = parse_mix_plan(encoded)
    assert encode_mix_plan(decoded) == encoded
    assert render_mix(decoded, {"a": audio}).receipt() == render_mix(cfg, {"a": audio}).receipt()
    report = render_mix(cfg, {"a": audio}).receipt()
    expected = report.pop("receipt_sha256")
    assert expected == sha256(canonical_bytes(report)).hexdigest()


@pytest.mark.parametrize("edit", [
    lambda root: root.update(extra="unknown"),
    lambda root: root["tracks"][0].update(pcm_sha256="bad"),
    lambda root: root["tracks"][0]["control"].update(gain=True),
    lambda root: root["tracks"][0].update(inserts=[{"kind": "execute"}]),
    lambda root: root["tracks"][0].update(sends=[]),
    lambda root: root["buses"][0].update(sends=[{"bus_id": "master"}]),
])
def test_strict_json_rejects_invalid_fields(edit):
    audio = pcm(.25)
    root = json.loads(encode_mix_plan(plan({"a": audio})))
    edit(root)
    with pytest.raises(ERRORS):
        parse_mix_plan(json.dumps(root).encode())


@pytest.mark.parametrize("raw", [b"", b"null", b"\xff", b"["*17+b"]"*17,
                                b'{"schema":"a","schema":"b"}'])
def test_malformed_json(raw):
    with pytest.raises(ERRORS):
        parse_mix_plan(raw)
