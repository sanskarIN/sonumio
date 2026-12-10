"""Exact tempo mapping and immutable automation compilation tests."""
from dataclasses import replace
from hashlib import sha256
import json

import numpy as np
import pytest

from sonumio.audio_core.automation import AutomationCurve, Keyframe
from sonumio.audio_core.contracts import make_buffer
from sonumio.audio_core.errors import AudioContractError
from sonumio.audio_core.hashing import digest_audio
from sonumio.audio_core.sample_bank_mix_automation import (
    TickAutomation, TickKey, TickLane, compile_tick_automation,
    encode_tick_automation, parse_tick_automation, automation_sha256,
)
from sonumio.audio_core.sample_bank_mixer import MixBus, MixPlan, MixSend, MixTrack, render_mix
from sonumio.audio_core.sample_bank_mixer_io import mix_plan_sha256
from sonumio.audio_core.sample_bank_sequence import SequenceError, TempoMap, TempoPoint
from sonumio.audio_core.sample_bank_sequence_io import canonical_bytes

ERRORS = (SequenceError, AudioContractError)


@pytest.fixture
def fixture():
    audio = make_buffer(np.full((2, 12000), .25, dtype=np.float32), 8000)
    plan = MixPlan(8000, 12000, 2,
                   (MixTrack("a", digest_audio(audio), (MixSend("master"),)),),
                   (MixBus("master"),))
    tempo = TempoMap(480, (TempoPoint(0, 500000), TempoPoint(480, 1000000)))
    return audio, plan, tempo


def document(plan, tempo, *lanes):
    return TickAutomation(mix_plan_sha256(plan), tempo, lanes)


def test_piecewise_tempo_maps_keys_exactly(fixture):
    audio, plan, tempo = fixture
    lane = TickLane("track", "a", "gain", (TickKey(0, 0), TickKey(480, 1),
                                          TickKey(720, .5, "step")))
    result = compile_tick_automation(plan, document(plan, tempo, lane))
    curve = result.plan.tracks[0].control.gain_curve
    assert [key.frame for key in curve.keys] == [0, 4000, 8000]
    assert result.mappings[0][-1] == ((0, 0), (480, 4000), (720, 8000))
    assert plan.tracks[0].control.gain_curve is None
    samples = render_mix(result.plan, {"a": audio}).audio.samples
    assert samples[0, 0] == 0
    assert samples[0, 4000] == .25
    assert samples[0, 8000] == .125


def test_multiple_lanes_same_node_are_applied_together(fixture):
    _, plan, tempo = fixture
    gain = TickLane("track", "a", "gain", (TickKey(0, .5),))
    pan = TickLane("track", "a", "balance", (TickKey(0, -1),))
    bus = TickLane("bus", "master", "gain", (TickKey(0, .8),))
    result = compile_tick_automation(plan, document(plan, tempo, gain, bus, pan))
    assert result.plan.tracks[0].control.gain_curve.value_at(0) == .5
    assert result.plan.tracks[0].control.balance_curve.value_at(0) == -1
    assert result.plan.buses[0].control.gain_curve.value_at(0) == .8


def test_colliding_ticks_fail_without_merging(fixture):
    _, plan, _ = fixture
    tempo = TempoMap(9600, (TempoPoint(0, 150000),))
    lane = TickLane("track", "a", "gain", (TickKey(0, 0), TickKey(1, 1)))
    with pytest.raises(ERRORS, match="collide"):
        compile_tick_automation(plan, document(plan, tempo, lane))


def test_key_at_exclusive_end_rejected(fixture):
    _, plan, tempo = fixture
    lane = TickLane("track", "a", "gain", (TickKey(960, 1),))
    with pytest.raises(ERRORS, match="beyond"):
        compile_tick_automation(plan, document(plan, tempo, lane))


def test_duplicate_and_missing_targets(fixture):
    _, plan, tempo = fixture
    lane = TickLane("track", "a", "gain", (TickKey(0, 1),))
    with pytest.raises(ERRORS, match="Duplicate"):
        document(plan, tempo, lane, lane)
    with pytest.raises(ERRORS, match="unknown"):
        compile_tick_automation(plan, document(plan, tempo, replace(lane, node_id="missing")))


def test_existing_curves_require_explicit_replacement(fixture):
    _, plan, tempo = fixture
    track = plan.tracks[0]
    original = AutomationCurve((Keyframe(0, .2),))
    plan = replace(plan, tracks=(replace(track, control=replace(track.control, gain_curve=original)),))
    lane = TickLane("track", "a", "gain", (TickKey(0, 1),))
    doc = document(plan, tempo, lane)
    with pytest.raises(ERRORS, match="existing"):
        compile_tick_automation(plan, doc)
    result = compile_tick_automation(plan, doc, overwrite_curves=True)
    assert result.plan.tracks[0].control.gain_curve.value_at(0) == 1
    assert plan.tracks[0].control.gain_curve is original


def test_base_pin_prevents_stale_edit(fixture):
    _, plan, tempo = fixture
    lane = TickLane("track", "a", "gain", (TickKey(0, 1),))
    doc = replace(document(plan, tempo, lane), base_mix_sha256="0"*64)
    with pytest.raises(ERRORS, match="base mix"):
        compile_tick_automation(plan, doc)


@pytest.mark.parametrize("keys,parameter", [
    ((TickKey(0, -1),), "gain"),
    ((TickKey(0, 2),), "balance"),
    ((TickKey(0, 0, "exponential"), TickKey(2, 1)), "gain"),
    ((TickKey(2, 1), TickKey(0, 1)), "gain"),
])
def test_invalid_lane_contracts(keys, parameter):
    with pytest.raises(ERRORS):
        TickLane("track", "a", parameter, keys)


def test_canonical_roundtrip_and_receipt(fixture):
    _, plan, tempo = fixture
    first = TickLane("track", "a", "gain", (TickKey(0, 1),))
    second = TickLane("bus", "master", "gain", (TickKey(0, .8),))
    doc = document(plan, tempo, first, second)
    assert automation_sha256(doc) == automation_sha256(replace(doc, lanes=(second, first)))
    parsed = parse_tick_automation(encode_tick_automation(doc))
    assert encode_tick_automation(parsed) == encode_tick_automation(doc)
    receipt = compile_tick_automation(plan, parsed).receipt()
    claimed = receipt.pop("receipt_sha256")
    assert claimed == sha256(canonical_bytes(receipt)).hexdigest()


@pytest.mark.parametrize("mutation", [
    lambda root: root.update(extra=True),
    lambda root: root["tempo"]["points"][0].update(tick=1),
    lambda root: root["lanes"][0].update(parameter="cutoff"),
    lambda root: root["lanes"][0]["keys"][0].update(tick=True),
])
def test_strict_automation_json(fixture, mutation):
    _, plan, tempo = fixture
    lane = TickLane("track", "a", "gain", (TickKey(0, 1),))
    root = json.loads(encode_tick_automation(document(plan, tempo, lane)))
    mutation(root)
    with pytest.raises(ERRORS):
        parse_tick_automation(json.dumps(root).encode())
