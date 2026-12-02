"""Digest-guarded mixer transaction, routing and CLI tests."""
from hashlib import sha256
import json

import numpy as np
import pytest

from sonumio.audio_core.contracts import make_buffer
from sonumio.audio_core.errors import AudioContractError
from sonumio.audio_core.hashing import digest_audio
from sonumio.audio_core.sample_bank_mix_edit import MixEdit, apply_mix_edit, encode_mix_edit, parse_mix_edit
from sonumio.audio_core.sample_bank_mix_edit_cli import main
from sonumio.audio_core.sample_bank_mixer import MixBus, MixPlan, MixSend, MixTrack, render_mix
from sonumio.audio_core.sample_bank_mixer_io import encode_mix_plan, mix_plan_sha256, parse_mix_plan
from sonumio.audio_core.sample_bank_sequence import SequenceError
from sonumio.audio_core.sample_bank_sequence_io import canonical_bytes

ERRORS = (SequenceError, AudioContractError)


@pytest.fixture
def setup():
    audio = make_buffer(np.full((2, 100), .25, dtype=np.float32), 8000)
    plan = MixPlan(8000, 100, 2,
                   (MixTrack("a", digest_audio(audio), (MixSend("master"),)),),
                   (MixBus("master"),))
    return audio, plan


def edit(plan, *commands):
    return MixEdit.create(mix_plan_sha256(plan), list(commands))


def test_add_route_rename_and_apply_control(setup):
    audio, plan = setup
    transaction = edit(plan,
                       {"op": "sends", "kind": "track", "id": "a", "sends": [{"bus_id": "group"}]},
                       {"op": "add_bus", "id": "group", "sends": [{"bus_id": "master"}],
                        "control": {"gain": .5}},
                       {"op": "rename_bus", "id": "group", "new_id": "music"})
    result = apply_mix_edit(plan, transaction)
    assert result.plan.tracks[0].sends[0].bus_id == "music"
    assert np.all(render_mix(result.plan, {"a": audio}).audio.samples == .125)
    assert plan.tracks[0].sends[0].bus_id == "master"
    assert result.receipt()["command_count"] == 3


def test_remove_bus_with_reroute_same_transaction(setup):
    _, plan = setup
    group = apply_mix_edit(plan, edit(plan,
        {"op": "add_bus", "id": "group", "sends": [{"bus_id": "master"}]},
        {"op": "sends", "kind": "track", "id": "a", "sends": [{"bus_id": "group"}]},
    )).plan
    result = apply_mix_edit(group, edit(group,
        {"op": "remove_bus", "id": "group"},
        {"op": "sends", "kind": "track", "id": "a", "sends": [{"bus_id": "master"}]},
    ))
    assert result.plan == plan
    with pytest.raises(ERRORS):
        apply_mix_edit(group, edit(group, {"op": "remove_bus", "id": "group"}))


def test_cycle_in_final_transaction_rejected(setup):
    _, plan = setup
    transaction = edit(plan,
        {"op": "add_bus", "id": "first", "sends": [{"bus_id": "second"}]},
        {"op": "add_bus", "id": "second", "sends": [{"bus_id": "first"}]},
    )
    before = encode_mix_plan(plan)
    with pytest.raises(ERRORS):
        apply_mix_edit(plan, transaction)
    assert encode_mix_plan(plan) == before


def test_solo_curve_insert_and_format_edit(setup):
    _, plan = setup
    result = apply_mix_edit(plan, edit(plan,
        {"op": "solo", "id": "a", "enabled": True},
        {"op": "control", "kind": "track", "id": "a", "control": {"gain": .5}},
        {"op": "curve", "kind": "track", "id": "a", "parameter": "gain",
         "curve": {"keys": [{"frame": 0, "value": 0}, {"frame": 99, "value": 1}]}},
        {"op": "inserts", "kind": "track", "id": "a", "inserts": [
            {"kind": "filter", "spec": {"kind": "lowpass", "sample_rate": 8000, "cutoff_hz": 1000}}]},
        {"op": "format", "format": {"bits": 24, "dither_seed": 77}},
    )).plan
    assert result.tracks[0].solo
    assert result.tracks[0].control.gain == .5
    assert result.tracks[0].control.gain_curve.stop == 99
    assert len(result.tracks[0].inserts) == 1
    assert result.format.bits == 24
    cleared = apply_mix_edit(result, edit(result,
        {"op": "curve", "kind": "track", "id": "a", "parameter": "gain", "curve": None},
    )).plan
    assert cleared.tracks[0].control.gain_curve is None


@pytest.mark.parametrize("command", [
    {"op": "remove_bus", "id": "master"},
    {"op": "rename_bus", "id": "master", "new_id": "new"},
    {"op": "add_bus", "id": "master", "sends": []},
    {"op": "solo", "id": "a", "enabled": 1},
    {"op": "control", "kind": "bus", "id": "missing", "control": {}},
    {"op": "curve", "kind": "track", "id": "a", "parameter": "frequency", "curve": None},
])
def test_bad_commands_fail_atomically(setup, command):
    _, plan = setup
    with pytest.raises(ERRORS):
        apply_mix_edit(plan, edit(plan, command))


def test_edit_base_and_result_pins(setup):
    _, plan = setup
    tx = edit(plan, {"op": "format", "format": {"bits": 24}})
    result = apply_mix_edit(plan, tx)
    digest = mix_plan_sha256(result.plan)
    assert result == apply_mix_edit(plan, tx, expected_result_sha256=digest)
    with pytest.raises(ERRORS, match="base SHA"):
        apply_mix_edit(result.plan, tx)
    with pytest.raises(ERRORS, match="Edited mixer"):
        apply_mix_edit(plan, tx, expected_result_sha256="0"*64)


def test_edit_canonical_roundtrip_receipt(setup):
    _, plan = setup
    tx = edit(plan, {"op": "format", "format": {"bits": 24}})
    assert parse_mix_edit(encode_mix_edit(tx)) == tx
    receipt = apply_mix_edit(plan, tx).receipt()
    claimed = receipt.pop("receipt_sha256")
    assert claimed == sha256(canonical_bytes(receipt)).hexdigest()


def test_commands_are_not_mutable_through_caller(setup):
    _, plan = setup
    command = {"op": "format", "format": {"bits": 24}}
    tx = edit(plan, command)
    command["format"]["bits"] = 8
    tx.commands[0]["format"]["bits"] = 32
    assert apply_mix_edit(plan, tx).plan.format.bits == 24


def test_cli_outputs_plan_or_receipt(setup, tmp_path, capsys):
    _, plan = setup
    path, document = tmp_path / "plan.json", tmp_path / "edit.json"
    path.write_bytes(encode_mix_plan(plan))
    tx = edit(plan, {"op": "format", "format": {"bits": 24}})
    document.write_bytes(encode_mix_edit(tx))
    args = ["edit", str(path), str(document)]
    assert main(args) == 0
    assert parse_mix_plan(capsys.readouterr().out.encode()).format.bits == 24
    assert main([*args, "--receipt"]) == 0
    assert json.loads(capsys.readouterr().out)["command_count"] == 1
    assert main([*args, "--expected-result-sha256", "0"*64]) == 2
    assert not capsys.readouterr().out
