"""Identity-preserving mixer diff and independent-branch merge regression tests."""
from dataclasses import replace
from hashlib import sha256
import json

import numpy as np
import pytest

from sonumio.audio_core.automation import AutomationCurve, Keyframe
from sonumio.audio_core.contracts import make_buffer
from sonumio.audio_core.hashing import digest_audio
from sonumio.audio_core.sample_bank_mix_collaboration import compare_mix_plans, merge_mix_plans
from sonumio.audio_core.sample_bank_mix_collaboration_cli import main
from sonumio.audio_core.sample_bank_mixer import MixBus, MixPlan, MixSend, MixTrack, render_mix
from sonumio.audio_core.sample_bank_mixer_io import encode_mix_plan, mix_plan_sha256, parse_mix_plan
from sonumio.audio_core.sample_bank_project import ExportFormat
from sonumio.audio_core.sample_bank_sequence import SequenceError
from sonumio.audio_core.sample_bank_sequence_io import canonical_bytes


@pytest.fixture
def setup():
    audio = make_buffer(np.full((2, 100), .25, dtype=np.float32), 8000)
    plan = MixPlan(8000, 100, 2,
                   (MixTrack("a", digest_audio(audio), (MixSend("master"),)),),
                   (MixBus("master"),), archive_sha256="a"*64)
    return audio, plan


def control(plan, **fields):
    track = plan.tracks[0]
    return replace(plan, tracks=(replace(track, control=replace(track.control, **fields)),))


def check_receipt(receipt):
    body = dict(receipt)
    claimed = body.pop("receipt_sha256")
    assert claimed == sha256(canonical_bytes(body)).hexdigest()


def test_semantic_diff_reports_controls_not_pcm_identity(setup):
    _, plan = setup
    after = control(plan, gain=.5, balance=.25)
    report = compare_mix_plans(plan, after)
    assert report["change_count"] == 1
    assert not report["input_identity_changed"]
    assert report["entries"][0]["path"] == ["tracks", "a", "control"]
    assert report["entries"][0]["fields"] == ["balance", "gain"]
    check_receipt(report)


def test_merge_independent_control_fields_and_render(setup):
    audio, plan = setup
    left, right = control(plan, gain=.5), control(plan, balance=.25)
    result = merge_mix_plans(plan, left, right)
    assert result.plan.tracks[0].control.gain == .5
    assert result.plan.tracks[0].control.balance == .25
    rendered = render_mix(result.plan, {"a": audio})
    assert np.all(rendered.audio.samples[0] == .09375)
    assert np.all(rendered.audio.samples[1] == .125)
    assert result.receipt["merged"]
    assert not result.receipt["audio_rendered"]
    check_receipt(result.receipt)


def test_same_edit_and_unmodified_side(setup):
    _, plan = setup
    changed = control(plan, gain=.5)
    assert merge_mix_plans(plan, changed, changed).plan == changed
    assert merge_mix_plans(plan, plan, changed).plan == changed
    assert merge_mix_plans(plan, changed, plan).plan == changed


def test_concurrent_gain_conflict_has_no_partial_plan(setup):
    _, plan = setup
    result = merge_mix_plans(plan, control(plan, gain=.25), control(plan, gain=.75))
    assert result.plan is None
    assert not result.receipt["merged"]
    assert result.receipt["conflict_count"] == 1
    conflict = result.receipt["conflicts"][0]
    assert conflict["path"] == ["tracks", "a", "control", "gain"]
    assert conflict["base"]["value"] == 1
    assert conflict["left"]["value"] == .25
    assert conflict["right"]["value"] == .75


def test_merge_distinct_automation_keyframes(setup):
    _, plan = setup
    base_curve = AutomationCurve((Keyframe(0, 1), Keyframe(50, 1), Keyframe(99, 1)))
    plan = control(plan, gain_curve=base_curve)
    left = control(plan, gain_curve=AutomationCurve((Keyframe(0, .5), *base_curve.keys[1:])))
    right = control(plan, gain_curve=AutomationCurve((*base_curve.keys[:2], Keyframe(99, .25))))
    result = merge_mix_plans(plan, left, right)
    assert [key.value for key in result.plan.tracks[0].control.gain_curve.keys] == [.5, 1, .25]
    diff = compare_mix_plans(plan, left)
    assert diff["entries"][0]["path"][-2:] == ["keys", 0]


def test_automation_delete_versus_edit_conflict(setup):
    _, plan = setup
    plan = control(plan, gain_curve=AutomationCurve((Keyframe(0, 1),)))
    left = control(plan, gain_curve=None)
    right = control(plan, gain_curve=AutomationCurve((Keyframe(0, .5),)))
    result = merge_mix_plans(plan, left, right)
    assert result.plan is None
    assert result.receipt["conflicts"][0]["path"][-1] == "gain_curve"


def test_independent_added_buses_and_sends(setup):
    _, plan = setup
    track = plan.tracks[0]
    def with_send(name):
        return replace(plan,
                       tracks=(replace(track, sends=(*track.sends, MixSend(name, .5))),),
                       buses=(*plan.buses, MixBus(name, (MixSend("master"),))))
    result = merge_mix_plans(plan, with_send("left"), with_send("right"))
    assert result.plan is not None
    assert {send.bus_id for send in result.plan.tracks[0].sends} == {"master", "left", "right"}
    assert set(result.receipt["compiled"]["bus_order"]) == {"master", "left", "right"}


def test_individually_acyclic_edits_can_create_merge_cycle(setup):
    _, plan = setup
    a, b = MixBus("a", (MixSend("master"),)), MixBus("b", (MixSend("master"),))
    plan = replace(plan, buses=(a, b, *plan.buses))
    left = replace(plan, buses=(replace(a, sends=(MixSend("b"),)), b, plan.buses[-1]))
    right = replace(plan, buses=(a, replace(b, sends=(MixSend("a"),)), plan.buses[-1]))
    result = merge_mix_plans(plan, left, right)
    assert result.plan is None
    assert result.receipt["conflicts"][0]["reason"] == "merged-graph-invalid"


def test_input_archive_and_pcm_identity_changes_are_not_merged(setup):
    _, plan = setup
    alternatives = [
        replace(plan, archive_sha256="b"*64),
        replace(plan, tracks=(replace(plan.tracks[0], pcm_sha256="c"*64),)),
        replace(plan, frames=99),
    ]
    for left in alternatives:
        assert compare_mix_plans(plan, left)["input_identity_changed"]
        result = merge_mix_plans(plan, left, plan)
        assert result.plan is None
        assert result.receipt["conflicts"][0]["reason"] == "captured-input-or-clock-changed"


def test_format_changes_merge_with_routing(setup):
    _, plan = setup
    left = replace(plan, format=ExportFormat(24))
    right = control(plan, gain=.5)
    result = merge_mix_plans(plan, left, right)
    assert result.plan.format.bits == 24
    assert result.plan.tracks[0].control.gain == .5


def test_merge_input_and_result_pins(setup):
    _, plan = setup
    left = control(plan, gain=.5)
    right = control(plan, balance=.25)
    digest = mix_plan_sha256
    merged = merge_mix_plans(plan, left, right).plan
    assert merge_mix_plans(plan, left, right,
                           expected_base_sha256=digest(plan), expected_left_sha256=digest(left),
                           expected_right_sha256=digest(right),
                           expected_result_sha256=digest(merged)).plan == merged
    for field in ("expected_base_sha256", "expected_left_sha256",
                  "expected_right_sha256", "expected_result_sha256"):
        with pytest.raises(SequenceError, match="SHA-256"):
            merge_mix_plans(plan, left, right, **{field: "0"*64})


def test_cli_diff_merge_and_conflict(setup, tmp_path, capsys):
    _, plan = setup
    base, left, right = (tmp_path / f"{name}.json" for name in ("base", "left", "right"))
    base.write_bytes(encode_mix_plan(plan))
    left.write_bytes(encode_mix_plan(control(plan, gain=.5)))
    right.write_bytes(encode_mix_plan(control(plan, balance=.25)))
    assert main(["diff", str(base), str(left)]) == 0
    assert json.loads(capsys.readouterr().out)["change_count"] == 1
    args = ["merge", str(base), str(left), str(right)]
    assert main(args) == 0
    output = parse_mix_plan(capsys.readouterr().out.encode())
    assert output.tracks[0].control.gain == .5
    right.write_bytes(encode_mix_plan(control(plan, gain=.75)))
    assert main(args) == 3
    assert not json.loads(capsys.readouterr().out)["merged"]
