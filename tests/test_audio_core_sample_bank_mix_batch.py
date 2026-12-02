"""Independent batch preflight, quality gates, render and digest tests."""
from dataclasses import replace
from hashlib import sha256
import json

import numpy as np
import pytest

from sonumio.audio_core.errors import AudioContractError
from sonumio.audio_core.sample_bank_mix_batch import (
    BASELINE, MixBatch, MixQualityGate, MixVariant, compile_mix_batch,
    encode_mix_batch, inspect_mix_batch, mix_batch_sha256, parse_mix_batch, render_mix_batch,
)
from sonumio.audio_core.sample_bank_mix_edit import MixEdit
from sonumio.audio_core.sample_bank_mixer_io import mix_plan_sha256
from sonumio.audio_core.sample_bank_mixer_wav import load_mix_project
from sonumio.audio_core.sample_bank_sequence import SequenceError, SequenceLimitError
from sonumio.audio_core.sample_bank_sequence_io import canonical_bytes
from sonumio.audio_core.waveio import decode_wav_bytes
from test_audio_core_sample_bank_mixer_wav import mix_files
from test_audio_core_sample_bank_project import project_files

ERRORS = (SequenceError, AudioContractError)


def variant(plan, name, gain, **kwargs):
    edit = MixEdit.create(mix_plan_sha256(plan), [
        {"op": "control", "kind": "bus", "id": "master", "control": {"gain": gain}},
    ])
    return MixVariant(name, edit, **kwargs)


@pytest.fixture
def batch_setup(mix_files):
    loaded = load_mix_project(*mix_files)
    plan = loaded.plan
    batch = MixBatch(plan, (variant(plan, "quiet", .5), variant(plan, "mute", 0)))
    return batch, loaded.archive


def test_preflight_canonical_order_and_inspection(batch_setup):
    batch, stems = batch_setup
    compiled = compile_mix_batch(batch)
    assert [item.id for item in compiled.variants] == [BASELINE, "mute", "quiet"]
    report = inspect_mix_batch(batch, stems)
    assert report["compiled"] == compiled.record()
    assert not report["audio_rendered"]
    assert report["archive_sha256"] == batch.base.archive_sha256
    assert report["batch_sha256"] == mix_batch_sha256(batch)
    assert not report["original_source_replay_verified"]


def test_batch_render_against_pcm_oracle(batch_setup):
    batch, stems = batch_setup
    rendered = render_mix_batch(batch, stems)
    results = {item.id: item for item in rendered.outputs}
    baseline = decode_wav_bytes(results[BASELINE].wav).samples
    muted = decode_wav_bytes(results["mute"].wav).samples
    quiet = decode_wav_bytes(results["quiet"].wav).samples
    assert np.all(muted == 0)
    assert np.allclose(quiet, baseline * .5, atol=2 / 32768)
    expected = quiet.astype(np.float64) - baseline
    assert results["quiet"].baseline_comparison["difference_peak"] == pytest.approx(
        np.max(np.abs(expected)),
    )
    assert results["mute"].baseline_comparison["coherence"] is None
    assert results[BASELINE].baseline_comparison is None
    assert rendered.receipt["all_quality_gates_passed"]
    assert rendered.receipt["aggregate_wav_bytes"] == sum(len(item.wav) for item in rendered.outputs)


def test_batch_order_does_not_affect_canonical_bytes_or_output(batch_setup):
    batch, stems = batch_setup
    reordered = replace(batch, variants=tuple(reversed(batch.variants)))
    assert encode_mix_batch(batch) == encode_mix_batch(reordered)
    assert render_mix_batch(batch, stems) == render_mix_batch(reordered, stems)


def test_batch_roundtrip_and_receipt_hash(batch_setup):
    batch, stems = batch_setup
    parsed = parse_mix_batch(encode_mix_batch(batch))
    assert encode_mix_batch(parsed) == encode_mix_batch(batch)
    body = render_mix_batch(parsed, stems).receipt
    claimed = body.pop("receipt_sha256")
    assert claimed == sha256(canonical_bytes(body)).hexdigest()


def test_failed_quality_gate_does_not_return_partial_result(batch_setup):
    batch, stems = batch_setup
    muted = next(item for item in batch.variants if item.id == "mute")
    bad = replace(muted, quality=MixQualityGate(min_rms=.01))
    failed = replace(batch, variants=(bad,))
    with pytest.raises(ERRORS, match="RMS quality gate"):
        render_mix_batch(failed, stems)


def test_baseline_peak_gate(batch_setup):
    batch, stems = batch_setup
    failed = replace(batch, baseline_quality=MixQualityGate(max_peak=.001))
    with pytest.raises(ERRORS, match="peak quality gate"):
        render_mix_batch(failed, stems)


def test_correct_pins_and_wrong_variant_pins(batch_setup):
    batch, stems = batch_setup
    original = render_mix_batch(batch, stems)
    baseline = original.outputs[0]
    quiet = next(item for item in original.outputs if item.id == "quiet")
    source = next(item for item in batch.variants if item.id == "quiet")
    pinned = replace(source,
                     expected_mix_sha256=quiet.receipt["plan_sha256"],
                     expected_wav_sha256=quiet.receipt["wav_sha256"])
    changed = replace(batch, variants=(pinned,),
                      expected_baseline_wav_sha256=baseline.receipt["wav_sha256"])
    assert render_mix_batch(changed, stems).outputs[1].wav == quiet.wav
    with pytest.raises(ERRORS):
        compile_mix_batch(replace(changed, variants=(replace(pinned, expected_mix_sha256="0"*64),)))
    with pytest.raises(ERRORS):
        render_mix_batch(replace(changed, variants=(replace(pinned, expected_wav_sha256="0"*64),)), stems)


def test_wrong_base_digest_and_duplicate_variants(batch_setup):
    batch, _ = batch_setup
    with pytest.raises(ERRORS):
        replace(batch, variants=(batch.variants[0], batch.variants[0]))
    with pytest.raises(ERRORS):
        replace(batch, base=replace(batch.base, archive_sha256="0"*64))
    with pytest.raises(ERRORS):
        replace(batch.variants[0], id=BASELINE)


def test_preflight_rejects_invalid_variant_graph_before_render(batch_setup):
    batch, _ = batch_setup
    edit = MixEdit.create(mix_plan_sha256(batch.base), [
        {"op": "sends", "kind": "track", "id": batch.base.tracks[0].source_id,
         "sends": [{"bus_id": "missing"}]},
    ])
    changed = replace(batch, variants=(MixVariant("bad", edit),))
    with pytest.raises(ERRORS):
        compile_mix_batch(changed)


def test_preflight_total_work_budget(batch_setup, monkeypatch):
    from sonumio.audio_core import sample_bank_mix_batch as module
    batch, _ = batch_setup
    monkeypatch.setattr(module, "MAX_BATCH_SAMPLE_WORK", 1)
    with pytest.raises(SequenceLimitError, match="aggregate processing"):
        compile_mix_batch(batch)


def test_preflight_total_wav_budget(batch_setup, monkeypatch):
    from sonumio.audio_core import sample_bank_mix_batch as module
    batch, _ = batch_setup
    monkeypatch.setattr(module, "MAX_BATCH_WAV_BYTES", 44)
    with pytest.raises(SequenceLimitError, match="aggregate WAV"):
        compile_mix_batch(batch)


@pytest.mark.parametrize("fields", [
    {"max_peak": 0}, {"max_peak": 1.01}, {"min_rms": .8, "max_rms": .1},
    {"max_rms": float("inf")}, {"min_rms": True},
])
def test_gate_validation(fields):
    with pytest.raises(ERRORS):
        MixQualityGate(**fields)


@pytest.mark.parametrize("change", [
    lambda root: root.update(extra=1),
    lambda root: root["variants"][0].update(id="../bad"),
    lambda root: root["variants"][0]["quality"].update(unknown=1),
    lambda root: root["variants"][0]["edit"].update(base_mix_sha256="0"*64),
])
def test_strict_batch_json(batch_setup, change):
    batch, _ = batch_setup
    root = json.loads(encode_mix_batch(batch))
    change(root)
    with pytest.raises(ERRORS):
        parse_mix_batch(json.dumps(root).encode())


def test_rejected_baseline_never_reaches_wav_encoder(batch_setup, monkeypatch):
    from sonumio.audio_core import sample_bank_mixer_wav as module
    batch, stems = batch_setup

    def forbidden(*args, **kwargs):
        pytest.fail("Rejected baseline reached WAV encoding")

    monkeypatch.setattr(module, "encode_stem", forbidden)
    failed = replace(batch, baseline_quality=MixQualityGate(max_peak=.1))
    with pytest.raises(ERRORS, match="baseline failed sample peak"):
        render_mix_batch(failed, stems)


def test_rejected_variant_never_encodes_or_renders_following_variant(batch_setup, monkeypatch):
    from sonumio.audio_core import sample_bank_mixer_wav as module
    batch, stems = batch_setup
    encoded = []
    rendered = []
    original_encoder = module.encode_stem
    original_renderer = module.render_mix

    def record_encoder(audio, settings):
        encoded.append(float(np.max(np.abs(audio.samples))))
        return original_encoder(audio, settings)

    def record_renderer(plan, inputs, **kwargs):
        rendered.append(plan.buses[0].control.gain)
        return original_renderer(plan, inputs, **kwargs)

    monkeypatch.setattr(module, "encode_stem", record_encoder)
    monkeypatch.setattr(module, "render_mix", record_renderer)
    failed = replace(batch, variants=(
        variant(batch.base, "a-reject", 4, quality=MixQualityGate(max_peak=.9)),
        variant(batch.base, "z-later", .5),
    ))
    with pytest.raises(ERRORS, match="a-reject failed sample peak"):
        render_mix_batch(failed, stems)
    assert encoded == [.375]
    assert rendered == [1, 4]


def test_quality_gate_boundaries_are_inclusive_and_use_float_render(batch_setup):
    batch, stems = batch_setup
    baseline = render_mix_batch(batch, stems).outputs[0]
    stats = baseline.receipt["render"]
    gate = MixQualityGate(max_peak=stats["output_peak"],
                          min_rms=stats["output_rms"],
                          max_rms=stats["output_rms"])
    result = render_mix_batch(replace(batch, baseline_quality=gate), stems)
    assert result.outputs[0].wav == baseline.wav
    gate.check(BASELINE, baseline.receipt)
    gate.check_render(BASELINE, stats)


def test_gate_reports_rms_before_output_digest_mismatch(batch_setup):
    batch, stems = batch_setup
    failed = replace(batch, baseline_quality=MixQualityGate(min_rms=.9),
                     expected_baseline_wav_sha256="0"*64)
    with pytest.raises(ERRORS, match="baseline failed RMS"):
        render_mix_batch(failed, stems)
