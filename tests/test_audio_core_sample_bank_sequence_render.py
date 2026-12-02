from dataclasses import replace

import numpy as np
import pytest

from sonumio.audio_core.contracts import AudioLayout, make_buffer
from sonumio.audio_core.sample_slicer import SampleSlice, SamplerSettings, SamplerTrigger, render_sampler
from sonumio.audio_core.sample_bank_sequence import Arrangement, Pattern, Placement, Step, TempoMap, TempoPoint, SequenceError
from sonumio.audio_core.sample_bank_sequence_render import render_arrangement


def arrangement(steps, *, channels=1, gain=1., placements=None):
    if placements is None:
        placements = (Placement("a", "beat", 0),)
    return Arrangement(TempoMap(480, (TempoPoint(0, 500_000),)), 480,
                       (Pattern("beat", 480, steps),), placements, channels=channels, gain=gain)


def source():
    return make_buffer(np.linspace(-.8, .8, 400, dtype=np.float32), 8000)


def test_render_matches_direct_sampler_bitwise():
    pcm = source()
    spans = (SampleSlice(0, 100), SampleSlice(200, 300))
    plan = arrangement((Step("a", 0, 0, fade_frames=0),
                        Step("b", 240, 1, rate=.5, reverse=True, fade_frames=0)))
    actual = render_arrangement(pcm, spans, plan)
    expected = render_sampler(pcm, spans, (SamplerTrigger(0, 0, fade_frames=0),
                             SamplerTrigger(2000, 1, rate=.5, reverse=True, fade_frames=0)),
                              SamplerSettings(4000, 1, 1.))
    np.testing.assert_array_equal(actual.audio.samples, expected.audio.samples)
    assert actual.sampler.report == expected.report
    assert len(actual.schedule_sha256) == len(actual.arrangement_sha256) == 64


def test_render_stereo_pan_and_source_immutable():
    pcm = source()
    original = pcm.samples.copy()
    plan = arrangement((Step("a", 0, 0, pan=-1, fade_frames=0),), channels=2, gain=.5)
    result = render_arrangement(pcm, (SampleSlice(0, 100),), plan)
    np.testing.assert_array_equal(result.audio.samples[0, :100], original[0, :100] * .5)
    np.testing.assert_allclose(result.audio.samples[1], 0, atol=1e-12)
    np.testing.assert_array_equal(pcm.samples, original)
    assert not result.audio.samples.flags.writeable


def test_stereo_native_layout_preserved():
    pcm = make_buffer(np.zeros((2, 400), dtype=np.float32), 8000,
                      layout=AudioLayout(2, "discrete", ("custom-L", "custom-R")))
    result = render_arrangement(pcm, (SampleSlice(0, 100),),
                                arrangement((Step("a", 0, 0),), channels=2))
    assert result.audio.spec.layout == pcm.spec.layout


def test_muted_plan_produces_silence_and_explicit_receipt():
    plan = arrangement((Step("a", 0, 0),), placements=(Placement("a", "beat", 0, muted=True),))
    result = render_arrangement(source(), (SampleSlice(0, 100),), plan)
    assert result.schedule.muted_hits == 1
    assert result.sampler.report.trigger_count == 0
    np.testing.assert_array_equal(result.audio.samples, 0)


def test_invalid_actual_source_slice_rejected():
    plan = arrangement((Step("a", 0, 0),))
    with pytest.raises(SequenceError):
        render_arrangement(source(), (SampleSlice(0, 500),), plan)
    with pytest.raises(SequenceError):
        render_arrangement(source(), (), plan)


def test_render_deterministic_under_reordered_steps():
    steps = (Step("a", 0, 0, velocity=.8), Step("b", 0, 0, velocity=.4), Step("c", 1, 0, velocity=.6))
    plan = arrangement(steps)
    reordered = replace(plan, patterns=(replace(plan.patterns[0], steps=steps[::-1]),))
    pcm = source()
    slices = (SampleSlice(0, 100),)
    first = render_arrangement(pcm, slices, plan)
    second = render_arrangement(pcm, slices, reordered)
    np.testing.assert_array_equal(first.audio.samples, second.audio.samples)
    assert first.schedule_sha256 == second.schedule_sha256
    assert first.arrangement_sha256 == second.arrangement_sha256


def test_verified_render_binds_pcm_slice_geometry_and_output():
    from sonumio.audio_core.sample_bank_sequence_render import RenderPins, verify_render_receipt
    import json
    pcm = source()
    plan = arrangement((Step("a", 0, 0, fade_frames=0),))
    slices = (SampleSlice(0, 100, "one"),)
    first = render_arrangement(pcm, slices, plan)
    pins = RenderPins(first.source.source_pcm_sha256, first.source.digest,
                      first.arrangement_sha256, first.schedule_sha256, first.output_pcm_sha256)
    second = render_arrangement(pcm, slices, plan, pins=pins)
    receipt = json.loads(json.dumps(first.receipt()))
    verify_render_receipt(receipt, second, expected_receipt_sha256=receipt["receipt_sha256"])
    altered = render_arrangement(pcm, (SampleSlice(100, 200, "one"),), plan)
    assert altered.schedule_sha256 == first.schedule_sha256
    assert altered.source.digest != first.source.digest
    assert altered.output_pcm_sha256 != first.output_pcm_sha256
    with pytest.raises(SequenceError, match="Source binding"):
        render_arrangement(pcm, (SampleSlice(100, 200, "one"),), plan, pins=pins)


@pytest.mark.parametrize("field", ["source_pcm", "slices", "arrangement", "schedule", "output_pcm"])
def test_each_render_pin_fails_closed(field):
    from sonumio.audio_core.sample_bank_sequence_render import RenderPins
    pcm = source()
    plan = arrangement((Step("a", 0, 0),))
    with pytest.raises(SequenceError, match="SHA-256 mismatch"):
        render_arrangement(pcm, (SampleSlice(0, 100),), plan, pins=RenderPins(**{field: "0" * 64}))


def test_receipt_tampering_and_forged_digest_rejected():
    from hashlib import sha256
    from sonumio.audio_core.sample_bank_sequence_render import verify_render_receipt
    from sonumio.audio_core.sample_bank_sequence_io import canonical_bytes
    result = render_arrangement(source(), (SampleSlice(0, 100),), arrangement((Step("a", 0, 0),)))
    receipt = result.receipt()
    receipt["output_frames"] += 1
    receipt.pop("receipt_sha256")
    receipt["receipt_sha256"] = sha256(canonical_bytes(receipt)).hexdigest()
    with pytest.raises(SequenceError, match="does not match"):
        verify_render_receipt(receipt, result)


def test_changed_source_pcm_and_layout_are_distinguished():
    from sonumio.audio_core.sample_bank_sequence_render import bind_source
    original = source()
    altered = make_buffer(original.samples * .5, original.sample_rate)
    layout = make_buffer(original.samples, original.sample_rate, layout=AudioLayout(1, "discrete", ("custom",)))
    spans = (SampleSlice(0, 100),)
    first = bind_source(original, spans)
    second = bind_source(altered, spans)
    third = bind_source(layout, spans)
    assert first.source_pcm_sha256 != second.source_pcm_sha256
    assert first.source_pcm_sha256 == third.source_pcm_sha256
    assert first.digest != third.digest
