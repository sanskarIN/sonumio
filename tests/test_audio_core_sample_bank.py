from dataclasses import replace

import numpy as np
import pytest

from sonumio.audio_core.contracts import AudioLayout, make_buffer
from sonumio.audio_core.sample_slicer import SampleSlice
from sonumio.audio_core.sample_bank_sequence import Arrangement, Pattern, Placement, Step, TempoMap, TempoPoint, SequenceError, SequenceLimitError
from sonumio.audio_core.sample_bank_sequence_render import render_arrangement
from sonumio.audio_core.sample_bank import BankSource, BankSlice, SampleBank, BankRenderPins, bind_bank, compile_bank, render_bank


def pcm(value=.2, channels=1, rate=8000, frames=400):
    return make_buffer(np.full((channels, frames), value, dtype=np.float32), rate)


def plan(steps, *, channels=2, gain=.5, end_tick=480):
    return Arrangement(TempoMap(480, (TempoPoint(0, 500000),)), end_tick,
                       (Pattern("p", 480, steps),), (Placement("a", "p", 0),),
                       channels=channels, gain=gain)


def bank():
    return SampleBank((BankSource("kick", pcm(.25)), BankSource("snare", pcm(.5))),
                      (BankSlice("kick", SampleSlice(0, 100)), BankSlice("snare", SampleSlice(0, 100))))


def test_two_sources_mix_exact_mono_and_global_polyphony():
    source_bank = bank()
    arrangement = plan((Step("k", 0, 0, fade_frames=0), Step("s", 0, 1, fade_frames=0)), channels=1, gain=1)
    result = render_bank(source_bank, arrangement)
    np.testing.assert_array_equal(result.audio.samples[0, :100], .75)
    np.testing.assert_array_equal(result.audio.samples[0, 100:], 0)
    assert result.schedule.peak_polyphony == 2
    assert [report.peak_polyphony for report in result.source_reports] == [1, 1]
    assert result.output_peak == .75


def test_mixed_stereo_and_mono_pan():
    mixed = SampleBank((BankSource("stereo", pcm(.2, channels=2)), BankSource("mono", pcm(.4))),
                       (BankSlice("stereo", SampleSlice(0, 100)), BankSlice("mono", SampleSlice(0, 100))))
    arrangement = plan((Step("a", 0, 0, fade_frames=0), Step("b", 0, 1, pan=1, fade_frames=0)), gain=1)
    result = render_bank(mixed, arrangement)
    np.testing.assert_allclose(result.audio.samples[:, :100], np.broadcast_to([[.2], [.6]], (2, 100)), atol=1e-7)
    assert result.audio.spec.layout == AudioLayout.for_channels(2)


def test_single_source_bank_matches_sampler():
    source = pcm(.4)
    slices = (SampleSlice(0, 100), SampleSlice(200, 300))
    source_bank = SampleBank((BankSource("only", source),), tuple(BankSlice("only", span) for span in slices))
    arrangement = plan((Step("a", 0, 0, pan=.5), Step("b", 120, 1, rate=.5, reverse=True)))
    first = render_bank(source_bank, arrangement)
    second = render_arrangement(source, slices, arrangement)
    np.testing.assert_array_equal(first.audio.samples, second.audio.samples)
    assert first.output_pcm_sha256 == second.output_pcm_sha256


def test_global_slot_map_preserves_interleaved_indices():
    source_bank = SampleBank((BankSource("a", pcm(.125)), BankSource("b", pcm(.25))),
        (BankSlice("b", SampleSlice(0, 100)), BankSlice("a", SampleSlice(0, 50)), BankSlice("b", SampleSlice(100, 200))))
    arrangement = plan((Step("x", 0, 2, fade_frames=0), Step("y", 120, 1, fade_frames=0)), channels=1, gain=1)
    rendered = render_bank(source_bank, arrangement)
    np.testing.assert_array_equal(rendered.audio.samples[0, :100], .25)
    np.testing.assert_array_equal(rendered.audio.samples[0, 1000:1050], .125)
    assert rendered.binding.sources[0].global_indices == (1,)
    assert rendered.binding.sources[1].global_indices == (0, 2)


def test_bank_source_order_does_not_affect_receipt_or_pcm():
    source_bank = bank()
    arrangement = plan((Step("a", 0, 0), Step("b", 0, 1)))
    first = render_bank(source_bank, arrangement)
    second = render_bank(replace(source_bank, sources=source_bank.sources[::-1]), arrangement)
    assert first.receipt() == second.receipt()
    np.testing.assert_array_equal(first.audio.samples, second.audio.samples)


def test_gain_and_unused_sources_bound_to_receipt():
    source_bank = bank()
    arrangement = plan((Step("a", 0, 0, fade_frames=0),), channels=1, gain=1)
    baseline = render_bank(source_bank, arrangement)
    modified = render_bank(replace(source_bank, sources=(replace(source_bank.sources[0], gain=.5), source_bank.sources[1])), arrangement)
    np.testing.assert_array_equal(modified.audio.samples, baseline.audio.samples * .5)
    assert baseline.binding.digest != modified.binding.digest
    assert len(baseline.binding.sources) == 2
    assert len(baseline.source_reports) == 1


def test_bank_digest_and_all_pins():
    source_bank = bank()
    arrangement = plan((Step("a", 0, 0), Step("b", 120, 1)))
    baseline = render_bank(source_bank, arrangement)
    pins = BankRenderPins(baseline.binding.digest, baseline.arrangement_sha256,
                          baseline.schedule_sha256, baseline.output_pcm_sha256)
    assert render_bank(source_bank, arrangement, pins=pins).receipt() == baseline.receipt()
    for field in ("bank", "arrangement", "schedule", "output_pcm"):
        with pytest.raises(SequenceError, match="SHA-256 mismatch"):
            render_bank(source_bank, arrangement, pins=replace(pins, **{field: "0" * 64}))
    bad_source = replace(source_bank.sources[0], expected_pcm_sha256="0" * 64)
    with pytest.raises(SequenceError, match="Bank source kick"):
        bind_bank(replace(source_bank, sources=(bad_source, source_bank.sources[1])))


@pytest.mark.parametrize("edit", [lambda b: replace(b, sources=(b.sources[0], b.sources[0])),
    lambda b: replace(b, slices=(BankSlice("unknown", SampleSlice(0, 100)),)),
    lambda b: replace(b, slices=(BankSlice("kick", SampleSlice(0, 500)), b.slices[1])),
    lambda b: replace(b, slices=(b.slices[0],)),
    lambda b: replace(b, sources=(b.sources[0], BankSource("snare", pcm(rate=16000))))])
def test_bank_validation(edit):
    with pytest.raises(SequenceError):
        edit(bank())


def test_stereo_downmix_and_pan_rejected_even_for_unused_steps():
    source_bank = SampleBank((BankSource("s", pcm(channels=2)),), (BankSlice("s", SampleSlice(0, 100)),))
    with pytest.raises(SequenceError, match="downmixed"):
        compile_bank(source_bank, plan((Step("a", 0, 0),), channels=1))
    with pytest.raises(SequenceError, match="pan remapping"):
        compile_bank(source_bank, plan((Step("a", 0, 0, pan=.4, probability_ppm=0),)))


def test_custom_stereo_labels_are_not_silently_remapped():
    custom = make_buffer(np.zeros((2, 100), dtype=np.float32), 8000,
                         layout=AudioLayout(2, "discrete", ("R", "L")))
    with pytest.raises(SequenceError, match="standard L/R"):
        BankSource("custom", custom)


def test_global_polyphony_enforced_across_sources():
    steps = tuple(Step(f"step{i}", 0, i % 2) for i in range(65))
    with pytest.raises(SequenceLimitError, match="polyphony"):
        compile_bank(bank(), plan(steps))


def test_bank_output_budget_preflight():
    source = BankSource("s", pcm(rate=192000))
    source_bank = SampleBank((source,), (BankSlice("s", SampleSlice(0, 100)),))
    with pytest.raises(SequenceLimitError, match="output PCM"):
        compile_bank(source_bank, plan((Step("a", 0, 0),), end_tick=480 * 30))


def test_overrange_is_not_normalized():
    source_bank = SampleBank((BankSource("a", pcm(.8)), BankSource("b", pcm(.8))),
                            (BankSlice("a", SampleSlice(0, 100)), BankSlice("b", SampleSlice(0, 100))))
    result = render_bank(source_bank, plan((Step("a", 0, 0, fade_frames=0), Step("b", 0, 1, fade_frames=0)), channels=1, gain=1))
    assert result.output_peak > 1
    assert result.receipt()["normalized"] is False


def test_empty_bank_score_is_silent_with_all_sources_verified():
    source_bank = bank()
    result = render_bank(source_bank, plan(()))
    assert len(result.binding.sources) == 2
    assert result.source_reports == ()
    assert result.schedule.peak_polyphony == 0
    np.testing.assert_array_equal(result.audio.samples, 0)


def test_schedule_digest_binds_actual_source_topology():
    mono = SampleBank((BankSource("a", pcm()),), (BankSlice("a", SampleSlice(0, 100)),))
    stereo = SampleBank((BankSource("a", pcm(channels=2)),), mono.slices)
    arrangement = plan((Step("a", 0, 0),))
    first = compile_bank(mono, arrangement)
    second = compile_bank(stereo, arrangement)
    assert first.clock.triggers == second.clock.triggers
    assert first.digest != second.digest
    assert second.as_dict()["slots"] == [{"source_id": "a", "channels": 2}]
    assert "source_channels" not in second.as_dict()
