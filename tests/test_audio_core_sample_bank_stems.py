"""Exact source stem capture, bounded retention and quantized mix metrics."""
from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest

from sonumio.audio_core.contracts import AudioLayout, make_buffer
from sonumio.audio_core.dither import QuantizationSettings
from sonumio.audio_core.sample_bank import BankSource, BankSlice, SampleBank, BankRenderPins, render_bank
from sonumio.audio_core.sample_bank_project import ExportFormat, encode_project, load_project, render_project
from sonumio.audio_core.sample_bank_stems import (
    BankStem, encode_stem, reconstruct_master, render_bank_stems,
    render_project_stems, stem_dither_seed, quantized_reconstruction_error,
)
from sonumio.audio_core.sample_bank_sequence import (
    Arrangement, Pattern, Placement, Step, TempoMap, TempoPoint, SequenceError, SequenceLimitError,
)
from sonumio.audio_core.sample_bank_sequence_io import canonical_bytes
from sonumio.audio_core.sample_slicer import SampleSlice
from test_audio_core_sample_bank_project import project_files, write_source


def test_exact_source_stems_and_master_parity(project_files):
    project, path, sources = project_files
    loaded = load_project(path, bindings=sources)
    result = render_bank_stems(loaded.bank, project.arrangement)
    master = render_bank(loaded.bank, project.arrangement)
    assert result.master.receipt() == master.receipt()
    assert [stem.source_id for stem in result.stems] == ["a", "b"]
    np.testing.assert_array_equal(result.stems[0].audio.samples[0, :100], .25)
    np.testing.assert_array_equal(result.stems[1].audio.samples[0, :100], .125)
    rebuilt = reconstruct_master(result.stems[::-1], result.master.audio.spec)
    np.testing.assert_array_equal(rebuilt.samples, result.master.audio.samples)
    assert result.receipt()["exact_unquantized_reconstruction"]


def test_inactive_source_optional_silence(project_files):
    project, path, sources = project_files
    pattern = replace(project.arrangement.patterns[0], steps=(project.arrangement.patterns[0].steps[0],))
    arrangement = replace(project.arrangement, patterns=(pattern,))
    loaded = load_project(path, bindings=sources)
    all_stems = render_bank_stems(loaded.bank, arrangement)
    active = render_bank_stems(loaded.bank, arrangement, include_silent=False)
    assert [stem.source_id for stem in active.stems] == ["a"]
    assert len(all_stems.stems) == 2 and all_stems.stems[1].trigger_count == 0
    np.testing.assert_array_equal(all_stems.stems[1].audio.samples, 0)
    np.testing.assert_array_equal(active.master.audio.samples, all_stems.master.audio.samples)


def test_empty_arrangement_returns_zero_master_and_optional_empty_stems(project_files):
    project, path, sources = project_files
    loaded = load_project(path, bindings=sources)
    arrangement = replace(project.arrangement, placements=())
    result = render_bank_stems(loaded.bank, arrangement, include_silent=False)
    assert result.stems == ()
    np.testing.assert_array_equal(result.master.audio.samples, 0)
    assert render_bank_stems(loaded.bank, arrangement).stems[0].trigger_count == 0


def test_retention_budget_precedes_allocation():
    pcm = make_buffer(np.zeros(100, dtype=np.float32), 8000)
    sources = tuple(BankSource(f"s{i}", pcm) for i in range(16))
    bank = SampleBank(sources, tuple(BankSlice(source.id, SampleSlice(0, 100)) for source in sources))
    arrangement = Arrangement(TempoMap(480, (TempoPoint(0, 500000),)), 480*100,
                              (Pattern("p", 480, ()),), (), channels=2)
    with pytest.raises(SequenceLimitError, match="Retained source stems"):
        render_bank_stems(bank, arrangement)


def test_stem_pin_validation_and_reconstruction_validation(project_files):
    project, path, sources = project_files
    loaded = load_project(path, bindings=sources)
    result = render_bank_stems(loaded.bank, project.arrangement)
    with pytest.raises(SequenceError, match="SHA-256"):
        render_bank_stems(loaded.bank, project.arrangement, pins=BankRenderPins(output_pcm="0"*64))
    with pytest.raises(SequenceError, match="Duplicate"):
        reconstruct_master((result.stems[0], result.stems[0]), result.master.audio.spec)
    short = BankStem("short", make_buffer(np.zeros(100, dtype=np.float32), 8000), 0, 0)
    with pytest.raises(SequenceError, match="exact output clock"):
        reconstruct_master((short,), result.master.audio.spec)


def test_custom_mono_source_is_canonicalized_for_stem():
    pcm = make_buffer(np.ones(100, dtype=np.float32)*.25, 8000,
                      layout=AudioLayout(1, "discrete", ("custom",)))
    bank = SampleBank((BankSource("source", pcm),), (BankSlice("source", SampleSlice(0, 100)),))
    arrangement = Arrangement(TempoMap(480, (TempoPoint(0, 500000),)), 480,
                              (Pattern("p", 480, (Step("s", 0, 0, fade_frames=0),)),),
                              (Placement("a", "p", 0),), channels=1, gain=1)
    result = render_bank_stems(bank, arrangement)
    assert result.stems[0].audio.spec.layout == AudioLayout.for_channels(1)
    np.testing.assert_array_equal(result.stems[0].audio.samples, result.master.audio.samples)


@pytest.mark.parametrize("bits", [8, 16, 24, 32])
def test_encoded_master_matches_project_render_and_quantized_metrics(project_files, bits):
    project, path, sources = project_files
    project = replace(project, format=ExportFormat(bits, 123))
    path.write_bytes(encode_project(project))
    loaded = load_project(path, bindings=sources)
    result = render_project_stems(loaded)
    direct = render_project(loaded)
    assert result.master.wav == direct.wav
    assert result.receipt["master"]["wav_sha256"] == direct.receipt["wav_sha256"]
    assert result.receipt["stems"][0]["dither_seed"] != result.receipt["stems"][1]["dither_seed"]
    assert result.receipt["decoded_reconstruction"]["difference"]["peak"] >= 0
    again = render_project_stems(loaded)
    assert again.master.wav == result.master.wav
    assert [stem.wav for stem in again.stems] == [stem.wav for stem in result.stems]
    assert again.receipt == result.receipt
    receipt = dict(result.receipt)
    claimed = receipt.pop("receipt_sha256")
    assert claimed == sha256(canonical_bytes(receipt)).hexdigest()


def test_quantization_error_measured_not_claimed_exact(project_files):
    project, path, sources = project_files
    project = replace(project, format=ExportFormat(8, 41))
    path.write_bytes(encode_project(project))
    result = render_project_stems(load_project(path, bindings=sources))
    metrics = result.receipt["decoded_reconstruction"]
    assert not metrics["exact_decoded_reconstruction"]
    assert metrics["difference"]["peak"] > 0
    total = sum((stem.decoded.samples.astype(np.float64) for stem in result.stems),
                np.zeros_like(result.master.decoded.samples, dtype=np.float64))
    np.testing.assert_allclose(metrics["difference"]["peak"],
                               np.max(np.abs(total-result.master.decoded.samples)))


def test_overrange_stem_rejected_even_if_master_cancels():
    values = np.ones(100, dtype=np.float32)*.75
    a, b = make_buffer(values, 8000), make_buffer(-values, 8000)
    bank = SampleBank((BankSource("a", a), BankSource("b", b)),
                      (BankSlice("a", SampleSlice(0, 100)), BankSlice("b", SampleSlice(0, 100))))
    steps = (Step("a1", 0, 0, fade_frames=0), Step("a2", 0, 0, fade_frames=0),
             Step("b1", 0, 1, fade_frames=0), Step("b2", 0, 1, fade_frames=0))
    arrangement = Arrangement(TempoMap(480, (TempoPoint(0, 500000),)), 480,
                              (Pattern("p", 480, steps),), (Placement("x", "p", 0),),
                              channels=1, gain=1)
    result = render_bank_stems(bank, arrangement)
    np.testing.assert_array_equal(result.master.audio.samples, 0)
    with pytest.raises(SequenceError, match="normalized"):
        encode_stem(result.stems[0].audio, QuantizationSettings())


def test_seed_protocol_is_stable_and_valid():
    assert stem_dither_seed(None, "a") is None
    assert stem_dither_seed(4, "a") == stem_dither_seed(4, "a")
    assert stem_dither_seed(4, "a") != stem_dither_seed(4, "b")
    assert 0 <= stem_dither_seed(2**32-1, "last") < 2**32
    with pytest.raises(SequenceError):
        stem_dither_seed(-1, "a")


def test_wav_pin_and_independent_quantization_validation(project_files):
    project, path, sources = project_files
    loaded = load_project(path, bindings=sources)
    with pytest.raises(SequenceError, match="master WAV"):
        render_project_stems(loaded, expected_master_wav_sha256="0"*64)
    result = render_project_stems(loaded)
    with pytest.raises(SequenceError, match="Duplicate"):
        quantized_reconstruction_error(result.master.decoded, (result.stems[0], result.stems[0]))
    with pytest.raises(SequenceError, match="headroom"):
        encode_stem(result.master.decoded, QuantizationSettings(headroom_db=-3))
