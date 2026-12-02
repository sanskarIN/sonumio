"""Independent numerical oracles for PCM, overlap and remix diagnostics."""
from dataclasses import replace
from hashlib import sha256
import json

import numpy as np
import pytest

from sonumio.audio_core.contracts import make_buffer
from sonumio.audio_core.errors import AudioContractError
from sonumio.audio_core.hashing import digest_audio
from sonumio.audio_core.sample_bank_mix_analysis import (
    AnalysisSettings, analyze_stems, analyze_mix_project, compare_pcm, measure_pcm,
)
from sonumio.audio_core.sample_bank_mix_analysis_cli import main
from sonumio.audio_core.sample_bank_mixer import MixBus, MixPlan, MixSend, MixTrack
from sonumio.audio_core.sample_bank_mixer_wav import load_mix_project
from sonumio.audio_core.sample_bank_sequence import SequenceError, SequenceLimitError
from sonumio.audio_core.sample_bank_sequence_io import canonical_bytes
from test_audio_core_sample_bank_mixer_wav import mix_files
from test_audio_core_sample_bank_project import project_files

ERRORS = (SequenceError, AudioContractError)


def audio(values):
    return make_buffer(np.asarray(values, dtype=np.float32), 8000)


def plan_for(inputs):
    first = next(iter(inputs.values()))
    return MixPlan(first.sample_rate, first.frames, first.channels,
                   tuple(MixTrack(key, digest_audio(value), (MixSend("master"),))
                         for key, value in inputs.items()), (MixBus("master"),))


def check_receipt(report):
    body = dict(report)
    claimed = body.pop("receipt_sha256")
    assert claimed == sha256(canonical_bytes(body)).hexdigest()


def test_peak_rms_dc_crest_and_partial_window():
    pcm = audio([[0, .5, -.5, 1, 0]])
    report = measure_pcm(pcm, AnalysisSettings(window_frames=2, peak_limit=.75))
    totals = report["totals"]
    assert totals["peak"] == 1
    assert totals["rms"] == pytest.approx(np.sqrt(1.5 / 5))
    assert totals["over_limit_samples"] == 1
    assert totals["over_full_scale_samples"] == 0
    assert totals["silent_frames"] == 2
    assert report["channel_metrics"][0]["dc_offset"] == pytest.approx(.2)
    assert [(w["start_frame"], w["stop_frame"]) for w in report["windows"]] == [
        (0, 2), (2, 4), (4, 5),
    ]
    assert report["suggested_final_linear_gain"] == .75
    assert not report["true_peak_measured"]
    assert not report["loudness_measured"]
    check_receipt(report)


def test_zero_signal_has_undefined_log_ratios():
    report = measure_pcm(audio([[0, 0], [0, 0]]))
    assert report["totals"]["peak_dbfs"] is None
    assert report["totals"]["rms_dbfs"] is None
    assert report["totals"]["crest_db"] is None
    assert report["stereo"]["coherence"] is None
    assert report["suggested_final_linear_gain"] == 1


def test_stereo_antiphase_and_mid_side():
    report = measure_pcm(audio([[.5, -.5], [-.5, .5]]))
    assert report["stereo"]["coherence"] == pytest.approx(-1)
    assert report["stereo"]["mid_rms"] == 0
    assert report["stereo"]["side_rms"] == .5


def test_overrange_is_measured_not_clipped():
    pcm = audio([[2, -2, .5]])
    before = digest_audio(pcm)
    report = measure_pcm(pcm)
    assert report["totals"]["over_full_scale_samples"] == 2
    assert report["suggested_final_linear_gain"] == .5
    assert digest_audio(pcm) == before


def test_difference_metrics_and_frame_threshold():
    left = audio([[.5, .5, 0]])
    right = audio([[.5, .25, .25]])
    result = compare_pcm(left, right, AnalysisSettings(window_frames=2))
    assert result["totals"]["difference_peak"] == .25
    assert result["totals"]["difference_rms"] == pytest.approx(np.sqrt(.125/3))
    assert result["totals"]["changed_samples"] == 2
    assert result["totals"]["changed_frames"] == 2
    assert result["windows"][-1]["difference_peak"] == .25
    assert not result["alignment_applied"]
    check_receipt(result)


def test_equal_pcm_and_incompatible_geometry():
    pcm = audio([[.5, 0]])
    equal = compare_pcm(pcm, pcm)
    assert equal["totals"]["difference_rms"] == 0
    assert equal["totals"]["relative_difference_db"] is None
    assert equal["totals"]["coherence"] == pytest.approx(1)
    with pytest.raises(ERRORS):
        compare_pcm(pcm, audio([[.5]]))


def test_stem_pair_activity_and_cancellation():
    inputs = {"a": audio([[.5, .5, 0, 0]]),
              "b": audio([[0, -.5, .5, 0]])}
    report = analyze_stems(plan_for(inputs), inputs, AnalysisSettings(window_frames=2))
    assert report["peak_simultaneous_stems"] == 2
    assert report["overlapping_frames"] == 1
    assert report["unity_sum_peak"] == .5
    assert report["absolute_sum_bound"] == 1
    assert report["pairs"][0]["both_active_frames"] == 1
    assert report["pairs"][0]["either_active_frames"] == 3
    assert report["pairs"][0]["coherence"] == pytest.approx(-.5)
    assert report["windows"][0]["overlapping_frames"] == 1
    assert report["windows"][1]["overlapping_frames"] == 0
    assert not report["mixer_controls_applied"]
    check_receipt(report)


def test_disabled_pairwise_and_order_independence():
    inputs = {"z": audio([[.5, 0]]), "a": audio([[.25, 0]])}
    plan = plan_for(inputs)
    settings = AnalysisSettings(pairwise=False)
    report = analyze_stems(plan, inputs, settings)
    assert report["pairs"] == []
    assert report == analyze_stems(replace(plan, tracks=tuple(reversed(plan.tracks))),
                                   dict(reversed(tuple(inputs.items()))), settings)


def test_empty_stem_plan_has_defined_zero_overlap():
    plan = MixPlan(8000, 10, 1, (), (MixBus("master"),))
    report = analyze_stems(plan, {})
    assert report["stems"] == []
    assert report["unity_sum_peak"] == 0
    assert report["peak_simultaneous_stems"] == 0


def test_input_mismatch_and_window_budget():
    inputs = {"a": audio([[.5, 0]])}
    with pytest.raises(ERRORS):
        analyze_stems(plan_for(inputs), {"a": audio([[0, 0]])})
    pcm = audio([np.zeros(2049)])
    with pytest.raises(SequenceLimitError, match="window"):
        measure_pcm(pcm, AnalysisSettings(window_frames=1))


@pytest.mark.parametrize("kwargs", [
    {"window_frames": True}, {"window_frames": 0},
    {"silence_threshold": float("nan")}, {"peak_limit": 2},
    {"pairwise": 1},
])
def test_invalid_analysis_settings(kwargs):
    with pytest.raises(ERRORS):
        AnalysisSettings(**kwargs)


def test_full_remix_analysis_and_cli(mix_files, capsys):
    loaded = load_mix_project(*mix_files)
    result = analyze_mix_project(loaded)
    assert result["measurement"]["pcm_sha256"] == result["render"]["output_pcm_sha256"]
    assert not result["audio_published"]
    assert not result["original_source_replay_verified"]
    check_receipt(result)
    assert main([str(mix_files[0]), str(mix_files[1])]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["receipt_sha256"] == result["receipt_sha256"]


def test_cli_bad_pin_emits_no_partial_report(mix_files, capsys):
    assert main([str(mix_files[0]), str(mix_files[1]),
                 "--expected-archive-sha256", "0"*64]) == 2
    capture = capsys.readouterr()
    assert not capture.out and capture.err
