"""Regression tests for opt-in finite-sinc quality gates.

These values are numerical reconstruction estimates, NOT broadcast true-peak certification.
"""
from __future__ import annotations
from dataclasses import replace
import json
import math
from pathlib import Path
from hashlib import sha256
import wave

import numpy as np
import pytest

from sonumio.audio_core.contracts import make_buffer
from sonumio.audio_core.errors import AudioContractError
from sonumio.audio_core.interpolated_peak import PeakEstimateSettings, estimate_interpolated_peak
from sonumio.audio_core.quality import QualityLimits
from sonumio.audio_core.sample_mix_quality import (
    QualityRule, StreamLimits, evaluate_quality, MixQualityPolicy, parse_quality_policy,
)
from sonumio.audio_core.sample_preview_waveform import inspect_waveform
from sonumio.audio_core.sample_instrument_quality import (
    InstrumentQualityPolicy, parse_instrument_quality,
)
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_preview import FrameRegion
from sonumio.audio_core.stream_quality import inspect_wav_quality
from sonumio.cli import main as cli_main


def _signal(frames=512):
    n=np.arange(frames, dtype=np.float64)
    return (.9*np.sin(np.pi*n/2+np.pi/4)).astype(np.float32)


def _wav(path: Path, samples):
    data=np.asarray(samples, dtype=np.float64)
    if data.ndim==1:
        data=data.reshape(1,-1)
    raw=np.rint(data*32767).astype("<i2").T.copy().tobytes()
    with wave.open(str(path),"wb") as output:
        output.setnchannels(data.shape[0])
        output.setsampwidth(2)
        output.setframerate(48000)
        output.writeframes(raw)
    return sha256(path.read_bytes()).hexdigest()


def _limits():
    return QualityLimits(max_peak=1.0, max_boundary_jump=2.0, max_dc_absolute=1.0,
                         min_active_fraction=0.0, max_channel_imbalance_db=120.0)


def test_overshoot_detected_in_offline_mixer_evaluator():
    audio=make_buffer(_signal(),48000)
    waveform=inspect_waveform(audio,4,start_frame=20)
    peak=estimate_interpolated_peak(audio,packet_frames=17)
    assert waveform.channels[0].peak<.66
    assert peak.estimated_peak>.80
    rule=QualityRule(None,StreamLimits(maximum_peak=.66,maximum_estimated_peak=.75))
    report=evaluate_quality(rule,waveform,peak_report=peak)
    assert [finding.code for finding in report.findings]==["estimated-intersample-peak"]
    assert report.estimated_intersample_peak==peak.estimated_peak
    assert report.as_dict()["certified_true_peak"] is False


def test_gate_requires_matching_evidence():
    waveform=inspect_waveform(make_buffer(_signal(32),48000),2)
    rule=QualityRule(None,StreamLimits(maximum_estimated_peak=.8))
    with pytest.raises(SequenceError,match="required"):
        evaluate_quality(rule,waveform)
    other=estimate_interpolated_peak(make_buffer(_signal(64),48000))
    with pytest.raises(SequenceError,match="does not match"):
        evaluate_quality(rule,waveform,peak_report=other)


@pytest.mark.parametrize("threshold",[-1, True, float("nan"),float("inf")])
def test_invalid_gate_threshold_rejected(threshold):
    with pytest.raises(SequenceError):
        StreamLimits(maximum_estimated_peak=threshold)


def test_legacy_mix_policy_wire_format():
    policy=MixQualityPolicy("a"*64,"b"*64,4,(QualityRule(),))
    assert b"maximum_estimated_peak" not in policy.encode()
    assert parse_quality_policy(policy.encode())==policy
    strict=replace(policy,rules=(QualityRule(None,StreamLimits(maximum_estimated_peak=.8)),))
    assert parse_quality_policy(strict.encode())==strict


def test_legacy_instrument_policy_wire_format():
    policy=InstrumentQualityPolicy("a"*64,FrameRegion(0,64),4,(QualityRule(),))
    assert b"maximum_estimated_peak" not in policy.encode()
    assert parse_instrument_quality(policy.encode())==policy


def test_verified_wav_estimate_and_ceiling(tmp_path):
    path=tmp_path/"input.wav"
    digest=_wav(path,_signal())
    report=inspect_wav_quality(path,expected_sha256=digest,limits=_limits(),
        include_estimated_peak=True,maximum_estimated_peak=.8)
    assert report.source_sha256==digest
    assert report.finite_sinc_peak.sample_peak<.66
    assert report.finite_sinc_peak.estimated_peak>.8
    assert not report.inspection_policy_passed
    data=report.as_dict()
    assert data["finite_sinc_peak_estimate"]["certified_true_peak"] is False
    assert data["estimated_peak_passed"] is False
    assert data["inspection_controls"]["maximum_estimated_peak"]==.8


def test_default_verified_wav_report_unchanged(tmp_path):
    path=tmp_path/"legacy.wav"
    _wav(path,_signal(32))
    report=inspect_wav_quality(path,limits=_limits())
    assert report.finite_sinc_peak is None
    assert "finite_sinc_peak_estimate" not in report.as_dict()
    assert "estimated_peak_passed" not in report.as_dict()
    assert "include_estimated_peak" not in report.as_dict()["inspection_controls"]


@pytest.mark.parametrize("packet_size",[1,3,17,8192])
def test_wav_packet_partition_invariance(tmp_path,packet_size):
    path=tmp_path/"partition.wav"
    _wav(path,_signal(127))
    reference=inspect_wav_quality(path,limits=_limits(),include_estimated_peak=True,packet_frames=1)
    actual=inspect_wav_quality(path,limits=_limits(),include_estimated_peak=True,
                               packet_frames=packet_size)
    assert actual.finite_sinc_peak==reference.finite_sinc_peak


def test_ceiling_requires_opt_in(tmp_path):
    path=tmp_path/"bad-options.wav"
    _wav(path,_signal(16))
    with pytest.raises(AudioContractError,match="requires"):
        inspect_wav_quality(path,limits=_limits(),maximum_estimated_peak=.8)


def test_cli_estimated_peak_is_json_and_can_fail(tmp_path,capsys):
    path=tmp_path/"cli.wav"
    _wav(path,_signal())
    argv=["wav-inspect",str(path),"--finite-sinc-peak","--max-estimated-peak",".8",
          "--fail-on-warnings","--max-boundary-jump","2","--max-dc-absolute","1",
          "--min-active-fraction","0","--max-channel-imbalance-db","120"]
    assert cli_main(argv)==1
    data=json.loads(capsys.readouterr().out)
    assert data["finite_sinc_peak_estimate"]["estimated_peak"]>.8
    assert data["estimated_peak_passed"] is False


def test_cli_rejects_missing_optin(tmp_path,capsys):
    path=tmp_path/"cli-invalid.wav"
    _wav(path,_signal(16))
    assert cli_main(["wav-inspect",str(path),"--max-estimated-peak",".8"])==2
    assert capsys.readouterr().out==""
