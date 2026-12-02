"""Production integration of verified WAV, four numerical meters and CLI gates."""
from __future__ import annotations

from hashlib import sha256
import json
import math
from pathlib import Path
import wave

import numpy as np
import pytest

from sonumio.audio_core.delivery_audit import (
    DeliveryPolicy, DeliveryAuditOptions, inspect_verified_delivery,
)
from sonumio.audio_core.delivery_audit_cli import (
    main, read_strict_policy_file,
)
from sonumio.audio_core.errors import AudioContractError, AudioIntegrityError, AudioLimitError
from sonumio.audio_core.interpolated_peak import PeakEstimateSettings


def _write(path: Path, *, frames=48000, channels=1, rate=48000,
           peak=.5, frequency=997., phase=0., silence=False,
           fullscale_negative=False, dc_bias=0.):
    if fullscale_negative:
        audio=np.full((frames,channels),-32768,dtype='<i2')
    else:
        n=np.arange(frames,dtype=np.float64)
        source=(np.zeros(frames) if silence else
                peak*np.sin(n*(2*math.pi*frequency/rate)+phase)+dc_bias)
        audio=np.rint(np.tile(source[:,None],(1,channels))*32767).astype('<i2')
    with wave.open(str(path),'wb') as sink:
        sink.setnchannels(channels)
        sink.setframerate(rate)
        sink.setsampwidth(2)
        sink.writeframes(audio.tobytes())
    return sha256(path.read_bytes()).hexdigest()


def _policy_json(path,policy):
    raw=policy.encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def test_single_pass_verified_baseline_no_implicit_gates(tmp_path):
    wav=tmp_path/'baseline.wav'
    digest=_write(wav)
    result=inspect_verified_delivery(wav,expected_sha256=digest)
    report=result.as_dict()
    assert report['source_verified'] is True
    assert report['source_modified'] is False
    assert report['source_sha256']==digest
    assert report['stage']=='decoded-integer-pcm'
    assert report['integrated_loudness']['integrated_lkfs'] is not None
    assert report['loudness_range'] is None
    assert report['finite_sinc_peak'] is None
    assert result.passed and report['findings']==[]
    assert report['broadcast_meter_certified'] is False
    assert report['true_peak_measured'] is False
    assert len(result.digest)==64


def test_opt_in_lra_and_peak_same_authenticated_source(tmp_path):
    wav=tmp_path/'all.wav'
    digest=_write(wav,frames=48000*3+1000,channels=2)
    options=DeliveryAuditOptions(include_loudness_range=True,
        include_finite_sinc_peak=True,packet_frames=733,
        peak_settings=PeakEstimateSettings(factor=2,radius=8))
    result=inspect_verified_delivery(wav,options=options,expected_sha256=digest)
    doc=result.as_dict()
    assert doc['integrated_loudness']['integrated_lkfs'] is not None
    assert doc['loudness_range']['range_lu'] == pytest.approx(0.,abs=1e-12)
    assert doc['finite_sinc_peak']['estimated_peak'] >= doc['quality']['peak_amplitude']
    assert doc['finite_sinc_peak']['certified_true_peak'] is False
    assert doc['policy_sha256']==DeliveryPolicy().sha256
    assert result.passed


def test_inter_sample_peak_limit_is_distinct_from_sample_peak(tmp_path):
    wav=tmp_path/'overshoot.wav'
    _write(wav,frames=48000,peak=.9,frequency=12000.,phase=math.pi/4)
    policy=DeliveryPolicy(maximum_sample_peak=.7,maximum_estimated_peak=.75)
    result=inspect_verified_delivery(wav,policy)
    assert result.quality.peak_amplitude < .7
    assert result.finite_sinc_peak['estimated_peak']>.75
    assert not result.passed
    assert [finding.code for finding in result.findings]==['estimated-inter-sample-peak-high']


def test_missing_short_term_evidence_cannot_pass_asserted_lra(tmp_path):
    wav=tmp_path/'short.wav'
    _write(wav,frames=4800)
    result=inspect_verified_delivery(wav,DeliveryPolicy(maximum_loudness_range_lu=12.))
    assert result.loudness_range is not None
    assert result.loudness_range['range_lu'] is None
    assert len(result.findings)==1
    assert result.findings[0].measured is None


def test_numeric_integrated_and_sample_peak_gate_failures(tmp_path):
    wav=tmp_path/'violations.wav'
    _write(wav,peak=.75,dc_bias=.02)
    policy=DeliveryPolicy(minimum_integrated_lkfs=-5.,maximum_sample_peak=.5,
                          maximum_absolute_dc=0.)
    result=inspect_verified_delivery(wav,policy)
    codes={finding.code for finding in result.findings}
    assert 'integrated-lkfs-low' in codes
    assert 'sample-peak-high' in codes
    assert 'dc-absolute-high' in codes


def test_exact_negative_pcm_rail_counting(tmp_path):
    wav=tmp_path/'negative.wav'
    _write(wav,fullscale_negative=True,frames=4000)
    result=inspect_verified_delivery(wav,DeliveryPolicy(maximum_clipping_fraction=0.))
    assert result.quality.clipping_fraction==1.
    assert any(x.code=='clip-fraction-high' for x in result.findings)


def test_digest_is_stable_across_repeat_read_of_same_source(tmp_path):
    wav=tmp_path/'stable.wav'
    _write(wav,frames=24000)
    a=inspect_verified_delivery(wav)
    b=inspect_verified_delivery(wav)
    assert a.digest==b.digest
    assert a.as_dict()==b.as_dict()


@pytest.mark.parametrize('packet_frames',[17,337,4096,16384])
def test_audio_clock_and_estimate_packet_independence(tmp_path,packet_frames):
    wav=tmp_path/'parts.wav'
    _write(wav,frames=12003)
    options=DeliveryAuditOptions(include_finite_sinc_peak=True,
                                  peak_settings=PeakEstimateSettings(2,8),
                                  packet_frames=packet_frames)
    reference=inspect_verified_delivery(wav,options=DeliveryAuditOptions(
        include_finite_sinc_peak=True,peak_settings=PeakEstimateSettings(2,8),packet_frames=8192))
    actual=inspect_verified_delivery(wav,options=options)
    assert actual.finite_sinc_peak==reference.finite_sinc_peak
    assert actual.integrated_loudness==reference.integrated_loudness
    assert actual.quality.peak_amplitude==reference.quality.peak_amplitude
    assert actual.quality.rms_amplitude==pytest.approx(reference.quality.rms_amplitude,abs=1e-12)


def test_mismatched_sha_fails_closed(tmp_path):
    wav=tmp_path/'mismatch.wav'
    _write(wav,frames=100)
    with pytest.raises(AudioIntegrityError):
        inspect_verified_delivery(wav,expected_sha256='0'*64)


def test_bad_rate_is_rejected_not_resampled(tmp_path):
    wav=tmp_path/'44khz.wav'
    _write(wav,frames=500,rate=44100)
    with pytest.raises(AudioContractError):inspect_verified_delivery(wav)


def test_source_truncation_is_rejected(tmp_path):
    wav=tmp_path/'truncated.wav'
    _write(wav,frames=500)
    raw=wav.read_bytes()
    wav.write_bytes(raw[:-2])
    with pytest.raises(AudioContractError):inspect_verified_delivery(wav)


def test_symlink_input_is_not_allowed(tmp_path):
    wav=tmp_path/'real.wav'
    _write(wav,frames=500)
    link=tmp_path/'alias.wav'
    try:link.symlink_to(wav)
    except OSError:pytest.skip('OS does not permit creating symlinks')
    with pytest.raises(AudioContractError):inspect_verified_delivery(link)


def test_policy_load_pin_and_invalid_digest(tmp_path):
    path=tmp_path/'delivery.json'
    policy=DeliveryPolicy(maximum_loudness_range_lu=12,maximum_sample_peak=1.)
    digest=_policy_json(path,policy)
    loaded,raw_sha=read_strict_policy_file(path,expected_sha256=digest)
    assert loaded==policy and raw_sha==digest
    with pytest.raises(AudioIntegrityError):
        read_strict_policy_file(path,expected_sha256='0'*64)


def test_cli_verified_findings_are_json_with_exit_one(tmp_path,capsys):
    wav=tmp_path/'cli.wav'
    digest=_write(wav,peak=.7)
    policy=tmp_path/'policy.json'
    pin=_policy_json(policy,DeliveryPolicy(maximum_sample_peak=.5))
    argv=[str(wav),'--policy',str(policy),'--expected-sha256',digest,
          '--expected-policy-sha256',pin,'--fail-on-findings']
    assert main(argv)==1
    data=json.loads(capsys.readouterr().out)
    assert data['source_verified'] is True
    assert data['raw_policy_sha256']==pin
    assert data['passed'] is False
    assert data['findings'][0]['code']=='sample-peak-high'
    assert len(data['evidence_sha256'])==64


def test_cli_valid_policy_produces_zero_exit(tmp_path,capsys):
    wav=tmp_path/'passed.wav'
    _write(wav,peak=.5)
    policy=tmp_path/'policy.json'
    _policy_json(policy,DeliveryPolicy(maximum_sample_peak=.99))
    assert main([str(wav),'--policy',str(policy),'--fail-on-findings'])==0
    data=json.loads(capsys.readouterr().out)
    assert data['passed'] is True


def test_cli_without_policy_emits_verification_json(tmp_path,capsys):
    wav=tmp_path/'default.wav'
    _write(wav,frames=3000)
    assert main([str(wav)])==0
    assert json.loads(capsys.readouterr().out)['passed'] is True


def test_cli_rejects_policy_pin_without_policy(tmp_path,capsys):
    wav=tmp_path/'pin.wav'
    _write(wav,frames=200)
    assert main([str(wav),'--expected-policy-sha256','0'*64])==2
    assert capsys.readouterr().out==''


def test_cli_rejects_invalid_peak_settings_and_no_partial_json(tmp_path,capsys):
    wav=tmp_path/'settings.wav'
    _write(wav,frames=200)
    assert main([str(wav),'--peak-radius','100'])==2
    assert capsys.readouterr().out==''


def test_cli_summary_hides_lra_windows_without_missing_stats(tmp_path,capsys):
    wav=tmp_path/'summary.wav'
    _write(wav,frames=48000*3)
    assert main([str(wav),'--include-lra','--summary-only'])==0
    doc=json.loads(capsys.readouterr().out)
    assert 'windows' not in doc['loudness_range']
    assert doc['loudness_range']['window_count']==1


def test_cli_invalid_source_does_not_publish_a_json_fragment(tmp_path,capsys):
    wav=tmp_path/'bad.wav'
    _write(wav,frames=100)
    assert main([str(wav),'--expected-sha256','0'*64])==2
    assert capsys.readouterr().out==''
