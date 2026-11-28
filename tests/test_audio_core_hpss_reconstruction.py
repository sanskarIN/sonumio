"""Numerical original-vs-quantized-stems audit and provenance regressions."""
from __future__ import annotations

from dataclasses import replace
import hashlib

import numpy as np
import pytest

from sonumio.audio_core.contracts import make_buffer
from sonumio.audio_core.errors import AudioContractError, AudioIntegrityError, AudioLimitError
from sonumio.audio_core.hpss import HpssSettings
from sonumio.audio_core.hpss_bundle import HpssBundleOptions, create_hpss_bundle
from sonumio.audio_core.hpss_reconstruction import audit_hpss_reconstruction


def source(channels=1, frames=2048):
    n = np.arange(frames, dtype=np.float64)
    x = .11*np.sin(2*np.pi*440*n/16000)
    x[100] += .5
    x[700] -= .7
    return make_buffer(np.repeat(x[None, :], channels, axis=0).astype(np.float32),16000)


def archive(audio, *, bits=16, seed=None):
    options=HpssBundleOptions(
        hpss=HpssSettings(n_fft=256,hop_frames=64,
                          harmonic_median_frames=7,percussive_median_bins=7),
        output_bits=bits,dither_seed=seed,
    )
    return create_hpss_bundle(audio,options)


@pytest.mark.parametrize('channels',[1,2])
@pytest.mark.parametrize('bits',[8,16,24,32])
def test_original_source_reassembles_with_quantized_error(channels,bits):
    audio=source(channels=channels)
    initial=audio.samples.copy()
    raw,zip_report=archive(audio,bits=bits)
    measured=audit_hpss_reconstruction(raw,audio,
             expected_archive_sha256=zip_report.archive_sha256)
    assert measured.channels==channels
    assert measured.frames==audio.frames
    assert measured.sample_rate==16000
    assert measured.output_bits==bits
    assert measured.archive_sha256==zip_report.archive_sha256
    assert measured.source_audio_sha256==zip_report.source_audio_sha256
    assert measured.total_error_peak>=0
    assert measured.total_error_rms>=0
    assert measured.total_error_rms < (0.05 if bits==8 else 0.001)
    assert measured.worst_channel_correlation>.99
    assert len(measured.channel_errors)==channels
    for n,measurement in enumerate(measured.channel_errors):
        assert measurement.channel==n
        assert measurement.source_peak>.1
        assert measurement.error_rms>=0
        assert measurement.relative_error_rms>=0
        assert measurement.harmonic_energy>=0
        assert measurement.percussive_energy>=0
    np.testing.assert_array_equal(audio.samples,initial)
    data=measured.as_dict()
    assert data['model_inference'] is False
    assert data['license_or_signature_verified'] is False
    assert data['perfect_source_separation_claimed'] is False


@pytest.mark.parametrize('seed',[None,0,987654321])
def test_same_source_and_seed_give_identical_audit(seed):
    audio=source()
    a,_=archive(audio,bits=24,seed=seed)
    b,_=archive(audio,bits=24,seed=seed)
    assert a==b
    assert audit_hpss_reconstruction(a,audio)==audit_hpss_reconstruction(b,audio)


def test_silent_both_channels_report_unity_correlation():
    audio=make_buffer(np.zeros((2,512),dtype=np.float32),16000)
    raw,_=archive(audio,bits=32)
    report=audit_hpss_reconstruction(raw,audio)
    assert report.total_error_peak==0
    assert report.total_error_rms==0
    assert report.worst_channel_correlation==1
    assert all(row.correlation==1 for row in report.channel_errors)
    assert all(row.source_energy==0 for row in report.channel_errors)


def test_source_digest_rejects_same_shape_modified_pcm():
    audio=source()
    raw,_=archive(audio)
    changed=audio.samples.copy()
    changed[0,500]+=.01
    modified=make_buffer(changed,16000)
    with pytest.raises(AudioIntegrityError,match='does not match package pin'):
        audit_hpss_reconstruction(raw,modified)


def test_source_timebase_mismatch_rejected_before_decode():
    audio=source()
    raw,_=archive(audio)
    shifted=make_buffer(audio.samples,8000)
    with pytest.raises(AudioIntegrityError,match='clock or geometry'):
        audit_hpss_reconstruction(raw,shifted)


def test_archive_digest_pin_rejected_before_pcm_comparison():
    audio=source()
    raw,_=archive(audio)
    with pytest.raises(AudioIntegrityError):
        audit_hpss_reconstruction(raw,audio,
                                  expected_archive_sha256='0'*64)


@pytest.mark.parametrize('budget',[0,-1,True,2**64,1000])
def test_declared_reconstruction_sample_budget_fails_closed(budget):
    audio=source()
    raw,_=archive(audio)
    with pytest.raises((AudioContractError,AudioLimitError)):
        audit_hpss_reconstruction(raw,audio,maximum_samples=budget)


def test_audit_without_side_effects_or_writable_result():
    audio=source()
    raw,_=archive(audio)
    initial=hashlib.sha256(raw).hexdigest()
    checksum=hashlib.sha256(audio.samples.tobytes()).hexdigest()
    for _ in range(3):
        report=audit_hpss_reconstruction(raw,audio)
        assert report.reconstructed_audio_sha256
        assert report.total_error_rms>=0
    assert hashlib.sha256(raw).hexdigest()==initial
    assert hashlib.sha256(audio.samples.tobytes()).hexdigest()==checksum
    assert not audio.samples.flags.writeable


def test_reconstructed_float_digest_changes_with_bit_depth():
    audio=source()
    low,_=archive(audio,bits=8)
    high,_=archive(audio,bits=24)
    a=audit_hpss_reconstruction(low,audio)
    b=audit_hpss_reconstruction(high,audio)
    assert a.reconstructed_audio_sha256!=b.reconstructed_audio_sha256
    assert a.total_error_rms>b.total_error_rms
