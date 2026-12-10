"""Canonical RIFF SHA verification and signed-lag end-to-end regression tests."""
from __future__ import annotations

from hashlib import sha256
import json
import wave

import numpy as np
import pytest

from sonumio.audio_core.errors import AudioContractError
from sonumio.audio_core.release_alignment import (
    AlignmentSettings, inspect_verified_release_alignment,
)
from sonumio.audio_core.release_alignment_cli import main


def save_pcm(path,signal,rate=48000):
    arr=np.asarray(signal,dtype=np.float64)
    if arr.ndim==1:arr=arr[None,:]
    values=np.rint(np.clip(arr,-1,1)*32767).astype('<i2').T.copy()
    with wave.open(str(path),'wb') as sink:
        sink.setnchannels(arr.shape[0]);sink.setsampwidth(2)
        sink.setframerate(rate)
        sink.writeframes(values.tobytes())
    return sha256(path.read_bytes()).hexdigest()


def noise_pair(frames=15000,lag=25,polarity=1.,gain=1.,channels=1):
    rng=np.random.default_rng(925)
    source=rng.normal(0,.16,size=(channels,frames)).astype(np.float32)
    candidate=np.zeros_like(source)
    if lag>=0:
        candidate[:,lag:]=source[:,:frames-lag]*gain*polarity
    else:
        candidate[:,:lag]=source[:,-lag:]*gain*polarity
    return source,candidate


def test_exact_delay_and_signed_gain_are_reported(tmp_path):
    base,cand=noise_pair(lag=35,polarity=-1.,gain=.5,channels=2)
    a=tmp_path/'a.wav';b=tmp_path/'b.wav'
    d1=save_pcm(a,base);d2=save_pcm(b,cand)
    report=inspect_verified_release_alignment(a,b,baseline_sha256=d1,
        candidate_sha256=d2,settings=AlignmentSettings(
            window_frames=2048,max_lag_frames=64,
            minimum_abs_correlation=.999,allow_polarity_inversion=False))
    assert not report.passed
    assert all(w.usable and w.signed_lag_frames==35 for w in report.windows)
    assert all(w.signed_correlation<-.999 for w in report.windows)
    assert all(w.amplitude_ratio==pytest.approx(-.5,rel=.001) for w in report.windows)
    assert {f.code for f in report.findings}=={'polarity-inversion'}
    assert report.as_dict()['both_sources_verified'] is True
    assert report.as_dict()['model_inference'] is False


def test_packet_size_does_not_change_alignment(tmp_path):
    base,cand=noise_pair(lag=-23)
    a=tmp_path/'a.wav';b=tmp_path/'b.wav'
    d1=save_pcm(a,base);d2=save_pcm(b,cand)
    opts=AlignmentSettings(window_frames=1024,max_lag_frames=64,packet_frames=8192)
    reference=inspect_verified_release_alignment(a,b,baseline_sha256=d1,
        candidate_sha256=d2,settings=opts)
    from dataclasses import replace
    for size in (1,7,256,999):
        candidate=inspect_verified_release_alignment(a,b,baseline_sha256=d1,
            candidate_sha256=d2,settings=replace(opts,packet_frames=size))
        assert [x.signed_lag_frames for x in candidate.windows]==[-23]*len(candidate.windows)
        assert [x.signed_correlation for x in candidate.windows]==pytest.approx(
            [x.signed_correlation for x in reference.windows],abs=1e-12)


def test_cli_never_prints_unverified_comparison(tmp_path,capsys):
    base,cand=noise_pair()
    a=tmp_path/'a.wav';b=tmp_path/'b.wav'
    d1=save_pcm(a,base);save_pcm(b,cand)
    status=main([str(a),str(b),'--baseline-sha256',d1,
                 '--candidate-sha256','f'*64])
    assert status==2
    assert capsys.readouterr().out==''


def test_cli_numerical_lag_failure_is_complete_json(tmp_path,capsys):
    base,cand=noise_pair(lag=35)
    a=tmp_path/'a.wav';b=tmp_path/'b.wav'
    d1=save_pcm(a,base);d2=save_pcm(b,cand)
    args=[str(a),str(b),'--baseline-sha256',d1,
          '--candidate-sha256',d2,'--window-frames','1024',
          '--max-lag-frames','64','--max-absolute-lag-frames','5',
          '--fail-on-findings']
    assert main(args)==1
    report=json.loads(capsys.readouterr().out)
    assert report['passed'] is False
    assert report['both_sources_verified'] is True
    assert {f['code'] for f in report['findings']}=={'lag-exceeds-limit'}


def test_mismatched_audio_shape_fails_before_candidate_decode(tmp_path):
    rng=np.random.default_rng(925)
    a=tmp_path/'a.wav';b=tmp_path/'b.wav'
    d1=save_pcm(a,rng.normal(0,.15,size=12000))
    d2=save_pcm(b,rng.normal(0,.15,size=12001))
    with pytest.raises(AudioContractError,match='identical'):
        inspect_verified_release_alignment(a,b,baseline_sha256=d1,candidate_sha256=d2)
