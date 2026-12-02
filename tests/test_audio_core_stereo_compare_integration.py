"""Real canonical-WAV integration for source-pinned stereo release regression.

These tests require Sonumio's full package, WAV reader and channel meter.
They are intentionally not run against the lightweight local contract harness.
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import wave

import numpy as np
import pytest

from sonumio.audio_core.errors import AudioContractError, AudioIntegrityError
from sonumio.audio_core.stereo_compare import (
    StereoComparisonPolicy, compare_verified_stereo,
)
from sonumio.audio_core.stereo_compare_batch import (
    StereoComparisonManifest, compare_stereo_batch,
)
from sonumio.audio_core.delivery_compare_batch import ComparisonPair
from sonumio.audio_core.stereo_compare_cli import main as single_cli
from sonumio.audio_core.stereo_compare_batch_cli import main as batch_cli


def write_wave(path: Path, *, frames=24000, left=.5, right=.5,
               polarity=1, delay=0, dc=.0) -> str:
    x=np.arange(frames,dtype=np.float64)
    # Add multiple sinusoids for a nondegenerate, nonperiodic-like correlation.
    signal=(.53*np.sin(2*np.pi*697*x/48000)+
            .27*np.sin(2*np.pi*1409*x/48000)+
            .2*np.sin(2*np.pi*1913*x/48000))
    left_data=left*signal
    right_data=polarity*right*signal+dc
    if delay:
        right_data=np.concatenate((np.zeros(delay,dtype=np.float64),right_data[:-delay]))
    samples=np.rint(np.clip(np.stack((left_data,right_data),axis=-1),-1,1)*32767).astype('<i2')
    with wave.open(str(path),'wb') as sink:
        sink.setnchannels(2)
        sink.setsampwidth(2)
        sink.setframerate(48000)
        sink.writeframes(samples.tobytes())
    return sha256(path.read_bytes()).hexdigest()


def test_identity_is_numerically_stable(tmp_path):
    ref=tmp_path/'ref.wav'
    h=write_wave(ref)
    result=compare_verified_stereo(ref,ref,reference_sha256=h,candidate_sha256=h)
    assert result.passed
    assert result.reference_sha256==h and result.candidate_sha256==h
    assert result.metrics.correlation_change==pytest.approx(0,abs=1e-12)
    assert result.metrics.mono_retention_change==pytest.approx(0,abs=1e-12)
    assert result.metrics.frame_difference==0
    assert result.as_dict()['both_sources_verified'] is True
    assert result.as_dict()['physical_phase_measured'] is False


def test_polarity_inversion_and_mono_loss(tmp_path):
    old=tmp_path/'before.wav';new=tmp_path/'after.wav'
    h0=write_wave(old,polarity=1)
    h1=write_wave(new,polarity=-1)
    policy=StereoComparisonPolicy(maximum_correlation_drop=.2,
        maximum_mono_retention_drop=.2,forbid_strong_correlation_sign_flip=True)
    result=compare_verified_stereo(old,new,reference_sha256=h0,
                                   candidate_sha256=h1,policy=policy)
    assert not result.passed
    codes={item.code for item in result.findings}
    assert 'correlation-drop' in codes
    assert 'mono-retention-drop' in codes
    assert 'strong-correlation-sign-flip' in codes
    assert result.candidate.equal_mix_retention==pytest.approx(0,abs=.001)


def test_balance_shift_and_duration_change(tmp_path):
    old=tmp_path/'old.wav';new=tmp_path/'new.wav'
    h0=write_wave(old,left=.4,right=.4,frames=24000)
    h1=write_wave(new,left=.4,right=.08,frames=25000)
    policy=StereoComparisonPolicy(maximum_lr_balance_shift_db=2,
                                  maximum_frame_difference=2)
    result=compare_verified_stereo(old,new,reference_sha256=h0,
                                   candidate_sha256=h1,policy=policy)
    codes={item.code for item in result.findings}
    assert codes=={'left-right-balance-shift','frame-difference'}
    assert result.metrics.frame_difference==1000
    assert abs(result.metrics.lr_balance_shift_db)>12


@pytest.mark.parametrize('packet_size',[1,17,4096,8192])
def test_packet_independent_stereo_metrics(tmp_path,packet_size):
    ref=tmp_path/'ref.wav';cand=tmp_path/'cand.wav'
    h0=write_wave(ref,frames=3000)
    h1=write_wave(cand,frames=3000,right=.2)
    expected=compare_verified_stereo(ref,cand,reference_sha256=h0,
        candidate_sha256=h1,packet_frames=8192)
    measured=compare_verified_stereo(ref,cand,reference_sha256=h0,
        candidate_sha256=h1,packet_frames=packet_size)
    for metric in ('correlation_change','mono_retention_change','lr_balance_shift_db'):
        assert getattr(measured.metrics,metric)==pytest.approx(
            getattr(expected.metrics,metric),abs=1e-7)


def test_digest_mismatch_cannot_emit_valid_result(tmp_path):
    ref=tmp_path/'ref.wav';cand=tmp_path/'cand.wav'
    h0=write_wave(ref)
    write_wave(cand,right=.1)
    with pytest.raises(AudioIntegrityError):
        compare_verified_stereo(ref,cand,reference_sha256=h0,candidate_sha256='0'*64)


def test_cli_returns_numerical_finding_status(tmp_path,capsys):
    ref=tmp_path/'ref.wav';cand=tmp_path/'cand.wav'
    h0=write_wave(ref);h1=write_wave(cand,polarity=-1)
    policy=StereoComparisonPolicy(forbid_strong_correlation_sign_flip=True)
    policy_path=tmp_path/'policy.json';policy_path.write_bytes(policy.encode())
    argv=[str(ref),str(cand),'--reference-sha256',h0,
         '--candidate-sha256',h1,'--policy',str(policy_path),'--fail-on-warnings']
    assert single_cli(argv)==1
    data=json.loads(capsys.readouterr().out)
    assert data['passed'] is False and data['both_sources_verified'] is True


def test_cli_rejects_bad_sha_without_partial_json(tmp_path,capsys):
    ref=tmp_path/'ref.wav';cand=tmp_path/'cand.wav'
    h0=write_wave(ref);write_wave(cand,right=.2)
    argv=[str(ref),str(cand),'--reference-sha256',h0,
          '--candidate-sha256','1'*64]
    assert single_cli(argv)==2
    assert capsys.readouterr().out==''


def test_batch_full_integrity_precedes_stdout(tmp_path,capsys):
    files=[]
    for i in range(4):
        ref=tmp_path/f'ref{i}.wav';cand=tmp_path/f'cand{i}.wav'
        h0=write_wave(ref,frames=2400);h1=write_wave(cand,frames=2400,right=.4)
        files.append(ComparisonPair(f'pair{i}',ref.name,h0,cand.name,h1))
    manifest=StereoComparisonManifest(StereoComparisonPolicy(),tuple(files))
    p=tmp_path/'batch.json';p.write_bytes(manifest.encode())
    assert batch_cli([str(p)])==0
    report=json.loads(capsys.readouterr().out)
    assert report['pair_count']==4 and report['all_sources_verified'] is True
    # Mutate final candidate, verifying the whole batch must abort without a
    # partial output even after three earlier pairs were authenticated.
    (tmp_path/'cand3.wav').write_bytes((tmp_path/'cand3.wav').read_bytes()+b'junk')
    assert batch_cli([str(p)])==2
    assert capsys.readouterr().out==''
