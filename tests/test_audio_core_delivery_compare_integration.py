"""Two-source full-WAV SHA and CLI numerical comparison end-to-end regressions."""
from __future__ import annotations

from hashlib import sha256
import json
import wave

import numpy as np
import pytest

from sonumio.audio_core.delivery_audit import DeliveryAuditOptions
from sonumio.audio_core.delivery_compare import (
    ComparisonPolicy, compare_verified_audio,
)
from sonumio.audio_core.delivery_compare_cli import main as compare_main
from sonumio.audio_core.delivery_compare_batch import (
    ComparisonPair, ComparisonManifest, compare_batch,
)
from sonumio.audio_core.delivery_compare_batch_cli import main as batch_main
from sonumio.audio_core.errors import AudioContractError


def write_wav(path, *, amplitude=.25,frames=24000,rate=48000,channels=1):
    time=np.arange(frames,dtype=np.float64)/rate
    data=amplitude*np.sin(2*np.pi*997*time)
    data=np.rint(data*32767).astype('<i2')
    data=np.repeat(data[:,None],channels,axis=1)
    path.parent.mkdir(parents=True,exist_ok=True)
    with wave.open(str(path),'wb') as out:
        out.setnchannels(channels)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(data.tobytes())
    return sha256(path.read_bytes()).hexdigest()


def test_identical_verified_wav_has_zero_deltas(tmp_path):
    path=tmp_path/'a.wav'
    digest=write_wav(path)
    result=compare_verified_audio(path,path,baseline_sha256=digest,candidate_sha256=digest)
    assert result.passed
    assert result.as_dict()['identical_source_bytes'] is True
    assert all(d.signed_change==0 for d in result.deltas if d.signed_change is not None)
    assert result.as_dict()['model_inference'] is False


def test_louder_candidate_fails_peak_shift(tmp_path):
    first=tmp_path/'old.wav';second=tmp_path/'new.wav'
    old=write_wav(first,amplitude=.1)
    new=write_wav(second,amplitude=.3)
    policy=ComparisonPolicy(maximum_sample_peak_increase=.1,maximum_abs_integrated_shift_lu=3.)
    result=compare_verified_audio(first,second,policy=policy,
               baseline_sha256=old,candidate_sha256=new)
    assert not result.passed
    assert {'sample-peak-increase','integrated-loudness-shift'} <= {f.code for f in result.findings}
    assert result.as_dict()['baseline_sha256']==old


def test_bad_second_hash_never_returns_report(tmp_path):
    old=tmp_path/'old.wav';new=tmp_path/'new.wav'
    digest=write_wav(old);write_wav(new,amplitude=.8)
    with pytest.raises(AudioContractError):
        compare_verified_audio(old,new,baseline_sha256=digest,candidate_sha256='0'*64)


def test_cli_fails_on_numerical_regression_with_json(tmp_path,capsys):
    a=tmp_path/'a.wav';b=tmp_path/'b.wav'
    da=write_wav(a,amplitude=.1);db=write_wav(b,amplitude=.35)
    policy=tmp_path/'policy.json'
    policy.write_bytes(ComparisonPolicy(maximum_sample_peak_increase=.04).encode())
    args=[str(a),str(b),'--baseline-sha256',da,'--candidate-sha256',db,
          '--policy',str(policy),'--fail-on-findings']
    assert compare_main(args)==1
    result=json.loads(capsys.readouterr().out)
    assert result['passed'] is False
    assert result['both_sources_verified'] is True


def test_cli_invalid_hash_produces_no_json(tmp_path,capsys):
    a=tmp_path/'a.wav';b=tmp_path/'b.wav'
    da=write_wav(a);write_wav(b,amplitude=.15)
    assert compare_main([str(a),str(b),'--baseline-sha256',da,
                         '--candidate-sha256','0'*64])==2
    assert capsys.readouterr().out==''


def test_batch_all_or_nothing_integrity(tmp_path,capsys):
    paths=[]
    for i in range(4):
        p=tmp_path/f'a/{i}.wav';digest=write_wav(p,amplitude=.1+.01*i)
        paths.append((p.relative_to(tmp_path).as_posix(),digest))
    pairs=(ComparisonPair('one',*paths[0],*paths[1]),
           ComparisonPair('two',*paths[2],paths[3][0],'f'*64))
    manifest=tmp_path/'compare.json'
    manifest.write_bytes(ComparisonManifest(ComparisonPolicy(),pairs).encode())
    assert batch_main([str(manifest)])==2
    assert capsys.readouterr().out==''


def test_batch_numerical_finding_has_complete_json(tmp_path,capsys):
    a=tmp_path/'a.wav';b=tmp_path/'b.wav'
    da=write_wav(a,amplitude=.15);db=write_wav(b,amplitude=.3)
    manifest=tmp_path/'batch.json'
    manifest.write_bytes(ComparisonManifest(
        ComparisonPolicy(maximum_sample_peak_increase=.02),
        (ComparisonPair('case','a.wav',da,'b.wav',db),)
    ).encode())
    assert batch_main([str(manifest),'--fail-on-findings'])==1
    record=json.loads(capsys.readouterr().out)
    assert record['pair_count']==1
    assert record['all_sources_verified'] is True
    assert not record['passed']
