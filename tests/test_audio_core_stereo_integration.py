"""Complete SHA-verified stereo WAV batch and CLI regression checks."""
from __future__ import annotations

from hashlib import sha256
import json
import wave

import numpy as np
import pytest

from sonumio.audio_core.stereo_delivery import (
    StereoDeliveryPolicy,inspect_verified_stereo,
)
from sonumio.audio_core.stereo_delivery_batch import StereoBatchManifest
from sonumio.audio_core.delivery_batch import DeliveryBatchItem
from sonumio.audio_core.stereo_delivery_cli import main
from sonumio.audio_core.errors import AudioContractError


def wav(path, *, polarity=1.,gain=1.,frames=12000):
    t=np.arange(frames,dtype=np.float64)/48000
    left=.3*np.sin(2*np.pi*997*t)
    right=gain*polarity*left
    pcm=np.rint(np.stack((left,right),axis=1)*32767).astype('<i2')
    with wave.open(str(path),'wb') as output:
        output.setnchannels(2);output.setsampwidth(2);output.setframerate(48000)
        output.writeframes(pcm.tobytes())
    return sha256(path.read_bytes()).hexdigest()


def test_exact_stereo_in_phase_retains_mono(tmp_path):
    path=tmp_path/'inphase.wav';digest=wav(path)
    result=inspect_verified_stereo(path,expected_sha256=digest)
    assert result.passed
    assert result.numerical.centered_correlation==pytest.approx(1,abs=1e-9)
    assert result.numerical.equal_mix_retention==pytest.approx(1,abs=1e-9)
    assert result.as_dict()['source_verified'] is True


def test_out_of_phase_stereo_fails_numerical_gates(tmp_path):
    path=tmp_path/'inverted.wav';digest=wav(path,polarity=-1)
    policy=StereoDeliveryPolicy(minimum_centered_correlation=0.,
        minimum_equal_mix_retention=.5)
    result=inspect_verified_stereo(path,policy,expected_sha256=digest)
    assert not result.passed
    assert {f.code for f in result.findings}=={'stereo-correlation-low','mono-retention-low'}
    assert result.numerical.equal_mix_retention<1e-9


def test_stereo_packet_partition_invariance(tmp_path):
    path=tmp_path/'packets.wav';digest=wav(path,gain=.25)
    baseline=inspect_verified_stereo(path,expected_sha256=digest,packet_frames=8192)
    for size in (1,7,131,4096):
        result=inspect_verified_stereo(path,expected_sha256=digest,packet_frames=size)
        assert result.numerical.centered_correlation==pytest.approx(
            baseline.numerical.centered_correlation,abs=1e-8)
        assert result.numerical.equal_mix_retention==pytest.approx(
            baseline.numerical.equal_mix_retention,abs=1e-8)


def test_cli_malformed_digest_has_no_json(tmp_path,capsys):
    path=tmp_path/'wrong.wav';wav(path)
    assert main([str(path),'--expected-sha256','0'*64])==2
    assert capsys.readouterr().out==''


def test_cli_numerical_failure_status_is_distinct(tmp_path,capsys):
    path=tmp_path/'invert.wav';digest=wav(path,polarity=-1)
    policy=tmp_path/'policy.json'
    policy.write_bytes(StereoDeliveryPolicy(minimum_centered_correlation=0.).encode())
    assert main([str(path),'--expected-sha256',digest,'--policy',str(policy),
                 '--fail-on-findings'])==1
    report=json.loads(capsys.readouterr().out)
    assert report['source_verified'] is True
    assert report['passed'] is False


def test_batch_partial_source_integrity_produces_no_stdout(tmp_path,capsys):
    old=tmp_path/'old.wav';new=tmp_path/'new.wav'
    d1=wav(old);wav(new,polarity=-1)
    manifest=StereoBatchManifest(StereoDeliveryPolicy(),(
        DeliveryBatchItem('old','old.wav',d1),
        DeliveryBatchItem('new','new.wav','0'*64),
    ))
    source=tmp_path/'batch.json';source.write_bytes(manifest.encode())
    assert main([str(source),'--batch'])==2
    assert capsys.readouterr().out==''
