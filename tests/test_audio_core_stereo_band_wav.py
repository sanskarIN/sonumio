"""Repository integration: real RIFF/WAV decoding, verification and CLI.

Run this against Sonumio's full package, not the local numeric-contract stub.
"""
from __future__ import annotations

from hashlib import sha256
import json
import wave
import numpy as np
import pytest

from sonumio.audio_core.errors import AudioContractError,AudioIntegrityError
from sonumio.audio_core.stereo_band_spectrum import (
    StereoBandLimits,inspect_verified_stereo_bands,
)
from sonumio.audio_core.stereo_band_spectrum_cli import main as cli_main


def _wav(path, *,channels=2,rate=48000,mode='same',frames=8192):
    n=np.arange(frames,dtype=np.float64)
    a=.48*np.sin(2*np.pi*1217*n/rate)+.2*np.sin(2*np.pi*4019*n/rate)
    if mode=='inverse': b=-a
    elif mode=='same': b=a.copy()
    elif mode=='gain':b=a*.5
    else: raise ValueError(mode)
    pcm=np.rint(np.stack((a,b),axis=-1).clip(-1,1)*32767).astype('<i2')
    with wave.open(str(path),'wb') as sink:
        sink.setnchannels(channels)
        sink.setsampwidth(2)
        sink.setframerate(rate)
        sink.writeframes(pcm[:,:channels].tobytes())
    return sha256(path.read_bytes()).hexdigest()


def test_verified_wav_reports_bounded_stereo_spectrum(tmp_path):
    path=tmp_path/'a.wav';digest=_wav(path)
    r=inspect_verified_stereo_bands(path,expected_sha256=digest)
    result=r.as_dict()
    assert result['source_verified'] is True
    assert result['source_sha256']==digest
    assert result['channels']==2
    assert len(result['bands'])==6
    assert result['passed'] is True
    assert result['physical_phase_measured'] is False


@pytest.mark.parametrize('packet_size',[17,257,4096,8192])
def test_wav_packet_independence(tmp_path,packet_size):
    path=tmp_path/'packet.wav';digest=_wav(path,frames=4096,mode='gain')
    base=inspect_verified_stereo_bands(path,expected_sha256=digest,packet_frames=8192)
    r=inspect_verified_stereo_bands(path,expected_sha256=digest,packet_frames=packet_size)
    assert r.as_dict()==base.as_dict()


def test_opposite_polarity_wav_triggers_mono_retention_policy(tmp_path):
    path=tmp_path/'opposite.wav';digest=_wav(path,mode='inverse')
    r=inspect_verified_stereo_bands(path,expected_sha256=digest,
        limits=StereoBandLimits(minimum_mono_retention=.7))
    assert not r.passed
    assert any(x.code=='mono-retention-low' for x in r.findings)


def test_hash_mismatch_rejects_output(tmp_path,capsys):
    path=tmp_path/'bad.wav';_wav(path)
    assert cli_main([str(path),'--expected-sha256','f'*64])==2
    assert capsys.readouterr().out==''


def test_explicit_numerical_policy_exit_status(tmp_path,capsys):
    path=tmp_path/'bad.wav';digest=_wav(path,mode='inverse')
    args=[str(path),'--expected-sha256',digest,
          '--min-mono-retention','.7','--fail-on-warnings']
    assert cli_main(args)==1
    result=json.loads(capsys.readouterr().out)
    assert result['source_sha256']==digest and result['passed'] is False


def test_cli_good_sample_produces_strict_json(tmp_path,capsys):
    path=tmp_path/'good.wav';_wav(path)
    assert cli_main([str(path)])==0
    data=json.loads(capsys.readouterr().out)
    assert data['source_verified'] and data['passed']


def test_non48khz_rejected_without_partial_json(tmp_path,capsys):
    path=tmp_path/'rate.wav';_wav(path,rate=44100)
    assert cli_main([str(path)])==2
    assert capsys.readouterr().out==''


def test_mono_wav_rejected(tmp_path,capsys):
    path=tmp_path/'mono.wav';_wav(path,channels=1)
    assert cli_main([str(path)])==2
    assert capsys.readouterr().out==''


def test_completely_bad_riff_fails(tmp_path,capsys):
    path=tmp_path/'garbage.wav';path.write_bytes(b'not a wave')
    assert cli_main([str(path)])==2
    assert capsys.readouterr().out==''


def test_cli_refuses_incorrect_fft_parameters(tmp_path,capsys):
    path=tmp_path/'normal.wav';_wav(path)
    assert cli_main([str(path),'--fft-frames','1023'])==2
    assert capsys.readouterr().out==''
