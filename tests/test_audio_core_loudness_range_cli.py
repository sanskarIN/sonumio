"""Authenticated single-pass WAV loudness and loudness-range delivery checks."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import wave

import numpy as np
import pytest

from sonumio.audio_core.errors import AudioContractError, AudioIntegrityError
from sonumio.audio_core.loudness_range_cli import (
    inspect_verified_loudness_range, main,
)


def _wav(path: Path, *, seconds=3.1, sample_rate=48000,
         channels=1, amplitude=.1, silence=False) -> str:
    count = round(seconds * sample_rate)
    if silence:
        x = np.zeros(count, dtype=np.float64)
    else:
        x = amplitude * np.sin(
            2*np.pi*997*np.arange(count, dtype=np.float64)/sample_rate
        )
    data=np.rint(np.tile(x[:,None],(1,channels))*32767).astype('<i2')
    with wave.open(str(path),'wb') as writer:
        writer.setnchannels(channels)
        writer.setframerate(sample_rate)
        writer.setsampwidth(2)
        writer.writeframes(data.tobytes())
    return sha256(path.read_bytes()).hexdigest()


def test_verified_wav_returns_both_loudness_and_range(tmp_path):
    source=tmp_path/'source.wav'
    digest=_wav(source)
    report=inspect_verified_loudness_range(source,expected_sha256=digest)
    assert report.source_sha256==digest
    assert report.sample_rate==48000
    assert report.channels==1
    assert report.loudness_range['range_lu']==pytest.approx(0,abs=.0001)
    assert report.integrated_loudness['integrated_lkfs'] is not None
    assert report.as_dict()['verified_source'] is True
    assert report.as_dict()['broadcast_meter_certified'] is False


def test_same_pcm_unchanged_before_and_after_inspection(tmp_path):
    source=tmp_path/'immutable.wav'
    expected=_wav(source)
    _=inspect_verified_loudness_range(source)
    assert sha256(source.read_bytes()).hexdigest()==expected


@pytest.mark.parametrize('packet_frames',[211,8192,16384,65536])
def test_verified_wav_packet_partition_invariance(tmp_path,packet_frames):
    source=tmp_path/'packets.wav'
    _wav(source,seconds=3.07)
    expected=inspect_verified_loudness_range(source,packet_frames=8192)
    actual=inspect_verified_loudness_range(source,packet_frames=packet_frames)
    assert actual.loudness_range==expected.loudness_range
    assert actual.integrated_loudness==expected.integrated_loudness


def test_cli_json_and_policy_exit_status(tmp_path,capsys):
    source=tmp_path/'cli.wav'
    digest=_wav(source,amplitude=.25)
    assert main([str(source),'--expected-sha256',digest,'--max-lra-lu','0.1',
                 '--fail-on-warnings'])==0
    data=json.loads(capsys.readouterr().out)
    assert data['policy_passed'] is True
    assert len(data['loudness_range']['windows'])==1
    assert data['source_sha256']==digest
    assert main([str(source),'--max-lkfs','-60','--fail-on-warnings'])==1
    failed=json.loads(capsys.readouterr().out)
    assert failed['policy_passed'] is False


def test_cli_summary_omits_redundant_windows(tmp_path,capsys):
    source=tmp_path/'summary.wav'
    _wav(source)
    assert main([str(source),'--summary-only'])==0
    data=json.loads(capsys.readouterr().out)
    assert 'windows' not in data['loudness_range']
    assert data['loudness_range']['window_count']==1


def test_wrong_sha_emits_no_partial_json(tmp_path,capsys):
    source=tmp_path/'wrong-sha.wav'
    _wav(source)
    assert main([str(source),'--expected-sha256','0'*64])==2
    captured=capsys.readouterr()
    assert captured.out==''
    assert captured.err


@pytest.mark.parametrize('bad_args',[
    ['--max-lra-lu','-1'],
    ['--max-lra-lu','nan'],
    ['--min-lkfs','-8','--max-lkfs','-20'],
    ['--packet-frames','0'],
    ['--packet-frames','65537'],
])
def test_invalid_delivery_policy_has_no_json(tmp_path,capsys,bad_args):
    source=tmp_path/'invalid-policy.wav'
    _wav(source,seconds=.05)
    assert main([str(source),*bad_args])==2
    assert capsys.readouterr().out==''


def test_empty_range_cannot_pass_asserted_ceiling(tmp_path):
    source=tmp_path/'short.wav'
    _wav(source,seconds=.1)
    checked=inspect_verified_loudness_range(source,maximum_lra_lu=10)
    assert checked.loudness_range['range_lu'] is None
    assert checked.policy_passed is False
    assert inspect_verified_loudness_range(source).policy_passed is True


def test_silence_cannot_pass_integrated_level_constraint(tmp_path):
    source=tmp_path/'silence.wav'
    _wav(source,silence=True)
    checked=inspect_verified_loudness_range(source,minimum_lkfs=-100)
    assert checked.integrated_loudness['integrated_lkfs'] is None
    assert checked.policy_passed is False


def test_non_48khz_wav_rejected_without_json(tmp_path,capsys):
    source=tmp_path/'44.wav'
    _wav(source,sample_rate=44100,seconds=.04)
    assert main([str(source)])==2
    assert capsys.readouterr().out==''


def test_stereo_original_topology_preserved(tmp_path):
    source=tmp_path/'stereo.wav'
    _wav(source,channels=2)
    measured=inspect_verified_loudness_range(source)
    assert measured.channels==2
    assert measured.loudness_range['channels']==2
    assert measured.integrated_loudness['channels']==2


def test_file_truncation_rejected_without_json(tmp_path,capsys):
    source=tmp_path/'broken.wav'
    _wav(source,seconds=.01)
    content=source.read_bytes()
    source.write_bytes(content[:-10])
    assert main([str(source)])==2
    assert capsys.readouterr().out==''


def test_unexpected_type_and_bad_range_rejected(tmp_path):
    source=tmp_path/'types.wav'
    _wav(source,seconds=.01)
    with pytest.raises(AudioContractError):
        inspect_verified_loudness_range(source,include_windows=1)
    with pytest.raises(AudioContractError):
        inspect_verified_loudness_range(source,maximum_lra_lu=True)
