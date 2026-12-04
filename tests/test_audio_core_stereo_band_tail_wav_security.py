"""Fail-closed WAV/CLI regression tests for optional final spectral coverage.

Fixtures are synthetic original PCM, never recordings or model outputs.
Failures must not disclose an unverified report on standard output.
"""
from __future__ import annotations

from hashlib import sha256
import json
import struct
import wave

import numpy as np
import pytest

from sonumio.audio_core.stereo_band_spectrum_cli import main


def make_wav(path, frames=2049, rate=48000, channels=2):
    pcm=np.zeros((frames,channels),dtype='<i2')
    if channels==2:
        pcm[-1] = (21000,-21000)
    else:
        pcm[-1]=21000
    with wave.open(str(path),'wb') as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(pcm.tobytes())
    return path.read_bytes()


def run_checked(path,capfd,*,extra=(),sha=None):
    arguments=[str(path),'--include-partial-tail',*extra]
    if sha is not None:
        arguments+=['--expected-sha256',sha]
    code=main(arguments)
    out,err=capfd.readouterr()
    return code,out,err


@pytest.mark.parametrize('packet_frames',[1,17,511,8192])
def test_unmodified_canonical_wav_is_verified_before_report(tmp_path,capfd,packet_frames):
    path=tmp_path/'canonical.wav'
    original=make_wav(path)
    trusted=sha256(original).hexdigest()
    code,out,err=run_checked(path,capfd,
        extra=['--packet-frames',str(packet_frames)],sha=trusted)
    assert code==0 and not err
    doc=json.loads(out)
    assert doc['source_verified'] is True
    assert doc['source_sha256']==trusted
    assert doc['partial_tail_window_added'] is True
    assert doc['omitted_tail_frames']==0
    assert sha256(path.read_bytes()).hexdigest()==trusted


@pytest.mark.parametrize('mutation',['truncate','append','nonpcm','unexpected-hash'])
def test_mutated_or_mismatched_wav_fails_without_json(tmp_path,capfd,mutation):
    path=tmp_path/'corrupt.wav'
    raw=make_wav(path)
    original_sha=sha256(raw).hexdigest()
    if mutation=='truncate':
        path.write_bytes(raw[:-2])
    elif mutation=='append':
        path.write_bytes(raw+b'\x00')
    elif mutation=='nonpcm':
        changed=bytearray(raw)
        struct.pack_into('<H',changed,20,3)  # IEEE float, not integer PCM
        path.write_bytes(changed)
    else:
        changed=bytearray(raw)
        changed[-1] ^= 1
        path.write_bytes(changed)
    code,out,err=run_checked(path,capfd,sha=original_sha)
    assert code==2 and out==''
    assert 'Sonumio stereo band inspection' in err


@pytest.mark.parametrize('channels,rate',[(1,48000),(2,44100)])
def test_unsupported_channel_or_clock_rejects_report(tmp_path,capfd,channels,rate):
    path=tmp_path/'unsupported.wav'
    data=make_wav(path,rate=rate,channels=channels)
    code,out,err=run_checked(path,capfd,sha=sha256(data).hexdigest())
    assert code==2 and out==''
    assert 'Sonumio stereo band inspection' in err


def test_invalid_digest_is_fail_closed_before_file_open(tmp_path,capfd):
    missing=tmp_path/'missing.wav'
    code,out,err=run_checked(missing,capfd,sha='not-a-sha')
    assert code==2 and out==''
    assert err


def test_legacy_report_shape_remains_unchanged_by_default(tmp_path,capfd):
    path=tmp_path/'canonical.wav'
    data=make_wav(path)
    code=main([str(path),'--expected-sha256',sha256(data).hexdigest()])
    out,err=capfd.readouterr()
    assert code==0 and err==''
    doc=json.loads(out)
    assert 'include_partial_tail' not in doc['plan']
    assert 'partial_tail_window_added' not in doc
    assert doc['source_verified'] is True
