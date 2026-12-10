"""Numeric and authenticated-WAV regression tests for 48 kHz K-weighted loudness."""
from __future__ import annotations

from hashlib import sha256
import json
import math
import wave
import numpy as np
import pytest

from sonumio.audio_core.contracts import make_buffer
from sonumio.audio_core.errors import AudioContractError, AudioIntegrityError, AudioLimitError
from sonumio.audio_core.streaming import FramePacket
from sonumio.audio_core.k_weighted_loudness import (
    GATE_WINDOW_FRAMES, GATE_HOP_FRAMES, MAX_FRAMES, PRE_A, PRE_B, RLB_A, RLB_B,
    WeightedLoudnessAccumulator, gate_weighted_blocks, lkfs_to_power,
    measure_weighted_loudness, power_to_lkfs,
)
from sonumio.audio_core.k_weighted_loudness_cli import inspect_verified_loudness, main


def tone(seconds=.5, amplitude=1., frequency=997., channels=1):
    n = int(48000*seconds)
    x = (amplitude*np.sin(2*np.pi*frequency*np.arange(n)/48000)).astype(np.float32)
    return make_buffer(np.repeat(x[None,:],channels,axis=0),48000)


def make_wav(path, *, channels=1, rate=48000, seconds=.5, amplitude=.5):
    n = int(rate*seconds)
    x = amplitude*np.sin(2*np.pi*997*np.arange(n,dtype=np.float64)/rate)
    pcm = np.rint(np.repeat(x[:,None],channels,axis=1)*32767).astype('<i2')
    with wave.open(str(path),'wb') as sink:
        sink.setnchannels(channels)
        sink.setsampwidth(2)
        sink.setframerate(rate)
        sink.writeframes(pcm.tobytes())
    return sha256(path.read_bytes()).hexdigest()


def test_official_filter_coefficients():
    assert PRE_A == (1.,-1.69065929318241,0.73248077421585)
    assert PRE_B == (1.53512485958697,-2.69169618940638,1.19839281085285)
    assert RLB_A == (1.,-1.99004745483398,0.99007225036621)
    assert RLB_B == (1.,-2.,1.)


def test_997hz_reference_anchor_and_stereo_channel_power():
    mono = measure_weighted_loudness(tone(.75,channels=1),packet_frames=1777)
    stereo = measure_weighted_loudness(tone(.75,channels=2),packet_frames=2777)
    assert mono.integrated_lkfs == pytest.approx(-3.01,abs=.08)
    assert stereo.integrated_lkfs-mono.integrated_lkfs == pytest.approx(10*math.log10(2),abs=1e-8)
    assert mono.as_dict()['broadcast_meter_certified'] is False
    assert mono.as_dict()['true_peak_measured'] is False


@pytest.mark.parametrize('packet_frames',[1,3,17,256,8192,65536])
def test_packet_partition_invariance(packet_frames):
    source = tone(.45,amplitude=.5,channels=2)
    expected = measure_weighted_loudness(source,packet_frames=8192)
    assert measure_weighted_loudness(source,packet_frames=packet_frames)==expected


def test_gain_in_decibels_scales_loudness():
    a = measure_weighted_loudness(tone(.5,amplitude=.8))
    b = measure_weighted_loudness(tone(.5,amplitude=.08))
    assert a.integrated_lkfs-b.integrated_lkfs == pytest.approx(20.,abs=.02)


def test_short_source_has_no_fabricated_integrated_measurement():
    short = measure_weighted_loudness(tone(.2))
    assert short.insufficient_duration
    assert short.complete_blocks==0
    assert short.integrated_lkfs is None
    assert short.omitted_tail_frames==short.frames


def test_silence_has_no_lkfs_reading():
    signal = make_buffer(np.zeros(48000,dtype=np.float32),48000)
    result = measure_weighted_loudness(signal)
    assert result.integrated_lkfs is None
    assert result.absolute_pass_blocks==0
    assert result.complete_blocks==7


def test_dc_is_heavily_suppressed():
    signal=make_buffer(np.full(48000,.5,dtype=np.float32),48000)
    result=measure_weighted_loudness(signal)
    assert result.ungated_weighted_lkfs < -25


def test_two_stage_gate_averages_power_not_decibels():
    powers=[lkfs_to_power(value) for value in [-10.,-20.,-60.,-80.]]
    gated=gate_weighted_blocks(powers)
    assert gated.absolute_pass_blocks==3
    assert gated.relative_pass_blocks==2
    assert gated.integrated_lkfs==pytest.approx(power_to_lkfs((powers[0]+powers[1])/2))


@pytest.mark.parametrize('powers',[[],[0.,0.],[lkfs_to_power(-80.)]])
def test_empty_or_below_absolute_gate(powers):
    assert gate_weighted_blocks(powers).integrated_lkfs is None


@pytest.mark.parametrize('powers',[[-1],[float('nan')],[float('inf')],['bad']])
def test_invalid_powers_fail_closed(powers):
    with pytest.raises(AudioContractError):gate_weighted_blocks(powers)


@pytest.mark.parametrize('rate,channels',[(44100,1),(48000,3),(48000,0),(96000,2),(48000,True)])
def test_unsupported_sample_rate_or_topology(rate,channels):
    with pytest.raises(AudioContractError):WeightedLoudnessAccumulator(rate,channels)


def test_expected_length_and_stream_completion():
    for bad in [0,True,MAX_FRAMES+1]:
        with pytest.raises(AudioLimitError):
            WeightedLoudnessAccumulator(48000,1,expected_frames=bad)
    meter=WeightedLoudnessAccumulator(48000,1,expected_frames=20)
    meter.update(FramePacket(48000,0,np.zeros((1,10),dtype=np.float32)))
    with pytest.raises(AudioIntegrityError):meter.finish()


def test_noncontiguous_packets_and_double_finish_are_rejected():
    meter=WeightedLoudnessAccumulator(48000,1)
    with pytest.raises(AudioContractError):
        meter.update(FramePacket(48000,2,np.zeros((1,10),dtype=np.float32)))
    meter.update(FramePacket(48000,0,np.zeros((1,10),dtype=np.float32)))
    meter.finish()
    with pytest.raises(AudioContractError):meter.finish()


@pytest.mark.parametrize('frames',[19199,19200,19201,23999,24000,24001])
def test_full_block_and_tail_geometry(frames):
    meter=WeightedLoudnessAccumulator(48000,1,expected_frames=frames)
    for start in range(0,frames,6000):
        meter.update(FramePacket(48000,start,np.zeros((1,min(6000,frames-start)),dtype=np.float32)))
    report=meter.finish()
    count=0 if frames<19200 else 1+(frames-19200)//4800
    assert report.complete_blocks==count
    assert report.omitted_tail_frames==(frames if count==0 else frames-(19200+(count-1)*4800))


def test_verified_wav_digest_and_loudness(tmp_path):
    source=tmp_path/'source.wav'
    digest=make_wav(source,amplitude=1.,seconds=.8)
    report=inspect_verified_loudness(source,expected_sha256=digest,packet_frames=1111)
    assert report.source_sha256==digest
    assert report.loudness['integrated_lkfs']==pytest.approx(-3.01,abs=.08)
    assert report.as_dict()['source_verified'] is True
    assert report.as_dict()['broadcast_meter_certified'] is False


def test_cli_policy_and_output(tmp_path,capsys):
    source=tmp_path/'input.wav'
    make_wav(source,amplitude=.5)
    assert main([str(source),'--min-lkfs','-3','--fail-on-warnings'])==1
    data=json.loads(capsys.readouterr().out)
    assert data['policy_passed'] is False
    assert main([str(source),'--min-lkfs','-30','--max-lkfs','-5','--fail-on-warnings'])==0
    assert json.loads(capsys.readouterr().out)['policy_passed'] is True


def test_cli_has_no_partial_json_on_hash_failure(tmp_path,capsys):
    source=tmp_path/'sha.wav'
    make_wav(source)
    assert main([str(source),'--expected-sha256','0'*64])==2
    assert capsys.readouterr().out==''


def test_cli_explicitly_rejects_non48k(tmp_path,capsys):
    source=tmp_path/'unsupported.wav'
    make_wav(source,rate=44100)
    assert main([str(source)])==2
    assert capsys.readouterr().out==''


def test_insufficient_duration_cannot_pass_loudness_ceiling(tmp_path):
    source=tmp_path/'short.wav'
    make_wav(source,seconds=.2)
    result=inspect_verified_loudness(source,minimum_lkfs=-70.)
    assert result.loudness['integrated_lkfs'] is None
    assert result.policy_passed is False


def test_invalid_threshold_order_is_rejected(tmp_path):
    source=tmp_path/'bad.wav'
    make_wav(source)
    with pytest.raises(AudioContractError):
        inspect_verified_loudness(source,minimum_lkfs=-10.,maximum_lkfs=-20.)
