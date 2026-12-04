"""Opt-in final-window Welch regression tests for integrated Sonumio v0.0.4."""
from __future__ import annotations

from hashlib import sha256
import json
import wave

import numpy as np
import pytest

from sonumio.audio_core.errors import AudioContractError, AudioLimitError
from sonumio.audio_core.streaming import FramePacket
from sonumio.audio_core.stereo_band_spectrum import (
    StereoBandAccumulator, StereoBandPlan, REFERENCE_RATE, MAX_FRAME_COUNT,
    MAX_WORK,
)


def inspect(data, *, plan, packet_frames=8192):
    analyzer = StereoBandAccumulator(REFERENCE_RATE, 2, plan=plan,
                                      expected_frames=data.shape[1])
    for offset in range(0, data.shape[1], packet_frames):
        analyzer.update(FramePacket(REFERENCE_RATE, offset,
                                    data[:, offset:offset+packet_frames]))
    return analyzer.finish()


@pytest.mark.parametrize('frames', [1, 255, 256, 1023, 1024, 1025,
                                    1536, 2048, 4096, 4097])
def test_window_geometry_matches_actual_completed_windows(frames):
    data = np.zeros((2, frames), dtype=np.float32)
    for pad in (False, True):
        plan = StereoBandPlan(include_partial_tail=pad)
        report = inspect(data, plan=plan)
        assert report.windows == plan.window_count(frames)
        assert report.short_zero_padded_window == (frames < plan.fft_frames)
        if pad:
            assert report.omitted_tail_frames == 0
        assert report.partial_tail_window_added == (pad and frames >= 1024)


@pytest.mark.parametrize('packet', [1, 7, 255, 511, 512, 1023, 8192])
def test_final_window_is_packet_partition_invariant(packet):
    n = np.arange(8193)
    left = .3 * np.sin(2*np.pi*937*n/REFERENCE_RATE)
    right = .2 * np.cos(2*np.pi*1007*n/REFERENCE_RATE)
    data = np.stack((left, right)).astype(np.float32)
    plan = StereoBandPlan(include_partial_tail=True)
    assert inspect(data,plan=plan,packet_frames=packet).as_dict() == inspect(
        data,plan=plan,packet_frames=8193).as_dict()


def test_optional_tail_catches_end_sample_lost_to_hann_taper():
    data = np.zeros((2,4096), dtype=np.float32)
    data[0,-1] = .9
    data[1,-1] = -.9
    baseline = inspect(data,plan=StereoBandPlan())
    padded = inspect(data,plan=StereoBandPlan(include_partial_tail=True))
    baseline_energy = max(b.reference_rms for b in baseline.bands)
    padded_energy = max(b.reference_rms for b in padded.bands)
    assert padded_energy > 100 * baseline_energy
    assert padded.windows == baseline.windows + 1
    assert padded.partial_tail_window_added
    assert not baseline.partial_tail_window_added
    assert 'include_partial_tail' not in baseline.as_dict()['plan']
    assert 'partial_tail_window_added' not in baseline.as_dict()
    assert padded.omitted_tail_frames == 0
    assert padded.as_dict()['source_verified'] is False
    assert any(b.mono_retention == pytest.approx(0., abs=1e-8)
               for b in padded.bands if b.reference_rms > .001)


def test_nonoverlap_exact_end_has_no_extra_window():
    plan = StereoBandPlan(fft_frames=1024,hop_frames=1024,
                           include_partial_tail=True)
    result = inspect(np.zeros((2,4096),np.float32),plan=plan)
    assert result.windows == 4
    assert not result.partial_tail_window_added


def test_nonoverlap_nonexact_end_gets_padded_window():
    plan = StereoBandPlan(fft_frames=1024,hop_frames=1024,
                           include_partial_tail=True)
    result = inspect(np.zeros((2,4097),np.float32),plan=plan)
    assert result.windows == 5
    assert result.partial_tail_window_added
    assert result.omitted_tail_frames == 0


@pytest.mark.parametrize('invalid',[None,0,1,'true',np.bool_(True)])
def test_partial_tail_flag_rejects_nonboolean(invalid):
    with pytest.raises(AudioContractError):
        StereoBandPlan(include_partial_tail=invalid)


def test_expensive_partial_tail_preflight_remains_bounded():
    with pytest.raises(AudioLimitError):
        StereoBandAccumulator(REFERENCE_RATE,2,
            plan=StereoBandPlan(fft_frames=8192,hop_frames=1,
                                include_partial_tail=True),
            expected_frames=MAX_FRAME_COUNT)


def test_exact_work_budget_accounts_for_optional_last_window():
    # The legacy full-window count exactly spends the FFT work budget.
    # Adding one final window must fail during construction, not midstream.
    maximum_complete=MAX_WORK//(2*1024)
    length=1024+(maximum_complete-1)
    old=StereoBandPlan(fft_frames=1024,hop_frames=1)
    new=StereoBandPlan(fft_frames=1024,hop_frames=1,
                       include_partial_tail=True)
    assert old.window_count(length)==maximum_complete
    assert new.window_count(length)==maximum_complete+1
    StereoBandAccumulator(REFERENCE_RATE,2,plan=old,expected_frames=length)
    with pytest.raises(AudioLimitError):
        StereoBandAccumulator(REFERENCE_RATE,2,plan=new,expected_frames=length)


def test_window_count_matches_independent_hop_reference():
    rng = np.random.default_rng(20261204)
    for _ in range(300):
        fft = int(rng.choice([256,512,1024,2048]))
        hop = int(rng.integers(1,fft+1))
        frames = int(rng.integers(1,12001))
        complete = max(0,1+(frames-fft)//hop)
        # Direct enumeration of valid complete starts provides an oracle
        # independent of the implementation's closed-form budget count.
        complete_positions = list(range(0,max(0,frames-fft+1),hop))
        assert complete == len(complete_positions)
        last_next = len(complete_positions)*hop
        expected = complete + int(frames>last_next)
        plan = StereoBandPlan(fft_frames=fft,hop_frames=hop,
                              edges_hz=(0.,24000.),include_partial_tail=True)
        assert plan.window_count(frames) == expected


def test_identical_channels_remain_coherent_after_tail_padding():
    frames=4101
    positions=np.arange(frames)
    wave=(.2*np.sin(2*np.pi*1500*positions/REFERENCE_RATE)).astype(np.float32)
    data=np.stack((wave,wave))
    report=inspect(data,plan=StereoBandPlan(include_partial_tail=True),
                   packet_frames=53)
    active=[band for band in report.bands if band.reference_rms>.001]
    assert active
    assert all(band.mono_retention==pytest.approx(1.,abs=1e-6)
               for band in active)
    assert all(band.coherence_magnitude_squared==pytest.approx(1.,abs=1e-6)
               for band in active)


def test_sha_verified_wav_cli_opt_in_covers_final_sample(tmp_path,capsys):
    from sonumio.audio_core.stereo_band_spectrum_cli import main
    pcm = np.zeros((4096,2),dtype='<i2')
    pcm[-1] = (24000,-24000)
    source = tmp_path/'end_impulse.wav'
    with wave.open(str(source),'wb') as output:
        output.setnchannels(2)
        output.setsampwidth(2)
        output.setframerate(REFERENCE_RATE)
        output.writeframes(pcm.tobytes())
    original = source.read_bytes()
    digest = sha256(original).hexdigest()
    assert main([str(source),'--expected-sha256',digest,
                 '--include-partial-tail']) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload['source_verified'] is True
    assert payload['source_sha256'] == digest
    assert payload['partial_tail_window_added'] is True
    assert payload['omitted_tail_frames'] == 0
    assert payload['windows'] == 8
    assert sha256(source.read_bytes()).hexdigest() == digest


def test_sha_mismatch_remains_fail_closed_under_partial_tail(tmp_path,capsys):
    from sonumio.audio_core.stereo_band_spectrum_cli import main
    source = tmp_path/'small.wav'
    pcm = np.zeros((2048,2),dtype='<i2')
    with wave.open(str(source),'wb') as output:
        output.setnchannels(2)
        output.setsampwidth(2)
        output.setframerate(REFERENCE_RATE)
        output.writeframes(pcm.tobytes())
    assert main([str(source),'--include-partial-tail',
                 '--expected-sha256','f'*64]) == 2
    assert capsys.readouterr().out == ''
