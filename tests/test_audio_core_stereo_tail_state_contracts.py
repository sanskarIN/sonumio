"""Bounded and fail-closed state machine tests for the opt-in tail path."""
from __future__ import annotations

import numpy as np
import pytest

from sonumio.audio_core.errors import AudioContractError, AudioIntegrityError, AudioLimitError
from sonumio.audio_core.stereo_band_spectrum import (
    StereoBandAccumulator, StereoBandPlan,MAX_PACKET_FRAMES,
)
from sonumio.audio_core.streaming import FramePacket


def _packet(start,size,*,rate=48000,channels=2):
    return FramePacket(rate,start,np.zeros((channels,size),dtype=np.float32))


def test_unknown_length_stream_matches_pinned_length_for_tail_enabled():
    data=(.12*np.sin(2*np.pi*999*np.arange(5321)/48000)).astype(np.float32)
    pcm=np.stack((data,-data))
    reports=[]
    for expected in (None,5321):
        acc=StereoBandAccumulator(48000,2,
            plan=StereoBandPlan(include_partial_tail=True),
            expected_frames=expected)
        start=0
        while start<pcm.shape[1]:
            stop=min(start+37,pcm.shape[1])
            acc.update(FramePacket(48000,start,pcm[:,start:stop]))
            assert acc.retained_frames < acc.plan.fft_frames
            start=stop
        reports.append(acc.finish().as_dict())
    assert reports[0]==reports[1]


@pytest.mark.parametrize('length',[1,255,1023])
def test_short_unpinned_stream_has_only_short_padding(length):
    acc=StereoBandAccumulator(48000,2,plan=StereoBandPlan(include_partial_tail=True))
    acc.update(_packet(0,length))
    result=acc.finish()
    assert result.windows==1
    assert result.short_zero_padded_window
    assert not result.partial_tail_window_added


def test_incomplete_expected_length_never_gets_padded_report():
    acc=StereoBandAccumulator(48000,2,plan=StereoBandPlan(include_partial_tail=True),
                              expected_frames=4096)
    acc.update(_packet(0,3000))
    with pytest.raises(AudioIntegrityError):
        acc.finish()


def test_double_finalization_rejected_after_padded_tail():
    acc=StereoBandAccumulator(48000,2,plan=StereoBandPlan(include_partial_tail=True))
    acc.update(_packet(0,2100))
    assert acc.finish().partial_tail_window_added
    with pytest.raises(AudioIntegrityError):
        acc.finish()
    with pytest.raises(AudioContractError):
        acc.update(_packet(2100,2))


@pytest.mark.parametrize('start',[1,12,512])
def test_discontinuous_or_reordered_packet_rejected(start):
    acc=StereoBandAccumulator(48000,2,plan=StereoBandPlan(include_partial_tail=True))
    with pytest.raises(AudioContractError):
        acc.update(_packet(start,4))
    acc.update(_packet(0,20))
    with pytest.raises(AudioContractError):
        acc.update(_packet(start,4))


def test_stereo_or_clock_switch_rejected():
    acc=StereoBandAccumulator(48000,2,plan=StereoBandPlan(include_partial_tail=True))
    acc.update(_packet(0,20))
    with pytest.raises(AudioContractError):
        acc.update(_packet(20,20,rate=44100))
    with pytest.raises(AudioContractError):
        acc.update(_packet(20,20,channels=1))


def test_larger_than_supported_packet_rejected_before_mutating_state():
    acc=StereoBandAccumulator(48000,2,plan=StereoBandPlan(include_partial_tail=True))
    with pytest.raises(AudioLimitError):
        acc.update(_packet(0,MAX_PACKET_FRAMES+1))
    assert acc.frames_seen==0
    acc.update(_packet(0,32))
    assert acc.finish().windows==1


def test_empty_finalization_rejected():
    acc=StereoBandAccumulator(48000,2,plan=StereoBandPlan(include_partial_tail=True))
    with pytest.raises(AudioIntegrityError):
        acc.finish()
