"""EBU Tech 3342 LRA numeric reference, packet determinism and safety tests."""
from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from sonumio.audio_core.contracts import make_buffer
from sonumio.audio_core.errors import AudioContractError, AudioIntegrityError, AudioLimitError
from sonumio.audio_core.streaming import FramePacket
from sonumio.audio_core.k_weighted_loudness import lkfs_to_power
from sonumio.audio_core.loudness_range import (
    ABSOLUTE_GATE_LKFS, MAX_SHORT_TERM_WINDOWS, RELATIVE_GATE_LU,
    SHORT_TERM_FRAMES, SHORT_TERM_HOP_FRAMES, LoudnessRangeGate,
    StreamingLoudnessRangeAccumulator, _nearest_percentile,
    gate_loudness_range, measure_loudness_range,
)


def _tone(seconds=3.1, peak=.5, hz=997., channels=1):
    rate=48000
    t=np.arange(int(seconds*rate),dtype=np.float64)/rate
    x=(peak*np.sin(2*math.pi*hz*t)).astype(np.float32)
    return make_buffer(np.repeat(x[None,:],channels,axis=0),rate)


def _silence(seconds=3.1, channels=1):
    return make_buffer(np.zeros((channels,int(seconds*48000)),dtype=np.float32),48000)


@pytest.mark.parametrize('levels,expected',[
    ([-20.]*20+[-30.]*20,10.),
    ([-20.]*20+[-15.]*20,5.),
    ([-40.]*20+[-20.]*20,20.),
    ([-20.]*10+[-30.]*10+[-20.]*10,10.),
    ([-19.]*2,0.),
])
def test_official_two_level_power_series(levels,expected):
    result=gate_loudness_range([lkfs_to_power(x) for x in levels])
    assert result.range_lu==pytest.approx(expected,abs=1e-11)
    assert result.absolute_pass_windows==len(levels)
    assert result.relative_pass_windows==len(levels)
    assert result.percentile_method=='EBU-3342-nearest-half-up'


def test_absolute_gate_removes_silence_and_quiet_tail():
    powers=[lkfs_to_power(-80.),lkfs_to_power(-70.),lkfs_to_power(-20.),0.]
    result=gate_loudness_range(powers)
    assert result.absolute_pass_windows==2
    assert result.relative_pass_windows==1
    assert result.range_lu==0.
    assert result.relative_threshold_lkfs is not None


def test_relative_gate_discards_background_before_percentiles():
    power=[lkfs_to_power(-8.)]*30+[lkfs_to_power(-40.)]*2
    result=gate_loudness_range(power)
    assert result.absolute_pass_windows==32
    assert result.relative_pass_windows==30
    assert result.range_lu==0.


def test_empty_silent_and_below_floor_have_no_range():
    for values in [[],[0.],[0.,0.],[lkfs_to_power(-100.)]]:
        result=gate_loudness_range(values)
        assert result.range_lu is None
        assert result.absolute_pass_windows==0
        assert result.relative_pass_windows==0
        assert result.relative_threshold_lkfs is None


@pytest.mark.parametrize('values',[
    None, [float('nan')], [float('inf')], [-1], ['-20'], [True],
    tuple([0.]*(MAX_SHORT_TERM_WINDOWS+1)),
])
def test_bad_gate_power_inputs_rejected(values):
    with pytest.raises(AudioContractError):
        gate_loudness_range(values)


def test_percentile_ties_round_toward_high_rank():
    data=[1.,3.]
    assert _nearest_percentile(data,50)==3.
    assert _nearest_percentile(data,10)==1.
    assert _nearest_percentile(data,95)==3.
    assert _nearest_percentile([2.,2.,4.,4.],50)==4.
    with pytest.raises(AudioContractError):_nearest_percentile([],50)
    with pytest.raises(AudioContractError):_nearest_percentile([0.],101)


@pytest.mark.parametrize('packet_frames',[1,2,7,59,641,4096,65536])
def test_packet_invariance_of_3s_short_term_windows(packet_frames):
    audio=_tone(3.06,hz=440.,channels=2)
    expected=measure_loudness_range(audio,packet_frames=4096)
    actual=measure_loudness_range(audio,packet_frames=packet_frames)
    assert len(expected.windows)==1
    assert actual==expected
    assert actual.gate.range_lu==pytest.approx(0.)
    assert actual.omitted_tail_frames==int(.06*48000)


def test_filter_997hz_level_and_stereo_power():
    mono=measure_loudness_range(_tone(3.01,peak=1.))
    stereo=measure_loudness_range(_tone(3.01,peak=1.,channels=2))
    assert mono.windows[0].lkfs==pytest.approx(-3.01,abs=.09)
    assert stereo.windows[0].lkfs-mono.windows[0].lkfs==pytest.approx(10*math.log10(2),abs=1e-8)
    assert mono.gate.range_lu==0.
    assert mono.as_dict()['broadcast_meter_certified'] is False


def test_power_scales_as_20log10_gain():
    a=measure_loudness_range(_tone(3.02,peak=.8))
    b=measure_loudness_range(_tone(3.02,peak=.08))
    assert a.windows[0].lkfs-b.windows[0].lkfs==pytest.approx(20.,abs=.02)


def test_short_clip_not_invented_as_full_short_term():
    meter=measure_loudness_range(_tone(.05))
    assert meter.insufficient_duration
    assert meter.gate.range_lu is None
    assert len(meter.windows)==0
    assert meter.omitted_tail_frames==meter.frames


def test_exact_three_second_coverage():
    meter=measure_loudness_range(_tone(3.))
    assert meter.insufficient_duration is False
    assert len(meter.windows)==1
    assert meter.windows[0].start_frame==0
    assert meter.windows[0].stop_frame==144000
    assert meter.omitted_tail_frames==0
    assert meter.windows[0].power>0


def test_silence_three_seconds_has_no_lra():
    meter=measure_loudness_range(_silence(3.))
    assert len(meter.windows)==1
    assert meter.windows[0].power==0
    assert meter.windows[0].lkfs is None
    assert meter.gate.range_lu is None
    assert meter.as_dict(include_windows=False).get('windows') is None


def test_invalid_report_include_windows_flag():
    meter=measure_loudness_range(_silence(3.))
    with pytest.raises(AudioContractError):
        meter.as_dict(include_windows=1)


@pytest.mark.parametrize('rate,channels',[(0,1),(44100,1),(48000,0),(48000,3),(48000,True),(96000,2)])
def test_reject_unvalidated_filter_clock_or_channel_topology(rate,channels):
    with pytest.raises(AudioContractError):
        StreamingLoudnessRangeAccumulator(rate,channels)


@pytest.mark.parametrize('frames',[0,True,-1,48000*121])
def test_invalid_expected_duration(frames):
    with pytest.raises(AudioLimitError):
        StreamingLoudnessRangeAccumulator(48000,1,expected_frames=frames)


def test_missing_packet_contiguity_fails_closed():
    meter=StreamingLoudnessRangeAccumulator(48000,1)
    with pytest.raises(AudioContractError):
        meter.update(FramePacket(48000,3,np.zeros((1,100),dtype=np.float32)))
    assert meter.frames_seen==0


def test_packet_clock_and_channel_mismatch_fails_closed():
    meter=StreamingLoudnessRangeAccumulator(48000,1)
    with pytest.raises(AudioContractError):
        meter.update(FramePacket(44100,0,np.zeros((1,10),dtype=np.float32)))
    with pytest.raises(AudioContractError):
        meter.update(FramePacket(48000,0,np.zeros((2,10),dtype=np.float32)))
    assert meter.frames_seen==0


def test_no_partial_finish_or_double_finalize():
    meter=StreamingLoudnessRangeAccumulator(48000,1,expected_frames=50)
    meter.update(FramePacket(48000,0,np.zeros((1,30),dtype=np.float32)))
    with pytest.raises(AudioIntegrityError):meter.finish()
    meter.update(FramePacket(48000,30,np.zeros((1,20),dtype=np.float32)))
    result=meter.finish()
    assert result.frames==50
    with pytest.raises(AudioContractError):meter.finish()
    with pytest.raises(AudioContractError):
        meter.update(FramePacket(48000,50,np.zeros((1,10),dtype=np.float32)))


def test_short_buffer_rejects_non_audio():
    with pytest.raises(AudioContractError):measure_loudness_range(None)
    with pytest.raises(AudioContractError):measure_loudness_range(_tone(.01),packet_frames=0)


def test_bounded_power_retention_and_release():
    meter=StreamingLoudnessRangeAccumulator(48000,2,expected_frames=SHORT_TERM_FRAMES)
    assert meter.retained_power_frames==144000
    data=np.zeros((2,50000),dtype=np.float32)
    for offset in [0,50000,100000]:
        take=min(50000,144000-offset)
        meter.update(FramePacket(48000,offset,data[:,:take]))
    meter.finish()
    assert meter.retained_power_frames==0


def test_finite_gate_report_serialization():
    result=gate_loudness_range([lkfs_to_power(-15),lkfs_to_power(-25)])
    as_dict=result.as_dict()
    assert as_dict['absolute_threshold_lkfs']==-70
    assert as_dict['relative_pass_windows']==2
    assert math.isfinite(as_dict['range_lu'])
