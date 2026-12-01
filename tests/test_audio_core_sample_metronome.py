from dataclasses import replace
import json

import numpy as np
import pytest

from sonumio.audio_core.contracts import make_buffer
from sonumio.audio_core.errors import AudioContractError, AudioLimitError
from sonumio.audio_core.sample_metronome import (ClickTone, MetronomeOptions, PreparedMetronome,
    compile_metronome, encode_metronome_options, mix_metronome, parse_metronome_options)
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_preview import FrameRegion
from test_audio_core_sample_musical_grid import score_fixture


def test_mixed_meter_exact_tick_frame_and_accent_geometry():
    score=score_fixture()
    schedule=compile_metronome(score,8000)
    assert schedule.total_frames==64000
    assert len(schedule.events)==20
    assert [e.start_frame for e in schedule.events if e.kind=='downbeat']==[0,16000,32000,48000]
    clock=score.compile().tempo.clock(8000)
    assert all(e.start_frame==clock.frame(e.tick) for e in schedule.events)
    assert schedule.events[8].bar==3 and schedule.events[8].beat==1
    assert schedule.events[9].start_frame==34667
    assert schedule.max_polyphony==1
    assert 'events' not in schedule.as_dict()
    assert len(schedule.as_dict(include_events=True)['events'])==20


def test_subdivisions_and_strict_ppq():
    score=score_fixture()
    schedule=compile_metronome(score,8000,MetronomeOptions(subdivision=3))
    assert len(schedule.events)==60
    assert [e.kind for e in schedule.events[:4]]==['downbeat','subbeat','subbeat','beat']
    assert [e.tick for e in schedule.events[:4]]==[0,160,320,480]
    with pytest.raises(SequenceError,match='exactly'):
        compile_metronome(score,8000,MetronomeOptions(subdivision=7))


@pytest.mark.parametrize('block',[1,17,111,1024,4096])
def test_regional_click_phase_and_envelope_match_full_render(block):
    prepared=PreparedMetronome(score_fixture(),8000,MetronomeOptions(subdivision=3,channels=2))
    full=prepared.render().audio.samples
    region=FrameRegion(31900,33100)
    parts=list(prepared.blocks(region,block))
    np.testing.assert_array_equal(np.concatenate([p.audio.samples for p in parts],axis=1),full[:,region.start:region.stop])
    np.testing.assert_array_equal(full[0],full[1])
    assert full[0,32000]==0
    assert np.any(full[0,32001:32280])


def test_overlapping_clicks_preserve_explicit_overrange():
    tone=ClickTone(1000,1,250)
    prepared=PreparedMetronome(score_fixture(),8000,MetronomeOptions(8,tone,tone,tone))
    assert prepared.schedule.max_polyphony>1
    full=prepared.render()
    assert full.stats.peak>0
    assert full.as_dict()['normalized'] is False


@pytest.mark.parametrize('factory',[lambda: ClickTone(0,.5,20),lambda: ClickTone(200,2,20),
    lambda: ClickTone(200,.5,True),lambda: MetronomeOptions(subdivision=True),
    lambda: MetronomeOptions(channels=3),lambda: MetronomeOptions(gain=float('nan'))])
def test_invalid_options(factory):
    with pytest.raises(SequenceError):
        factory()


def test_nyquist_rejection():
    with pytest.raises(SequenceError,match='Nyquist'):
        compile_metronome(score_fixture(),8000,MetronomeOptions(beat=ClickTone(4000,.5,20)))


def test_options_roundtrip_and_unknown_fields():
    options=MetronomeOptions(3,ClickTone(1500,.2,20),channels=2,gain=.9)
    assert parse_metronome_options(encode_metronome_options(options))==options
    for update in [{'foo':1},{'format':'bad'},{'beat':{'frequency_hz':1000}}]:
        obj=json.loads(encode_metronome_options(options));obj.update(update)
        with pytest.raises(SequenceError):
            parse_metronome_options(json.dumps(obj).encode())


def test_click_count_budget_before_allocation(monkeypatch):
    from sonumio.audio_core import sample_metronome as module
    monkeypatch.setattr(module,'MAX_CLICKS',19)
    with pytest.raises(AudioLimitError,match='count'):
        compile_metronome(score_fixture(),8000)


def test_render_and_work_budget(monkeypatch):
    from sonumio.audio_core import sample_metronome as module
    prepared=PreparedMetronome(score_fixture(),8000)
    monkeypatch.setattr(module,'MAX_RENDER_SAMPLES',10)
    with pytest.raises(AudioLimitError,match='PCM'):
        prepared.render(FrameRegion(0,11))
    assert prepared.render(FrameRegion(0,10)).audio.frames==10
    monkeypatch.setattr(module,'MAX_CLICK_WORK',10)
    with pytest.raises(AudioLimitError,match='work'):
        compile_metronome(score_fixture(),8000)


def test_mix_mono_click_with_stereo_preserves_channels_and_checks_overrange():
    click=PreparedMetronome(score_fixture(),8000).render(FrameRegion(0,280))
    audio=make_buffer(np.ones((2,280),dtype=np.float32),8000)
    with pytest.raises(AudioContractError,match='normalized'):
        mix_metronome(audio,click)
    mixed=mix_metronome(audio,click,audio_gain=.5,click_gain=.5)
    np.testing.assert_array_equal(mixed.samples,(audio.samples.astype(np.float64)*.5+click.audio.samples.astype(np.float64)*.5).astype(np.float32))
    assert mix_metronome(audio,click,allow_overrange=True).samples.max()>1.
    with pytest.raises(AudioContractError,match='clock'):
        mix_metronome(make_buffer(audio.samples,16000),click)
