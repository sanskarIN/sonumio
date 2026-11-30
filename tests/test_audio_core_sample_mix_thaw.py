from dataclasses import replace
import json

import numpy as np
import pytest

from sonumio.audio_core.errors import AudioIntegrityError
from sonumio.audio_core.sample_mix_freeze import FreezeSelection, create_freeze, verify_freeze
from sonumio.audio_core.sample_mix_thaw import (ThawTrack, ThawPlan, parse_thaw_plan, thaw_mix,
    verify_thaw_render, publish_thaw, _clock_geometry)
from sonumio.audio_core.sample_sequence import SequenceError, TempoMap, TempoPoint
from sonumio.audio_core.sample_sequence_bundle import verify_bundle
from sonumio.audio_core.sample_sequence_preview import FrameRegion
from sonumio.audio_core.sample_sequence_project import pcm_bytes
from test_audio_core_sample_mix_archive import fixture


def frozen(region=FrameRegion(2,13)):
    b,r=fixture();r=replace(r,options=replace(r.options,region=region))
    return verify_freeze(create_freeze(b,r,(FreezeSelection('full'),FreezeSelection('bus-a','a'),FreezeSelection('bus-b','b'))))


def test_single_master_exact_editable_playback():
    f=frozen();p=ThawPlan(f.archive_sha256,(ThawTrack('full','new-track'),))
    assert parse_thaw_plan(p.encode())==p
    result=thaw_mix(f,p)
    identity,audio=f.source('full')
    assert result.project.sources==(identity,)
    assert pcm_bytes(result.sources['full'])==pcm_bytes(audio)
    actual=result.project.render(result.sources).audio
    np.testing.assert_array_equal(actual.samples,audio.samples)
    assert result.summary()['source_region']==[2,13]
    assert verify_thaw_render(result)['sample_values_verified']


@pytest.mark.parametrize('gain',[0.,.25,1.])
def test_explicit_node_mix_gains(gain):
    f=frozen();p=ThawPlan(f.archive_sha256,(ThawTrack('bus-a','a',.4),ThawTrack('bus-b','b',gain)),master_gain=.8)
    r=thaw_mix(f,p)
    assert verify_thaw_render(r)['frames']==11
    assert tuple(t.name for t in r.project.tracks)==('a','b')
    assert r.project.gain==.8


def test_master_and_nodes_requires_explicit_acknowledgement():
    f=frozen();p=ThawPlan(f.archive_sha256,(ThawTrack('full','a'),ThawTrack('bus-b','b')))
    with pytest.raises(SequenceError,match='double audio'):
        thaw_mix(f,p)
    assert verify_thaw_render(thaw_mix(f,replace(p,allow_master_and_nodes=True)))['sample_values_verified']


@pytest.mark.parametrize('rate,frames',[(8000,1),(8000,1200),(44100,932),(48000,48001),(192000,4),(192000,1000)])
def test_exact_clock_geometry(rate,frames):
    tempo=TempoMap(9600,(TempoPoint(0,400000),))
    ticks,tail=_clock_geometry(tempo,rate,frames)
    clock=tempo.clock(rate)
    assert ticks>0 and tail>=0
    assert clock.frame(ticks)+tail==frames
    assert clock.frame(ticks+1)>frames


def test_insufficient_tick_resolution():
    with pytest.raises(SequenceError,match='shorter than one tick'):
        _clock_geometry(TempoMap(1,(TempoPoint(0,120000),)),8000,1)


def test_digest_and_missing_source_guards():
    f=frozen();p=ThawPlan(f.archive_sha256,(ThawTrack('missing','a'),))
    with pytest.raises(SequenceError,match='unknown'):
        thaw_mix(f,p)
    with pytest.raises(AudioIntegrityError):
        thaw_mix(f,replace(p,freeze_sha256='0'*64))


def test_no_duplicate_tracks_or_assets():
    f=frozen()
    for tracks in ((ThawTrack('full','a'),ThawTrack('full','b')),(ThawTrack('full','a'),ThawTrack('bus-a','a'))):
        with pytest.raises(SequenceError):
            ThawPlan(f.archive_sha256,tracks)


def test_publication_verifies_output_before_atomic_write(tmp_path):
    f=frozen();p=ThawPlan(f.archive_sha256,(ThawTrack('full','new'),))
    path=tmp_path/'new.zip'
    with pytest.raises(AudioIntegrityError):
        publish_thaw(path,f,p,expected_sha256='0'*64)
    assert not path.exists()
    result=publish_thaw(path,f,p)
    checked=verify_bundle(path.read_bytes(),expected_sha256=result.archive_sha256)
    assert pcm_bytes(checked.sources['full'])==pcm_bytes(f.sources['full'])
    np.testing.assert_array_equal(checked.render().audio.samples,f.sources['full'].samples)
