"""Offline performance capture, exact clock inverse and polyphonic identities."""
from dataclasses import replace
from fractions import Fraction
import numpy as np
import pytest
from sonumio.audio_core.errors import AudioIntegrityError
from sonumio.audio_core.sample_instrument_recording import (KeyOn,KeyOff,PartControlEvent,NoteControlEvent,RecordingPlan,
    compile_recording,parse_recording,publish_recording)
from sonumio.audio_core.sample_instrument_model import InstrumentPart,InstrumentZone,SampleLoop
from sonumio.audio_core.sample_sequence import SequenceError,TempoMap,TempoPoint
from test_audio_core_sample_instrument_bundle import bundled


def plan(events=(),**changes):
    b=bundled();defaults=dict(bank_sha256=b.project.bank_sha256,tempo=TempoMap(4000,(TempoPoint(0,120000),)),
        length_ticks=24,sample_rate=8000,parts=(InstrumentPart('main','patch'),),events=events)
    return RecordingPlan(**{**defaults,**changes})


def test_overlapping_same_key_uses_distinct_physical_identity():
    p=plan((KeyOn(1,'main','a',60,100),KeyOn(3,'main','b',60,80),KeyOff(7,'main','b'),KeyOff(8,'main','a')))
    r=compile_recording(p)
    assert [(n.name,n.start_tick,n.stop_tick,n.velocity) for n in r.score.notes]==[('a',1,8,100),('b',3,7,80)]
    assert r.maximum_frame_error==0 and parse_recording(p.encode())==p


def test_inverse_tempo_change_matches_exact_clock():
    tempo=TempoMap(4000,(TempoPoint(0,120000),TempoPoint(12,60000)))
    p=plan((KeyOn(10,'main','a',60,100),KeyOff(28,'main','a')),tempo=tempo)
    n=compile_recording(p).score.notes[0]
    assert (n.start_tick,n.stop_tick)==(10,20)


def test_quantization_guard_and_nearest_tie_policy():
    tempo=TempoMap(1000,(TempoPoint(0,120000),))
    p=plan((KeyOn(3,'main','a',60,100),KeyOff(11,'main','a')),tempo=tempo)
    with pytest.raises(SequenceError,match='timing error'):compile_recording(p)
    r=compile_recording(replace(p,maximum_frame_error=1))
    assert r.maximum_frame_error==1
    assert (r.score.notes[0].start_tick,r.score.notes[0].stop_tick)==(1,3)


def test_note_controls_keep_per_note_identity_and_normalized_time():
    p=plan((KeyOn(0,'main','a',60,100),KeyOn(2,'main','b',60,80),NoteControlEvent(4,'main','a','gain',.25),
        NoteControlEvent(4,'main','b','pitch_cents',500),NoteControlEvent(4,'main','a','gain',.5),KeyOff(8,'main','a'),KeyOff(10,'main','b')))
    r=compile_recording(p);a,b=r.score.notes
    assert a.curves[0].points[0].position_per_mille==500 and a.curves[0].points[0].value==.5
    assert b.curves[0].points[0].position_per_mille==250
    assert r.note_control_collisions==1


def test_part_controls_same_tick_last_wins_and_defaults_removed():
    p=plan((PartControlEvent(0,'main','sustain',0),PartControlEvent(2,'main','sustain',1),PartControlEvent(2,'main','sustain',0),
        PartControlEvent(5,'main','sustain',1),PartControlEvent(7,'main','sustain',1),PartControlEvent(8,'main','sustain',0)))
    r=compile_recording(p)
    assert [(q.tick,q.value) for q in r.score.controls[0].points]==[(5,1),(8,0)]
    assert r.part_control_collisions==1


def test_unclosed_keys_require_explicit_end_policy():
    p=plan((KeyOn(2,'main','a',60,100),))
    with pytest.raises(SequenceError,match='unclosed'):compile_recording(p)
    r=compile_recording(replace(p,close_open_notes=True))
    assert r.score.notes[0].stop_tick==24 and r.note_reports[0].closed_at_end


@pytest.mark.parametrize('events',[(KeyOff(2,'main','a'),),(NoteControlEvent(2,'main','a','gain',.5),),
    (KeyOn(1,'main','a',60,100),KeyOff(1,'main','a')),(KeyOn(1,'main','a',60,100),KeyOff(2,'main','a'),KeyOn(3,'main','a',60,100))])
def test_malformed_physical_event_sequences(events):
    with pytest.raises(SequenceError): compile_recording(plan(events))


def test_capture_order_and_bounds():
    with pytest.raises(SequenceError): plan((KeyOn(2,'main','a',60,100),KeyOff(1,'main','a')))
    with pytest.raises(SequenceError): plan((KeyOn(25,'main','a',60,100),))
    with pytest.raises(SequenceError): plan((KeyOn(1,'unknown','a',60,100),))


def test_recording_publication_binds_exact_bank_and_renders(tmp_path):
    b=bundled(values=np.ones(16),zones=(InstrumentZone('a','src',0,16,loop=SampleLoop(0,16)),))
    p=plan((KeyOn(2,'main','a',60,100),PartControlEvent(4,'main','expression',.5),KeyOff(8,'main','a')),
        bank_sha256=b.project.bank_sha256)
    out=tmp_path/'take.zip';r,verified=publish_recording(out,b,p)
    assert out.exists() and verified.project.score==r.score
    np.testing.assert_array_equal(verified.prepare().render().audio.samples[0,:9],[0,0,1,1,.5,.5,.5,.5,0])
    bad=tmp_path/'bad.zip'
    with pytest.raises(AudioIntegrityError): publish_recording(bad,b,replace(p,bank_sha256='a'*64))
    assert not bad.exists()
