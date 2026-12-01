"""Round-trip pitched instrument MIDI using the existing hash-verified parser."""
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
import struct
import numpy as np
import pytest

from sonumio.midi_wire import vlq
from sonumio.music_midi_read import decode_midi, inspect_midi
from sonumio.errors import GenerationError
from sonumio.audio_core.errors import AudioIntegrityError
from sonumio.audio_core.sample_instrument_midi import (
    MidiPartBinding, MidiMeter, InstrumentMidiOptions, export_instrument_midi,
)
from sonumio.audio_core.sample_instrument_midi_import import (
    MidiImportBinding, MidiImportOptions, import_instrument_midi,
)
from sonumio.audio_core.sample_instrument_model import InstrumentNote, InstrumentPart, PerformanceLane, PerformancePoint
from sonumio.audio_core.sample_instrument_io import InstrumentProject
from sonumio.audio_core.sample_instrument_render import PreparedInstrument
from sonumio.audio_core.sample_sequence import SequenceError, TempoMap, TempoPoint
from test_audio_core_sample_instrument_bundle import project_fixture


def exported(project=None, **kwargs):
    if project is None: project,_=project_fixture()
    return export_instrument_midi(project,InstrumentMidiOptions((MidiPartBinding('main',3,7),),**kwargs))


def import_options(project, **kwargs):
    args=dict(bindings=(MidiImportBinding(1,3,'main','patch',7),),render=project.options)
    args.update(kwargs)
    return MidiImportOptions(**args)


@pytest.mark.parametrize('value,expected',[(0,b'\x00'),(127,b'\x7f'),(128,b'\x81\x00'),(16383,b'\xff\x7f'),
    (16384,b'\x81\x80\x00'),(0xfffffff,b'\xff\xff\xff\x7f')])
def test_shared_wire_encoder_reference(value,expected):
    assert vlq(value)==expected


@pytest.mark.parametrize('invalid',[-1,True,0x10000000,1.2])
def test_shared_wire_rejects_invalid_values(invalid):
    with pytest.raises(GenerationError): vlq(invalid)


def test_standard_midi_export_preserves_exact_note_geometry_and_metadata():
    p,_=project_fixture(notes=(InstrumentNote('a','main',0,8,60,64),InstrumentNote('b','main',8,16,60,127)))
    result=exported(p,meters=(MidiMeter(0,4,4),MidiMeter(12,7,8)))
    parsed=decode_midi(result.data)
    assert parsed.format==1 and parsed.ppq==4000 and parsed.end==24
    assert [(n.pitch,n.start,n.stop,n.velocity,n.program,n.channel) for n in parsed.notes]==[(60,0,8,64,7,3),(60,8,16,127,7,3)]
    assert result.sha256==parsed.source_sha256
    assert inspect_midi(parsed)['tracks'][0]['time_signatures']==[{'tick':0,'numerator':4,'denominator':4},
        {'tick':12,'numerator':7,'denominator':8}]
    note_events=[e for e in parsed.tracks[1].channels if e.kind in (0x80,0x90)]
    assert [(e.tick,e.kind) for e in note_events]==[(0,0x90),(8,0x80),(8,0x90),(16,0x80)]


def test_midi_round_trip_pcm_identical_for_exact_controls():
    p,sources=project_fixture(channels=2,notes=(InstrumentNote('note','main',0,12,60,127),),controls=(
        PerformanceLane('main','bend',(PerformancePoint(2,-1),PerformancePoint(5,0))),
        PerformanceLane('main','expression',(PerformancePoint(3,0),PerformancePoint(7,1))),
        PerformanceLane('main','pan',(PerformancePoint(1,-1),PerformancePoint(6,1))),
        PerformanceLane('main','sustain',(PerformancePoint(8,1),PerformancePoint(14,0))),))
    e=exported(p); i=import_instrument_midi(e.data,p.bank,import_options(p),expected_sha256=e.sha256)
    assert i.project.score.controls==tuple(sorted(p.score.controls,key=lambda lane:lane.control))
    assert i.max_timing_drift_us==0
    a=PreparedInstrument(p.bank,p.score,sources,p.options).render(block_frames=3).audio.samples
    b=PreparedInstrument(p.bank,i.project.score,sources,p.options).render(block_frames=5).audio.samples
    np.testing.assert_array_equal(a,b)
    assert i.parts[0].max_abs_bend_cents==200


def test_pitch_bend_range_conversion_preserves_cents():
    p,_=project_fixture(channels=2,controls=(PerformanceLane('main','bend',(PerformancePoint(0,.5),)),))
    result=exported(p)
    wider=replace(p.bank,programs=(replace(p.bank.programs[0],bend_range_cents=400),))
    imported=import_instrument_midi(result.data,wider,import_options(p))
    val=imported.project.score.controls[0].points[0].value
    assert val==pytest.approx(.25,abs=1/8191)
    narrower=replace(p.bank,programs=(replace(p.bank.programs[0],bend_range_cents=50),))
    with pytest.raises(SequenceError,match='range'):
        import_instrument_midi(result.data,narrower,import_options(p))


def test_tempo_drift_exact_fraction_reference_and_tolerance():
    p,_=project_fixture(tempo=TempoMap(4000,(TempoPoint(0,123456),TempoPoint(12,111111))))
    e=exported(p)
    expected=sum((Fraction(record.microseconds_per_quarter)-Fraction(60_000_000_000,record.milli_bpm))*12/4000 for record in e.tempos)
    assert e.endpoint_drift_us==float(expected)
    assert e.max_absolute_drift_us>=abs(float(expected))
    with pytest.raises(SequenceError,match='drift'):
        exported(p,max_tempo_drift_us=0)


def test_probability_policy_and_attribute_loss():
    p,_=project_fixture(notes=(InstrumentNote('certain','main',0,4,60,127),
        InstrumentNote('never','main',5,8,60,127,chance_per_mille=0),InstrumentNote('maybe','main',9,13,60,127,chance_per_mille=500)))
    with pytest.raises(SequenceError,match='probability'): exported(p)
    all_notes=exported(p,probability='include-all')
    resolved=exported(p,probability='resolve')
    assert all_notes.parts[0].uncertain_notes_included==2
    assert len(decode_midi(all_notes.data).notes)==3
    assert resolved.parts[0].probability_skipped>=1
    assert all(n.start!=5 for n in decode_midi(resolved.data).notes)
    p,_=project_fixture(notes=(InstrumentNote('note','main',0,8,60,gain=.5),))
    with pytest.raises(SequenceError,match='gain/pan'): exported(p)
    assert exported(p,allow_note_attribute_loss=True).parts[0].note_gain_lost==1


def test_muted_parts_and_transpose_semantics():
    p,_=project_fixture(parts=(InstrumentPart('main','patch',transpose=5),InstrumentPart('mute','patch',muted=True)),
        notes=(InstrumentNote('a','main',0,8,60),InstrumentNote('b','mute',0,8,63)))
    result=export_instrument_midi(p,InstrumentMidiOptions((MidiPartBinding('main',0),MidiPartBinding('mute',1))))
    assert [n.pitch for n in decode_midi(result.data).notes]==[65]
    assert result.parts[1].muted_notes==1


def test_overlapping_equal_pitch_and_binding_errors():
    p,_=project_fixture(notes=(InstrumentNote('a','main',0,8,60),InstrumentNote('b','main',7,12,60)))
    with pytest.raises(SequenceError,match='overlapping'): exported(p)
    with pytest.raises(SequenceError,match='unique'):
        InstrumentMidiOptions((MidiPartBinding('a',1),MidiPartBinding('b',1)))
    with pytest.raises(SequenceError,match='cover'):
        export_instrument_midi(p,InstrumentMidiOptions((MidiPartBinding('missing',1),)))


def raw_track(events,end):
    out=bytearray();previous=0
    for tick,payload in events:
        out.extend(vlq(tick-previous)+payload);previous=tick
    out.extend(vlq(end-previous)+b'\xff\x2f\x00')
    return b'MTrk'+struct.pack('>I',len(out))+out


def raw_midi(tracks,ppq=4000):
    return b'MThd'+struct.pack('>IHHH',6,1,len(tracks),ppq)+b''.join(tracks)


def control_midi(extra=(), *, end=24, ppq=4000):
    events=[(0,b'\xc3\x07'),(0,b'\x93\x3c\x7f'),(8,b'\x83\x3c\x00'),*extra]
    return raw_midi([raw_track([],end),raw_track(sorted(events,key=lambda row:row[0]),end)],ppq)


def test_cc7_and_cc11_combined_with_rpn_state():
    p,_=project_fixture(channels=2)
    data=control_midi([(1,b'\xb3\x07\x40'),(2,b'\xb3\x0b\x20'),(3,b'\xb3\x65\x00'),
        (3,b'\xb3\x64\x00'),(3,b'\xb3\x06\x01'),(3,b'\xb3\x26\x32'),(4,b'\xe3\x7f\x7f')])
    result=import_instrument_midi(data,p.bank,import_options(p))
    by_name={lane.control:lane for lane in result.project.score.controls}
    assert by_name['expression'].points==(PerformancePoint(1,64/127),PerformancePoint(2,64*32/127**2))
    assert by_name['bend'].points==(PerformancePoint(4,.75),)
    assert result.parts[0].final_source_bend_range_cents==150


@pytest.mark.parametrize('event,description',[(b'\xb3\x01\x7f','cc-1'),(b'\xd3\x40','status-0xd0'),(b'\xb3\x06\x01','cc-6')])
def test_unsupported_controls_require_explicit_permission(event,description):
    p,_=project_fixture()
    data=control_midi([(1,event)])
    with pytest.raises(SequenceError,match='unsupported'): import_instrument_midi(data,p.bank,import_options(p))
    result=import_instrument_midi(data,p.bank,import_options(p,allow_unsupported=True))
    assert result.parts[0].unsupported_events==((description,1),)


def test_explicit_channel_scope_and_omission():
    p,_=project_fixture()
    notes=[(0,b'\x93\x3c\x7f'),(8,b'\x83\x3c\x00')]
    data=raw_midi([raw_track(notes,24),raw_track(notes,24)])
    opts=import_options(p,bindings=(MidiImportBinding(1,3,'main','patch'),))
    with pytest.raises(SequenceError,match='multiple tracks'): import_instrument_midi(data,p.bank,opts)
    with pytest.raises(SequenceError,match='missing explicit'): import_instrument_midi(data,p.bank,replace(opts,channel_scope='track'))
    r=import_instrument_midi(data,p.bank,replace(opts,channel_scope='track',allow_unmapped_channels=True))
    assert r.omitted_channels==((0,3,1),)


def test_mixed_program_and_mismatched_digest_rejected():
    p,_=project_fixture()
    data=control_midi([(9,b'\xc3\x08'),(9,b'\x93\x3c\x7f'),(12,b'\x83\x3c\x00')])
    with pytest.raises(SequenceError,match='program'): import_instrument_midi(data,p.bank,import_options(p))
    with pytest.raises(AudioIntegrityError): import_instrument_midi(data,p.bank,import_options(p),expected_sha256='0'*64)


def test_ppq_conversion_rejects_rounding_and_reports_timing_drift():
    p,_=project_fixture()
    data=control_midi([(3,b'\xb3\x0b\x40')])
    with pytest.raises(SequenceError,match='tick quantization'):
        import_instrument_midi(data,p.bank,import_options(p,target_ppq=2000))
    r=import_instrument_midi(data,p.bank,import_options(p,target_ppq=2000,max_target_tick_error=.5))
    assert r.max_target_tick_error==.5
    assert r.max_timing_drift_us==125
    assert r.project.score.length_ticks==12
    with pytest.raises(SequenceError,match='timing'):
        import_instrument_midi(data,p.bank,import_options(p,target_ppq=2000,max_target_tick_error=.5,max_timing_drift_us=100))


def test_corrupted_midi_and_sysex_policy():
    p,_=project_fixture()
    with pytest.raises(SequenceError): import_instrument_midi(b'broken',p.bank,import_options(p))
    data=control_midi([(3,b'\xf0\x02\x01\xf7')])
    with pytest.raises(SequenceError,match='SysEx'): import_instrument_midi(data,p.bank,import_options(p))
    assert import_instrument_midi(data,p.bank,import_options(p,allow_unsupported=True)).sysex_events==1
