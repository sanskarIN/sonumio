from dataclasses import replace
import math

import numpy as np
import pytest

from sonumio.audio_core.errors import AudioIntegrityError, AudioLimitError
from sonumio.audio_core.sample_instrument_tuning import (
    KeyboardMap, apply_program_tuning, build_tuning, parse_keyboard_map,
    parse_scala_scale, validate_tuning,
)
from sonumio.audio_core.sample_instrument_io import InstrumentProject, parse_instrument_project
from sonumio.audio_core.sample_instrument_midi import MidiPartBinding, InstrumentMidiOptions, export_instrument_midi
from sonumio.audio_core.sample_instrument_model import InstrumentNote, InstrumentProgram
from sonumio.audio_core.sample_instrument_compile import compile_instrument
from sonumio.audio_core.sample_instrument_authoring import inspect_zone_pitch_ranges
from sonumio.audio_core.sample_instrument_render import PreparedInstrument
from sonumio.audio_core.sample_sequence import SequenceError
from test_audio_core_sample_instrument import fixture


def scl(*values):
    return ('! original test scale\nTest scale\n'+str(len(values))+'\n'+'\n'.join(map(str,values))+'\n').encode()


def kbm(*values):
    return ('\n'.join(map(str,values))+'\n').encode()


def test_equal_temperament_all_keys():
    scale = parse_scala_scale(scl(*(f'{100*i}.0' for i in range(1,13))))
    table = build_tuning(scale)
    assert table.offsets == (0.,)*128
    assert table.frequency(69) == 440
    assert table.frequency(57) == 220
    assert scale.degree_cents(-1) == -100
    assert scale.degree_cents(-13) == -1300


def test_ratio_scale_exact_octave_and_fifth():
    scale = parse_scala_scale(scl('16/15','9/8','6/5','5/4','4/3','45/32','3/2','8/5','5/3','9/5','15/8','2'))
    mapping = KeyboardMap(0,127,60,60,256.,12)
    tuning = build_tuning(scale,mapping)
    assert tuning.frequency(60) == pytest.approx(256)
    assert tuning.frequency(67) == pytest.approx(384)
    assert tuning.frequency(48) == pytest.approx(128)
    assert tuning.frequency(72) == pytest.approx(512)
    assert tuning.summary()['keys'][67]['frequency_hz'] == pytest.approx(384)


def test_non_octave_period_and_mapped_degrees():
    scale = parse_scala_scale(scl('100.0','200.0','300.0','400.0','500.0','600.0'))
    mapping = parse_keyboard_map(kbm(6,0,127,60,60,256,6,0,1,2,4,3,5))
    tuning = build_tuning(scale,mapping)
    assert tuning.frequency(63) == pytest.approx(256*2**(400/1200))
    assert tuning.frequency(64) == pytest.approx(256*2**(300/1200))
    assert tuning.frequency(59) == pytest.approx(256*2**(-100/1200))
    assert tuning.mapping_sha256 == mapping.source_sha256


def test_partial_requires_explicit_extrapolation():
    scale = parse_scala_scale(scl(*(f'{100*i}.0' for i in range(1,13))))
    mapping = parse_keyboard_map(kbm(0,20,100,60,69,442,0))
    with pytest.raises(SequenceError,match='extrapolation'):
        build_tuning(scale,mapping)
    result = build_tuning(scale,mapping,extrapolate=True)
    assert result.extrapolated_keys == 47
    assert result.frequency(69) == pytest.approx(442)
    assert result.frequency(0) == pytest.approx(442*2**(-69/12))


@pytest.mark.parametrize('data',[b'',b'\xff',b'abc\n2\n100.0',scl('2/0'),scl('nan'),scl('2','3/2'),scl('1/2'),scl('0.0'),scl('1e2'),scl('-1.0'),scl('2/1\x00')])
def test_bad_scala(data):
    with pytest.raises((SequenceError, AudioLimitError)):
        parse_scala_scale(data)


@pytest.mark.parametrize('data',[kbm(2,0,127,60,69,440,2,0,'x'),kbm(1,0,127,60,69,440,0,0),kbm(0,60,127,60,59,440,0),kbm(0,0,127,60,69,'nan',0),kbm(1,0,127,60,69,440,1)])
def test_bad_keyboard(data):
    with pytest.raises(SequenceError):
        parse_keyboard_map(data)


@pytest.mark.parametrize('offsets',[[],(0,), (float('nan'),)*128, (True,)*128,(4801.,)*128])
def test_bad_tuning_table(offsets):
    with pytest.raises(SequenceError):
        validate_tuning(offsets)


def test_compiler_applies_absolute_offset_and_roundtrip():
    bank,score,sources,options = fixture(values=np.arange(32,dtype=np.float32), notes=(InstrumentNote('note','main',0,6,60,127),))
    project = InstrumentProject(bank,score,options)
    scale = parse_scala_scale(scl(*(f'{100*i}.0' for i in range(1,13))))
    table = build_tuning(scale,KeyboardMap(0,127,60,69,440*math.sqrt(2),12))
    retuned = apply_program_tuning(project,'patch',table,expected_project_sha256=project.sha256)
    assert parse_instrument_project(retuned.encode()) == retuned
    compiled = compile_instrument(retuned.bank,score,options)
    assert compiled.voices[0].pitch[0].ratio == pytest.approx(math.sqrt(2))
    rendered = PreparedInstrument(retuned.bank,score,sources,options).render().audio.samples[0]
    np.testing.assert_allclose(rendered[:6],np.arange(6)*math.sqrt(2),rtol=1e-7)
    assert retuned.score == project.score
    with pytest.raises(AudioIntegrityError):
        apply_program_tuning(retuned,'patch',table,expected_project_sha256=project.sha256)
    midi = InstrumentMidiOptions((MidiPartBinding('main',0),))
    with pytest.raises(SequenceError,match='microtuning'):
        export_instrument_midi(retuned,midi)
    assert export_instrument_midi(retuned,replace(midi,allow_note_attribute_loss=True)).parts[0].microtuning_lost


def test_pitch_range_includes_nonmonotonic_interior_key():
    bank,score,sources,options = fixture()
    zone = replace(bank.programs[0].zones[0], key_low=59,key_high=61)
    values = [0.]*128
    values[60] = 1200.
    program = InstrumentProgram('patch',(zone,),bend_range_cents=0,key_tuning_cents=tuple(values))
    row = inspect_zone_pitch_ranges(replace(bank,programs=(program,)),'patch',8000)[0]
    assert row.highest_ratio == pytest.approx(2.)
    assert row.lowest_ratio == pytest.approx(2**(-1/12))
