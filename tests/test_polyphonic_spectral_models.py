"""Independent analytic, spectral, event and CLI checks for procedural spectra."""

from dataclasses import asdict
import json
import math

import numpy as np
import pytest

from sonumio.audio_core.polyphonic_expression import ExpressionPoint
from sonumio.audio_core.polyphonic_pitch import PitchPoint
from sonumio.audio_core.polyphonic_spectra import SIDEBAND_ORDER, modulation_weights
from sonumio.audio_core.polyphonic_synthesis import (
    Envelope, FMTimbre, Note, PolyphonicRenderer, Settings, SpectralPartial,
    SpectrumTimbre, SynthesisError, note_frequency,
)
from sonumio.audio_core.polyphonic_synthesis_io import FORMAT, parse_plan, render_wav


TAU = 2*math.pi
HELD = Envelope(0., 0., 1., 0.)


def _render(notes, settings, instrument, *, block=4096):
    renderer = PolyphonicRenderer(notes, settings, timbres={'sine': instrument})
    return np.concatenate(tuple(renderer.blocks(block))), renderer


def _fourier_weights(index):
    # Independent discrete Fourier integral of the unit-amplitude phasor.
    phase = TAU*np.arange(4096)/4096
    return np.fft.fft(np.exp(1j*index*np.sin(phase)))/len(phase)


def _normalization(index):
    coefficients = _fourier_weights(index)
    return max(1., np.abs(coefficients[np.arange(-SIDEBAND_ORDER, SIDEBAND_ORDER+1)]).sum())


def _reference(cycles, model, index):
    return np.sin(
        TAU*(model.carrier_ratio*cycles + model.carrier_phase)
        + index*np.sin(TAU*(model.modulator_ratio*cycles + model.modulator_phase))
    )/_normalization(index)


@pytest.mark.parametrize('index', [0., .001, .5, 2.404825557695773, 4.25, 8.])
def test_sideband_weights_match_independent_fourier_integral(index):
    expected = _fourier_weights(index)[:SIDEBAND_ORDER+1]
    assert np.max(np.abs(expected-modulation_weights(index))) < 1e-13


@pytest.mark.parametrize('index', [0., .5, 4.25, 8.])
@pytest.mark.parametrize('velocity', [43, 127])
def test_two_operator_fm_matches_direct_analytic_reference(index, velocity):
    rate = 48000
    model = FMTimbre(1.25, 1.5, index, HELD, .173, -.091, .86)
    note = Note('fm', 0, rate//4, 69, velocity, 'sine')
    actual, renderer = _render([note], Settings(rate, 1, 1), model)
    cycles = note_frequency(note.key)*np.arange(len(actual))/rate
    v = velocity/127
    expected = _reference(cycles, model, index*(1-.86*(1-v)))*v**1.25*renderer.mix_gain
    assert np.max(np.abs(actual[:,0]-expected)) < 6e-10


@pytest.mark.parametrize('mode', ['conservative', 'adaptive'])
def test_high_register_sidebands_match_oversampled_filter_and_reject_alias(mode):
    rate = 24000
    factor = 16
    model = FMTimbre(1.25, 1.5, 8., HELD, .173, -.091, 0.)
    note = Note('high', 0, rate, 105, 127, 'sine')
    actual, renderer = _render([note], Settings(rate, 1, 1, bandlimit_mode=mode), model)
    cycles = note_frequency(note.key)*np.arange(rate*factor)/(rate*factor)
    ideal = _reference(cycles, model, 8.)*renderer.mix_gain
    bins = np.fft.rfftfreq(len(ideal), 1/(rate*factor))
    fraction = np.clip((bins/rate-.38)/.07, 0., 1.)
    gain = 1. - fraction*fraction*(3.-2.*fraction)
    gain[0] = 0.
    filtered = np.fft.irfft(np.fft.rfft(ideal)*gain, n=len(ideal))[::factor]
    error = np.linalg.norm(actual[:,0]-filtered)/np.linalg.norm(filtered)
    naive_error = np.linalg.norm(ideal[::factor]-filtered)/np.linalg.norm(filtered)
    assert error < 6e-10
    assert naive_error > .5
    assert renderer.stats.clipping == 0


def test_zero_frequency_fm_branch_does_not_feed_dc():
    # Identical carrier/modulator ratios produce the n=-1 DC term. Neither
    # carrier nor modulator phase is zero, so naive PM has measurable DC.
    rate = 24000
    model = FMTimbre(1., 1., 1.7, HELD, .23, 0., 0.)
    note = Note('dc', 0, rate, 69, 127, 'sine')
    actual, renderer = _render([note], Settings(rate, 1, 1), model)
    nominal = _reference(440*np.arange(rate)/rate, model, 1.7)
    assert abs(np.mean(nominal)) > .1
    assert abs(np.mean(actual)) < 1e-12
    assert all(ratio > 0 for ratio, _, _, _ in renderer._pending[0].spectrum)


@pytest.mark.parametrize('rate', [24000, 44100, 48000, 96000])
def test_inharmonic_decay_and_phase_match_continuous_time(rate):
    # Cover hundreds of fundamental wraps with noninteger ratios and
    # analytically independent phase offsets and damping.
    held = rate//2
    model = SpectrumTimbre((
        SpectralPartial(1.125, -.7, .18, 1.25),
        SpectralPartial(2.25, .33, -.32, 3.5),
        SpectralPartial(3.4375, .27, .5, 7.),
    ), HELD)
    note = Note('modes', 47, 47+held, 69, 127, 'sine', -1.)
    actual, renderer = _render([note], Settings(rate, 2, 1), model, block=137)
    seconds = np.arange(held) / rate
    analytical = sum(
        m.amplitude*np.exp(-m.damping*seconds)
        * np.sin(TAU*(440*m.ratio*seconds + m.phase))
        for m in model.partials
    )*renderer.mix_gain/sum(abs(m.amplitude) for m in model.partials)
    assert np.max(np.abs(actual[47:,0]-analytical)) < 3e-13
    assert not actual[:47].any() and not actual[:,1].any()


@pytest.mark.parametrize('kind', ['fm', 'spectrum'])
@pytest.mark.parametrize('block', [1, 31, 207, 1024])
def test_timeline_fades_remain_partition_invariant(kind, block):
    envelope = Envelope(.003, .008, .68, .012)
    model = FMTimbre(1.25, 2., 2.7, envelope, .1, -.08) if kind == 'fm' else SpectrumTimbre((
        SpectralPartial(1.25, .8, .1, 1.), SpectralPartial(2.75, .2, -.08, 3.),
    ), envelope)
    pitch = (PitchPoint(0,-200), PitchPoint(180,220), PitchPoint(340,-90))
    exp = (ExpressionPoint(0,.4), ExpressionPoint(200,.9))
    notes = [
        Note('a', 0, 482, 60, 125, 'sine', -.6, pitch_curve=pitch, expression_curve=exp),
        Note('b', 172, 682, 66, 110, 'sine', .6, vibrato_depth=.02),
        Note('c', 500, 980, 71, 127, 'sine', .2),
    ]
    settings = Settings(24000, 2, 1, gain_mode='score', bandlimit_mode='adaptive')
    actual, run = _render(notes, settings, model, block=block)
    expected, ref = _render(notes, settings, model)
    assert np.max(np.abs(actual-expected)) < 2e-12
    assert run.mix_gain == ref.mix_gain and run.stats.stolen == 2 and run.stats.clipping == 0


@pytest.mark.parametrize('model', ['fm', 'spectrum'])
def test_cli_custom_model_and_pcm_partition_identity(tmp_path, capsys, model):
    from sonumio.audio_core.sample_instrument_cli import main

    score = tmp_path/'score.json'
    output = tmp_path/'sonumio-fm.wav'
    bank = {'envelope': asdict(HELD), 'model': model}
    if model == 'fm':
        bank.update(carrier_ratio=1.25, modulator_ratio=1.5, index=3., carrier_phase=.25)
    else:
        bank.update(partials=[{'ratio': 1.25, 'amplitude': 1., 'phase': .25, 'damping': 2.}])
    score.write_text(json.dumps({
        'format': FORMAT,
        'notes': [{'identity':'x','start':4,'stop':1701,'key':69,'instrument':'sine'}],
        'timbres': {'sine': bank},
    }))
    data, report = render_wav(parse_plan(score.read_bytes()), 17)
    assert main(['synthesize', str(score), '--output', str(output)]) == 0
    assert output.read_bytes() == data
    assert report['clipping'] == 0 and report['model_inference'] is False
    assert json.loads(capsys.readouterr().out)['sha256'] == report['sha256']


@pytest.mark.parametrize('bank', [
    {'model':'fm','carrier_ratio':1,'modulator_ratio':2,'index':8.001,'envelope':{}},
    {'model':'fm','carrier_ratio':0,'modulator_ratio':2,'index':2,'envelope':{}},
    {'model':'fm','carrier_ratio':1,'modulator_ratio':2,'index':2,'envelope':{},'feedback':1},
    {'model':'fm','carrier_ratio':1,'modulator_ratio':2,'index':True,'envelope':{}},
    {'model':'spectrum','partials':[],'envelope':{}},
    {'model':'spectrum','partials':[{'ratio':1,'amplitude':1}]*49,'envelope':{}},
    {'model':'spectrum','partials':[{'ratio':1,'amplitude':1,'phase':1.1}],'envelope':{}},
    {'model':'spectrum','partials':[{'ratio':1,'amplitude':1,'damping':-1}],'envelope':{}},
    {'model':'spectrum','partials':[{'ratio':1,'amplitude':0}],'envelope':{}},
    {'model':'unrecognized','envelope':{}},
])
def test_strict_dsp_score_rejection(bank):
    with pytest.raises(SynthesisError):
        parse_plan(json.dumps({'format':FORMAT, 'notes':[], 'timbres':{'sine':bank}}).encode())


@pytest.mark.parametrize('instrument', ['fm_keys', 'bell'])
def test_maximum_polyphony_is_finite_and_preserves_headroom(instrument):
    rate = 24000
    notes = [Note(str(i), i, rate//8, 44+i%20, 110+i%18, instrument, (i%7-3)/3) for i in range(64)]
    settings = Settings(rate, 2, 64, master_gain=.99, gain_mode='score')
    renderer = PolyphonicRenderer(notes, settings)
    signal = np.concatenate(tuple(renderer.blocks(509)))
    assert np.isfinite(signal).all() and signal.any()
    assert renderer.stats.peak_active == 64 and renderer.stats.clipping == 0
    assert renderer.stats.peak <= .99


def test_fractional_modal_work_is_bounded_and_fully_pruned_modes_are_silent():
    rate = 24000
    model = SpectrumTimbre(tuple(SpectralPartial(1.+i/96, .5) for i in range(48)), HELD)
    notes = [Note(str(i), 0, rate*12, 48+i%7, 127, 'sine') for i in range(8)]
    with pytest.raises(SynthesisError, match='work'):
        PolyphonicRenderer(notes, Settings(rate,1,64), timbres={'sine':model})

    pruned = SpectrumTimbre((SpectralPartial(64., 1.),), HELD)
    output, renderer = _render([Note('silent',0,1000,100,127,'sine')], Settings(rate,1,1), pruned)
    assert not np.any(output) and renderer.stats.clipping == 0
