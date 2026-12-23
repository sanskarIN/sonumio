"""Analytic, state and CLI checks for the subtractive polyphonic voice."""

from dataclasses import asdict
import json
import math

import numpy as np
import pytest

from sonumio.audio_core.errors import AudioContractError
from sonumio.audio_core.polyphonic_pitch import PitchPoint
from sonumio.audio_core.polyphonic_subtractive import (
    LowpassState64, SubtractiveFilter, compile_lowpass,
)
from sonumio.audio_core.polyphonic_synthesis import (
    Envelope, Note, PolyphonicRenderer, Settings, SubtractiveTimbre, SynthesisError,
    envelope_values,
)
from sonumio.audio_core.polyphonic_synthesis_io import FORMAT, parse_plan, render_wav


HELD = Envelope(0., 0., 1., 0.)


def _render(notes, model, settings, block=1024):
    renderer = PolyphonicRenderer(notes, settings, timbres={'sine': model})
    return np.concatenate(tuple(renderer.blocks(block))), renderer


def _bilinear_response(frequencies, rate, cutoff, q):
    # Independent analog second-order low-pass with prewarped bilinear map.
    ratio = np.tan(np.pi*frequencies/rate)/math.tan(np.pi*cutoff/rate)
    return 1/(1-ratio*ratio + 1j*ratio/q)


@pytest.mark.parametrize('rate,cutoff,q', [
    (24000, 80., .60), (44100, 900., .7071067811865476),
    (48000, 3700., 2.5), (96000, 40., 4.), (96000, 40320., 4.),
])
def test_checked_lowpass_matches_bilinear_reference(rate, cutoff, q):
    c, bound = compile_lowpass(rate, cutoff, q)
    f = np.unique(np.r_[np.geomspace(1, rate*.495, 51), cutoff, 0])
    unit_delay = np.exp(-2j*np.pi*f/rate)
    transfer = (
        (c.b0+c.b1*unit_delay+c.b2*unit_delay**2)
        /(1.+c.a1*unit_delay+c.a2*unit_delay**2)
    )
    analytic = _bilinear_response(f, rate, cutoff, q)
    assert np.max(np.abs(transfer-analytic)) < 8e-10
    impulse = np.zeros(4096, dtype=np.float64)
    impulse[0] = 1.
    raw = LowpassState64(c).process(impulse)
    assert raw.dtype == np.float64 and np.isfinite(raw).all()
    assert np.sum(np.abs(raw)) <= bound
    assert bound >= 1.


def test_filter_state_reset_at_onset_and_rejects_skipping_frames():
    c, _ = compile_lowpass(24000, 1600., 1.7)
    signal = np.random.default_rng(278).standard_normal(601).astype(np.float64)
    whole = LowpassState64(c).process(signal)
    state = LowpassState64(c)
    partitioned = np.concatenate([state.process(part) for part in np.array_split(signal, 17)])
    assert np.array_equal(whole, partitioned)

    voice = SubtractiveFilter(24000, 450., 1400., 1.)
    with pytest.raises(AudioContractError, match='contiguous'):
        voice.process(signal, 1, np.zeros_like(signal))
    with pytest.raises(AudioContractError, match='envelope shape'):
        voice.process(signal, 0, np.zeros(2))
    actual = voice.process(signal, 0, np.zeros_like(signal))
    assert np.array_equal(actual, LowpassState64(voice.dark.coefficients).process(signal)*voice.inverse_bound)


@pytest.mark.parametrize('waveform', ['saw', 'square', 'triangle'])
def test_voice_actually_filters_band_limited_excitation(waveform):
    rate = 24000
    frequency = 440
    cutoff = 1150.
    q = .83
    model = SubtractiveTimbre(waveform, cutoff, HELD, q=q, harmonics=8)
    signal, renderer = _render(
        [Note('voice', 0, rate*2, 69, 127, 'sine')], model, Settings(rate,1,1),
    )
    voice = renderer._pending[0]
    spectrum = np.fft.rfft(signal[rate:,0])*(2/rate)
    for k, amplitude, _ in voice.partials:
        no_filter = -1j*amplitude*renderer.mix_gain
        transfer = _bilinear_response(np.asarray([k*frequency]),rate,cutoff,q)[0]
        expected = no_filter*transfer*voice.filtering.inverse_bound
        assert spectrum[k*frequency] == pytest.approx(expected, abs=1e-12)
    assert abs(spectrum[0]) < 1e-11
    expected_bin_count = len(voice.partials)
    assert np.count_nonzero(np.abs(spectrum) > 1e-8) == expected_bin_count


def test_dynamic_filter_envelope_is_a_continuous_convex_output_morph():
    rate = 24000
    gate = 1200
    env = Envelope(.006, .016, .28, .018)
    note = Note('morph', 0, gate, 57, 127, 'sine')
    flags = Settings(rate,1,1)
    dark = SubtractiveTimbre('saw',130.,HELD,q=1.7)
    bright = SubtractiveTimbre('saw',3000.,HELD,q=1.7)
    morph = SubtractiveTimbre('saw',130.,HELD,q=1.7,bright_cutoff_hz=3000.,filter_envelope=env)
    a, ra = _render([note],dark,flags)
    b, rb = _render([note],bright,flags)
    y, r = _render([note],morph,flags,block=19)
    attack, decay, release = env.frames(rate)
    w = envelope_values(np.arange(gate),gate,attack,decay,env.sustain,release)
    gain = r._pending[0].filtering.inverse_bound
    ref = (
        a[:,0]/ra._pending[0].filtering.inverse_bound*(1.-w)
        + b[:,0]/rb._pending[0].filtering.inverse_bound*w
    )*gain
    assert np.max(np.abs(y[:,0]-ref)) < 2e-14


@pytest.mark.parametrize('block', [1, 23, 511])
def test_subtractive_voice_partition_stealing_and_pitch_curve(block):
    rate=24000
    model=SubtractiveTimbre(
        'square', 150., Envelope(.002,.006,.7,.007),q=3.5,
        bright_cutoff_hz=8000.,filter_envelope=Envelope(.005,.014,.27,.02),key_tracking=.98,harmonics=18,
    )
    curve=(PitchPoint(0,-150),PitchPoint(124,100),PitchPoint(260,-100))
    notes=[
        Note('a',0,318,55,126,'sine',-.6,pitch_curve=curve),
        Note('b',155,526,61,102,'sine',.6,vibrato_depth=.02),
        Note('c',427,808,65,127,'sine',.2),
    ]
    flags=Settings(rate,2,1,master_gain=1.,gain_mode='score',bandlimit_mode='adaptive')
    expected,ref=_render(notes,model,flags)
    actual,renderer=_render(notes,model,flags,block=block)
    assert np.max(np.abs(expected-actual)) < 2e-12
    assert renderer.mix_gain == ref.mix_gain
    assert renderer.stats.stolen == 2 and renderer.stats.clipping == 0
    assert all(v.filtering is not None for v in renderer._pending)
    assert len({id(v.filtering.dark) for v in renderer._pending}) == len(notes)


def test_most_resonant_polyphony_preserves_headroom_and_resource_limit():
    rate=24000
    notes=[Note(str(i),i,401,52+i%12,127,'sine',-1.) for i in range(16)]
    model=SubtractiveTimbre(
        'saw',53.,Envelope(.0002,.002,.8,.01),q=4.,bright_cutoff_hz=8000.,harmonics=32,
    )
    out,renderer=_render(notes,model,Settings(rate,2,16,master_gain=1.,gain_mode='score'),block=61)
    assert np.isfinite(out).all() and out.any() and not out[:,1].any()
    assert renderer.stats.peak_active == 16 and renderer.stats.clipping == 0
    assert renderer.stats.peak <= renderer.settings.master_gain
    long_notes=[Note(str(i),0,rate*30,54,127,'sine') for i in range(64)]
    with pytest.raises(SynthesisError,match='work'):
        PolyphonicRenderer(long_notes,Settings(rate,1,64),timbres={'sine':model})


def test_installed_route_and_pcm_partition_identity(tmp_path,capsys):
    from sonumio.audio_core.sample_instrument_cli import main

    score=tmp_path/'score.json'; output=tmp_path/'bass.wav'
    model=SubtractiveTimbre(
        'saw',240.,Envelope(.003,.012,.8,.02),q=1.3,
        bright_cutoff_hz=1250.,filter_envelope=Envelope(.007,.013,.3,.01),key_tracking=.4,
    )
    payload={
        'format':FORMAT,
        'settings':{'sample_rate':24000,'polyphony':2,'gain_mode':'score'},
        'notes':[{'identity':'bass','start':10,'stop':730,'key':43,'instrument':'sub_bass'}],
        'timbres':{'sub_bass':{'model':'subtractive',**asdict(model)}},
    }
    score.write_text(json.dumps(payload))
    expected,report=render_wav(parse_plan(score.read_bytes()),23)
    assert main(['synthesize',str(score),'--output',str(output)])==0
    assert output.read_bytes()==expected
    assert json.loads(capsys.readouterr().out)['sha256']==report['sha256']


@pytest.mark.parametrize('extra', [
    {'waveform':'noise'}, {'q':.59}, {'q':4.01}, {'bright_cutoff_hz':100.},
    {'cutoff_hz':float('nan')}, {'cutoff_hz':10.}, {'harmonics':33},
    {'key_tracking':-1.}, {'filter_envelope':{'attack':-1}},
    {'filter_envelope':None}, {'filter_envelope':{'unknown':1}}, {'surprise':0},
])
def test_strict_subtractive_plan(extra):
    fields={'model':'subtractive','waveform':'saw','cutoff_hz':180.,'envelope':{}, **extra}
    score={'format':FORMAT,'notes':[],'timbres':{'sub_bass':fields}}
    with pytest.raises(SynthesisError):
        parse_plan(json.dumps(score).encode())
