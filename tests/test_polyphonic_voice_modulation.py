"""Analytic, fail-closed and sample-partition checks for per-note LFOs."""
from dataclasses import replace
import json

import numpy as np
import pytest

import sonumio.audio_core.polyphonic_synthesis as synth
from sonumio.audio_core.polyphonic_modulation import VoiceLFO, VoiceModulation
from sonumio.audio_core.polyphonic_synthesis_io import parse_plan, render_wav


@pytest.mark.parametrize('fade', [0., .044])
def test_pitch_integral_matches_independent_quadrature(fade):
    route = VoiceLFO('pitch', 6.5, .023, .27, fade)
    modulation = VoiceModulation.compile((route,), 24000)
    grid = np.array([0., .0001, .021, .044, .076, .31])
    actual = modulation.pitch_integral(grid)
    oracle = []
    for t in grid:
        x = np.linspace(0., t, 12001)
        y = route.depth*np.sin(2*np.pi*(route.frequency_hz*x+route.phase_cycles))
        if fade:
            y *= np.minimum(x/fade, 1.)
        oracle.append(np.sum((y[:-1]+y[1:])*.5)*(t/12000))
    np.testing.assert_allclose(actual, oracle, rtol=2e-6, atol=3e-10)
    assert actual[0] == 0.
    t = np.array([.02001,.043999,.044,.044001,.11234])
    h = 1e-7
    numerical = (modulation.pitch_integral(t+h)-modulation.pitch_integral(t-h))/(2*h)
    np.testing.assert_allclose(numerical, modulation.pitch_offset(t), atol=5e-8)
    assert np.max(np.abs(modulation.pitch_offset(grid))) <= route.depth


def test_gain_routes_multiply_and_never_amplify():
    a = VoiceLFO('gain', 6., .7, .25,.02)
    b = VoiceLFO('gain', 3., 1., .75,.01)
    t = np.arange(3000,dtype=np.float64)/24000
    rendered = VoiceModulation.compile((a,b),24000).gain_at(t)
    oracle = np.ones_like(t)
    for route in (a,b):
        oracle *= 1-route.depth*np.minimum(t/route.fade_in,1)*(
            .5+.5*np.sin(2*np.pi*route.frequency_hz*t+2*np.pi*route.phase_cycles))
    np.testing.assert_allclose(rendered, oracle, rtol=4e-15, atol=1e-15)
    assert rendered[0] == 1. and np.min(rendered) < .2
    assert np.all((0. <= rendered) & (rendered <= 1.))


@pytest.mark.parametrize('mode', ['adaptive','conservative'])
def test_lfos_preserve_exact_partition_through_retrigger_release_and_steal(mode):
    gain = VoiceLFO('gain', 5., .75, .4,.014)
    pitch = VoiceLFO('pitch', 7.1, .021, .31,.023)
    notes = [
        synth.Note('old string',0,401,55,110,'string',modulation=(gain,)),
        synth.Note('FM retrigger',450,1400,69,122,'fm_keys',
                   vibrato_depth=.008,modulation=(pitch,gain)),
        synth.Note('sub pulse',1200,2400,51,100,'sub_bass',modulation=(pitch,gain)),
    ]
    settings = synth.Settings(24000,2,1,bandlimit_mode=mode)
    def render(block, active=True):
        chosen = notes if active else [replace(n,modulation=()) for n in notes]
        return render_wav(synth.PolyphonicRenderer(chosen,settings),block)
    a, report = render(29)
    b, _ = render(541)
    assert a == b and a != render(541,False)[0]
    assert report['stolen'] == 2 and report['clipping'] == 0


def test_default_and_zero_depth_routes_keep_legacy_bytes():
    settings=synth.Settings(24000,2,3)
    notes=[synth.Note(name,0,321,48+i*6,110,name)
           for i,name in enumerate(('keys','fm_keys','bell','sub_bass','string'))]
    silent=(VoiceLFO('pitch',3.,0.,.9,1.),VoiceLFO('gain',4.,0.,.15,1.))
    plain=render_wav(synth.PolyphonicRenderer(notes,settings),127)[0]
    neutral=render_wav(synth.PolyphonicRenderer(
        [replace(n,modulation=silent) for n in notes],settings),509)[0]
    assert plain == neutral


@pytest.mark.parametrize('route', [
    {'target':'cutoff','frequency_hz':6.,'depth':.3},
    {'target':'pitch','frequency_hz':12.1,'depth':.01},
    {'target':'pitch','frequency_hz':6.,'depth':.041},
    {'target':'gain','frequency_hz':False,'depth':.4},
    {'target':'gain','frequency_hz':6.,'depth':.4,'phase_cycles':-1.},
    {'target':'gain','frequency_hz':6.,'depth':.4,'fade_in':11.},
    {'target':'gain','frequency_hz':6.,'depth':.4,'unknown':True},
])
def test_lfo_json_fails_closed(route):
    doc={'format':'sonumio-polyphonic-score-v1','notes':[
         {'identity':'n','start':0,'stop':400,'key':60,'modulation':[route]}]}
    with pytest.raises(synth.SynthesisError):
        parse_plan(json.dumps(doc).encode())


def test_lfo_counts_aggregate_pitch_and_string_limits(monkeypatch):
    p=VoiceLFO('pitch',6.,.025)
    g=VoiceLFO('gain',6.,.6)
    with pytest.raises(synth.SynthesisError,match='combined pitch'):
        synth.Note('two',0,500,60,modulation=(p,p))
    with pytest.raises(synth.SynthesisError,match='combined pitch'):
        synth.Note('legacy overlap',0,500,60,vibrato_depth=.025,modulation=(p,))
    with pytest.raises(synth.SynthesisError,match='at most four'):
        synth.Note('too much',0,500,60,modulation=(g,)*5)
    with pytest.raises(synth.SynthesisError,match='tuple'):
        synth.Note('ambiguous',0,500,60,modulation=np.array([1,2]))
    with pytest.raises(synth.SynthesisError,match='fixed-delay string'):
        synth.PolyphonicRenderer([synth.Note('string',0,500,55,instrument='string',modulation=(p,))])
    plain=synth.Note('baseline',0,100,60,instrument='sine')
    monkeypatch.setattr(synth,'MAX_WORK',5000)
    synth.PolyphonicRenderer([plain],synth.Settings(24000))
    with pytest.raises(synth.SynthesisError,match='work exceeds'):
        synth.PolyphonicRenderer([replace(plain,modulation=(g,))],synth.Settings(24000))


def test_example_routes_compile_with_actual_schema():
    from pathlib import Path
    file=Path(__file__).resolve().parents[1]/'examples/polyphonic_voice_modulation.json'
    result=parse_plan(file.read_bytes())
    assert len(result._pending)==3
    assert all(voice.modulation is not None for voice in result._pending)
