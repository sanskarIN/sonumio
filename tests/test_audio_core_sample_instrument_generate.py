"""Independent spectral, envelope, and playable bank tests for source generation."""
from dataclasses import replace
import math
import numpy as np
import pytest

from sonumio.audio_core.sample_instrument_periodic import (
    HarmonicPartial, PeriodSearch, PeriodicTimbre, choose_period, note_frequency,
    render_periodic_source,
)
from sonumio.audio_core.sample_instrument_transient import (
    NoiseBurst, ResonantPartial, TransientTimbre, render_transient_source,
)
from sonumio.audio_core.sample_instrument_generate import (
    GeneratedCapture, GeneratedProgramPlan, generate_program, inspect_generated_program, parse_generation_plan,
)
from sonumio.audio_core.sample_instrument_bundle import create_instrument_bundle, verify_instrument_bundle
from sonumio.audio_core.sample_instrument_model import InstrumentNote, InstrumentPart, InstrumentScore
from sonumio.audio_core.sample_sequence import SequenceError, TempoMap, TempoPoint


@pytest.mark.parametrize('key', [24, 36, 48, 60, 69, 84, 96])
def test_shortest_period_matches_exhaustive_oracle(key):
    rate = 8000
    search = PeriodSearch(32, 8192, 1.)
    hz = note_frequency(key)
    actual = choose_period(hz, rate, search)
    for n in range(search.minimum_frames, actual.frames):
        exact = hz*n/rate
        for k in {max(1, math.floor(exact)), max(1, math.ceil(exact))}:
            if k/n < .5:
                assert abs(1200*math.log2(hz/(k*rate/n))) > search.tolerance_cents
    assert abs(actual.tuning_cents) <= search.tolerance_cents
    assert actual.realized_hz == actual.cycles*rate/actual.frames


def test_impossible_period_rejected():
    with pytest.raises(SequenceError):
        choose_period(440., 8000, PeriodSearch(2, 2, .001))


def test_harmonic_spectrum_and_phase_oracle():
    timbre = PeriodicTimbre((HarmonicPartial(1, .5, .7), HarmonicPartial(3, .2, .5)),
                            attack_frames=7, decay_frames=11, gain=.8)
    result = render_periodic_source(timbre, 8000, 69, 127)
    n, k = result.geometry.frames, result.geometry.cycles
    waveform = result.audio.samples[0, result.loop.start:]
    expected = .8*(.35*np.sin(2*np.pi*np.arange(n)*k/n)+.1*np.sin(2*np.pi*np.arange(n)*3*k/n))
    np.testing.assert_allclose(waveform, expected, atol=2e-8)
    spectrum = np.abs(np.fft.rfft(waveform))*2/n
    assert spectrum[k] == pytest.approx(.28, abs=1e-8)
    assert spectrum[3*k] == pytest.approx(.08, abs=1e-8)
    assert np.max(np.delete(spectrum, [k, 3*k])) < 1e-7


def test_velocity_and_stereo_phase():
    tone = PeriodicTimbre((HarmonicPartial(1, .8, velocity_exponent=2, stereo_phase_cycles=.25),),channels=2,gain=1)
    loud = render_periodic_source(tone, 8000, 69, 127)
    quiet = render_periodic_source(tone, 8000, 69, 63)
    np.testing.assert_allclose(quiet.audio.samples, loud.audio.samples*(63/127)**2, atol=3e-8)
    assert loud.audio.samples[0, 0] == 0
    assert loud.audio.samples[1, 0] == pytest.approx(.8)


def test_bandlimit_and_peak_normalization():
    tone = PeriodicTimbre((HarmonicPartial(1, .8), HarmonicPartial(8, .8)), gain=.5, peak_target=.4)
    output = render_periodic_source(tone, 8000, 69, 127, maximum_harmonic_hz=1000)
    assert output.included_harmonics == (1,)
    assert output.omitted_harmonics == (8,)
    assert np.max(np.abs(output.audio.samples)) == pytest.approx(.2)


@pytest.mark.parametrize('rise', [0, 3, 20])
def test_transient_envelope_scalar_oracle(rise):
    timbre = TransientTimbre(81, (ResonantPartial(1.1, .7, 19, rise, phase_cycles=.1),), gain=.5,end_fade_frames=0)
    output = render_transient_source(timbre, 8000, 60, 127)
    expected = [(.35*min(1., i/rise) if rise else .35)*math.exp(-max(0,i-rise)/19)*math.sin(2*math.pi*(i*note_frequency(60)*1.1/8000+.1)) for i in range(81)]
    np.testing.assert_allclose(output.audio.samples[0], expected, atol=2e-8)


@pytest.mark.parametrize('stereo', ['linked', 'independent'])
def test_seeded_noise_and_filter_scalar_oracle(stereo):
    burst = NoiseBurst(123, 41, .5, 20, rise_frames=4, lowpass_hz=1300, highpass_hz=100, stereo=stereo)
    timbre = TransientTimbre(50, (), burst, channels=2, gain=1, end_fade_frames=0)
    first = render_transient_source(timbre, 8000, 60, 127).audio.samples
    second = render_transient_source(timbre, 8000, 60, 127).audio.samples
    np.testing.assert_array_equal(first, second)
    rng = np.random.Generator(np.random.PCG64(123))
    raw = (2*rng.random((41, 1 if stereo=='linked' else 2))-1).T
    for channel in range(raw.shape[0]):
        lo = hi = 0.
        expected = []
        for i, x in enumerate(raw[channel]):
            hi += (1-math.exp(-2*math.pi*100/8000))*(x-hi)
            lo += (1-math.exp(-2*math.pi*1300/8000))*(x-hi-lo)
            expected.append(lo*.5*min(1,i/4)*math.exp(-max(0,i-4)/20))
        np.testing.assert_allclose(first[channel,:41],expected,atol=2e-8)
    assert np.all(first[:,41:] == 0)
    assert np.array_equal(first[0],first[1]) == (stereo=='linked')


def test_transient_end_fade_and_omission():
    tone = TransientTimbre(32, (ResonantPartial(1, .8, 20), ResonantPartial(40, .5, 20)), end_fade_frames=5)
    out = render_transient_source(tone, 8000, 69, 127)
    assert out.included_partials == (0,)
    assert out.omitted_partials == (1,)
    assert out.audio.samples[0,-1] == 0
    assert out.audio.samples[0, -2] != 0


def plan():
    tone = PeriodicTimbre((HarmonicPartial(1,.5), HarmonicPartial(4,.2), HarmonicPartial(24,.1)))
    hit = TransientTimbre(120,(ResonantPartial(1,.7,40),), end_fade_frames=8)
    return GeneratedProgramPlan('generated', (GeneratedCapture('tone',60,100,tone), GeneratedCapture('hit',72,100,hit)),
                                source_rate=8000,target_rate=8000,key_low=55,key_high=77)


def test_generation_round_trip_and_preflight():
    original = plan()
    assert parse_generation_plan(original.encode()) == original
    geometry = inspect_generated_program(original)
    result = generate_program(original)
    assert result.geometries == geometry
    for row in geometry:
        assert result.sources[row.name].frames == row.frames
        assert row.maximum_ratio <= 8
    assert result.summary()['pcm_bytes'] == sum(audio.samples.nbytes for audio in result.sources.values())


def test_generated_bank_is_playable_and_archive_replays():
    result = generate_program(plan())
    score = InstrumentScore(TempoMap(4000,(TempoPoint(0,120000),)), 400,
                            (InstrumentPart('main','generated'),),
                            (InstrumentNote('first','main',0,200,60,100),InstrumentNote('second','main',200,400,72,100)))
    project = result.project(score, channels=1, master_gain=.5)
    bundle = verify_instrument_bundle(create_instrument_bundle(project, result.sources))
    first = bundle.prepare().render(block_frames=17).audio.samples
    second = bundle.prepare().render(block_frames=73).audio.samples
    np.testing.assert_array_equal(first, second)
    assert np.max(np.abs(first[:,:200])) > .05
    assert np.max(np.abs(first[:,200:])) > .05


def test_generation_limits_and_malformed_json():
    original = plan()
    with pytest.raises(SequenceError):
        parse_generation_plan(original.encode().replace(b'"format":',b'"unknown":'))
    with pytest.raises(SequenceError):
        inspect_generated_program(replace(original, source_rate=192000))
    with pytest.raises(SequenceError):
        GeneratedProgramPlan('x',(original.captures[0],original.captures[0]))
