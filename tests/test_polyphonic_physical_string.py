"""Stateful string timeline and its independent physical-response checks."""
from dataclasses import replace
import json

import numpy as np
import pytest

from sonumio.audio_core.plucked_string import PluckNote, render_string_voice
from sonumio.audio_core.polyphonic_expression import ExpressionPoint
from sonumio.audio_core.polyphonic_pitch import PitchPoint
from sonumio.audio_core.polyphonic_synthesis import (
    RATES, Envelope, Note, PluckedStringTimbre, PolyphonicRenderer,
    Settings, SynthesisError, note_frequency,
)
from sonumio.audio_core.polyphonic_synthesis_io import parse_plan, render_wav


@pytest.mark.parametrize("rate", RATES)
def test_string_matches_standalone_loop_and_physical_fundamental(rate):
    settings = Settings(rate, 1, 1, master_gain=1., seed=841)
    timbre = PluckedStringTimbre(Envelope(0., 0., 1., 0.),
                               damping=.985, excitation_smoothing=3)
    frames = rate//2
    note = Note("string", 0, frames, 69, velocity=127, instrument="string")
    renderer = PolyphonicRenderer([note], settings, timbres={"string": timbre})
    voice = renderer._pending[0]
    reference, approximate_hz, delay = render_string_voice(
        PluckNote(0, frames, 69, seed=voice.string_seed), rate,
        timbre._feedback_controls())
    output = np.concatenate(tuple(renderer.blocks(127)))[:, 0]
    np.testing.assert_array_equal(output, .5*reference)
    assert np.isfinite(output).all()
    assert abs(approximate_hz/note_frequency(69)-1) < .012
    # The point after one round trip depends on previous displacement, not
    # an independent clock-phase oscillator or a pre-rendered partial bank.
    expected = timbre.damping * (
        timbre.brightness*reference[0] + (1-timbre.brightness)*reference[0]*.5)
    assert reference[delay] == expected
    rms_early = np.sqrt(np.mean(output[:rate//50]**2))
    rms_late = np.sqrt(np.mean(output[-rate//50:]**2))
    assert 0 < rms_late < .12*rms_early
    # Feedback reinforces periodicity around the actual delay length.
    mid = output[4*delay:14*delay]
    assert np.corrcoef(mid[:-delay], mid[delay:])[0, 1] > .92
    assert voice.string_state is None


def test_timeline_note_off_steal_drop_and_ring_reclamation():
    settings = Settings(24000, 2, 1, gain_mode="score", steal_ms=2., seed=42)
    timbre = PluckedStringTimbre(Envelope(0., 0., 1., .01))
    notes = [
        Note("old", 5, 145, 50, 127, "string", -1.,
             expression_curve=(ExpressionPoint(0, 1.), ExpressionPoint(120, .4))),
        Note("new", 160, 300, 55, 127, "string", 1.),
        Note("dropped", 170, 250, 65, 127, "string"),
        Note("legacy", 350, 550, 69, 100, "sine"),
    ]
    def fresh():
        return PolyphonicRenderer(notes, settings, timbres={"string": timbre})
    observer = fresh()
    assert all(v.string_state is None for v in observer._pending)
    observer.render_block(40)
    voices = observer._pending
    assert voices[0].string_state is not None
    assert voices[1].string_state is None
    observer.render_block(168)
    assert voices[0].string_state is None and voices[1].string_state is not None
    assert voices[2].string_state is None
    while observer.position < observer.frames:
        observer.render_block(91)
    assert all(v.string_state is None for v in voices)
    assert (observer.stats.started, observer.stats.stolen, observer.stats.dropped) == (3, 2, 1)
    a, report = render_wav(fresh(), 1)
    b, _ = render_wav(fresh(), 509)
    assert a == b and report["clipping"] == 0
    assert a != render_wav(PolyphonicRenderer(
        notes, replace(settings, seed=43), timbres={"string": timbre}), 509)[0]


@pytest.mark.parametrize("motion", [
    {"vibrato_depth": .01},
    {"pitch_curve": (PitchPoint(0, 0.), PitchPoint(240, 50.))},
])
def test_string_rejects_dynamic_pitch_but_supports_static_bend(motion):
    base = Note("signed-bend", 0, 2000, 69, instrument="string", bend_cents=100.)
    renderer = PolyphonicRenderer([base], Settings(48000, concert_a=442.))
    voice = renderer._pending[0]
    assert voice.frequency == note_frequency(69, 100., 442.)
    assert voice.string_delay == round(48000/voice.frequency - .26)
    with pytest.raises(SynthesisError, match="does not support dynamic pitch"):
        PolyphonicRenderer([replace(base, **motion)], Settings(48000))


def test_string_json_contract_and_delay_bound():
    timbre = {"model": "plucked_string", "envelope": {"release": 0.},
              "damping": .94, "pluck_position": .33}
    doc = {"format": "sonumio-polyphonic-score-v1", "timbres": {"string": timbre},
           "notes": [{"identity": "json", "start": 0, "stop": 200,
                      "key": 60, "instrument": "string"}]}
    def parse():
        return parse_plan(json.dumps(doc).encode())
    assert render_wav(parse())[1]["clipping"] == 0
    timbre["unknown"] = True
    with pytest.raises(SynthesisError, match="unexpected or missing"):
        parse()
    del timbre["unknown"]
    timbre["damping"] = 1.
    with pytest.raises(SynthesisError, match="string damping"):
        parse()
    with pytest.raises(SynthesisError, match="stable feedback loop range"):
        PolyphonicRenderer(
            [Note("too-short", 0, 100, 120, instrument="string")],
            Settings(24000, concert_a=480.))


def test_initialization_is_charged_to_budget(monkeypatch):
    import sonumio.audio_core.polyphonic_synthesis as synth
    timbre = PluckedStringTimbre(Envelope(0., 0., 1., 0.))
    note = Note("budget", 0, 1, 24, instrument="string")
    monkeypatch.setattr(synth, "MAX_WORK", 32)
    with pytest.raises(SynthesisError, match="work exceeds"):
        PolyphonicRenderer([note], Settings(24000), timbres={"string": timbre})
