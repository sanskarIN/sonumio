"""Programmatic ADSHR on isolated additive voices; no JSON or MIDI routing."""
import json

import numpy as np
import pytest

import sonumio.audio_core.polyphonic_synthesis as synth
from sonumio.audio_core.polyphonic_modulation import VoiceLFO
from sonumio.audio_core.polyphonic_stage_envelope import EnvelopeSpec, ScheduledEnvelope
from sonumio.audio_core.polyphonic_synthesis_io import parse_plan, render_wav


def test_default_additive_legacy_phase_remains_bitwise_exact():
    settings = synth.Settings(24000, 1, 1, master_gain=1.)
    sine = synth.Timbre((1.,), 0., 0., 0., synth.Envelope(0., 0., 1., 0.))
    key = synth.Note("original", 0, 333, 69, 127, "sine")
    frames = np.arange(333, dtype=np.float64)
    expected = np.sin(synth.TAU*np.remainder(440.*(frames/24000), 1.))*.5
    for change in ({}, {"voice_envelopes": {}}, {"voice_envelopes": None}):
        r = synth.PolyphonicRenderer([key], settings, timbres={"sine":sine}, **change)
        got = np.concatenate(tuple(r.blocks(47)))[:,0]
        np.testing.assert_array_equal(got.view(np.uint64), expected.view(np.uint64))
        assert r._pending[0].staged_state is None and r._pending[0].staged_shape is None


def test_additive_staged_release_geometry_and_continuous_phase():
    rate = 24000
    sine = synth.Timbre((1.,), 0., 0., 0., synth.Envelope(0., 0., 1., .5))
    key = synth.Note("test offset", 7, 25, 69, 127, "sine")
    spec = EnvelopeSpec(attack=4/rate, hold=2/rate, decay=9/rate,
                        sustain=.6, release=5/rate, decay_curve="smooth",
                        release_curve="linear")
    settings = synth.Settings(rate, 1, 1, master_gain=1.)
    r = synth.PolyphonicRenderer([key], settings, timbres={"sine": sine},
                                  voice_envelopes={key.identity: spec})
    assert r.frames == 30 and r._pending[0].release == 5
    expected_envelope = ScheduledEnvelope(spec.compile(rate), 18).render(0, 23)
    n = np.arange(23, dtype=np.float64)
    expected = np.sin(synth.TAU*np.remainder(440.*(n/rate),1.))
    expected *= expected_envelope
    expected *= .5
    got = np.concatenate(tuple(r.blocks(5)))[:,0]
    np.testing.assert_array_equal(got[:7], np.zeros(7))
    np.testing.assert_array_equal(got[7:].view(np.uint64), expected.view(np.uint64))
    assert expected_envelope[18] == .6
    assert r._pending[0].staged_state is None and r.stats.clipping == 0


def test_same_key_voice_ownership_and_release_steals_preserve_partitions():
    settings = synth.Settings(24000, 2, 1, steal_ms=1., gain_mode="score")
    stages = EnvelopeSpec(attack=.001, hold=.001, decay=.003,
                          sustain=.6, release=.004, release_curve="smooth")
    gain = VoiceLFO("gain", 5., .6, .25, .001)
    pitch = VoiceLFO("pitch", 8., .015, .1, .002)
    notes = [
        synth.Note("old note",0,68,60,112,"keys",modulation=(gain,)),
        synth.Note("restrike",80,152,60,115,"keys",modulation=(gain,pitch)),
        synth.Note("dropped",90,120,60,127,"keys",modulation=(gain,)),
    ]
    envelopes = {note.identity: stages for note in notes}
    def make():
        return synth.PolyphonicRenderer(notes, settings, voice_envelopes=envelopes)
    observed = make()
    older, newer, dropped = observed._pending
    assert all(v.staged_state is None for v in observed._pending)
    a = observed.render_block(81)
    assert older.stolen_at == 80 and older.stolen_end == 104
    assert older.staged_state.position == 81 and newer.staged_state.position == 1
    assert older.staged_state is not newer.staged_state
    b = observed.render_block(23)
    assert older.staged_state is None and newer.staged_state is not None
    assert dropped.staged_state is None
    c = np.concatenate((a,b,*observed.blocks(511)))
    d = np.concatenate(tuple(make().blocks(7)))
    np.testing.assert_array_equal(c.view(np.uint64), d.view(np.uint64))
    assert np.isfinite(c).all() and observed.stats.clipping == 0
    assert (observed.stats.started, observed.stats.stolen, observed.stats.dropped) == (2,1,1)
    assert all(v.staged_state is None for v in observed._pending)
    assert render_wav(make(),19)[0] == render_wav(make(),417)[0]


@pytest.mark.parametrize("name", ("fm_keys","bell","sub_bass","string"))
def test_stateful_or_spectral_paths_are_not_silently_enabled(name):
    with pytest.raises(synth.SynthesisError,match="additive voices only"):
        synth.PolyphonicRenderer([synth.Note("n",0,20,60,instrument=name)],
                                 voice_envelopes={"n":EnvelopeSpec()})


def test_validation_identity_budget_and_no_json_route(monkeypatch):
    note = synth.Note("original",0,180,60,instrument="sine")
    settings = synth.Settings(24000)
    for bad in ([], {"typo":EnvelopeSpec()}, {"original":{}}, {True:EnvelopeSpec()}):
        with pytest.raises(synth.SynthesisError,match="voice_envelopes"):
            synth.PolyphonicRenderer([note],settings,voice_envelopes=bad)
    monkeypatch.setattr(synth,'MAX_WORK',5000)
    synth.PolyphonicRenderer([note],settings)
    with pytest.raises(synth.SynthesisError,match="work exceeds"):
        synth.PolyphonicRenderer([note],settings,voice_envelopes={note.identity:EnvelopeSpec()})
    doc = {"format":"sonumio-polyphonic-score-v1",
           "notes":[{"identity":"n","start":0,"stop":50,"key":60}],
           "voice_envelopes":{"n":{"sustain":.5}}}
    with pytest.raises(synth.SynthesisError,match='unexpected'):
        parse_plan(json.dumps(doc).encode())
