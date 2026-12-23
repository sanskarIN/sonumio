"""Dynamic FM checks, including an independent direct PM/Fourier oracle."""
from dataclasses import replace
import math

import numpy as np
import pytest

from sonumio.audio_core.polyphonic_fm_envelope import FMEnvelope, normalized_weight_rows
from sonumio.audio_core.polyphonic_stage_envelope import EnvelopeSpec
from sonumio.audio_core.polyphonic_synthesis import (
    Envelope, FMTimbre, Note, PolyphonicRenderer, Settings, SynthesisError,
    note_frequency,
)


RATE = 24000
SHAPE = EnvelopeSpec(.02, .01, .02, .35, .025, "smooth", "smooth", "smooth")
MODEL = FMTimbre(32/16, 11/16, 7.25, Envelope(0., 0., 1., .031),
                carrier_phase=.13, modulator_phase=-.27, velocity_index=.75)
FM = replace(MODEL, operator_envelope=FMEnvelope(SHAPE, .1))


def render(notes, model, *, block=257, mode="conservative", polyphony=1):
    engine = PolyphonicRenderer(
        notes, Settings(RATE, 1, polyphony, gain_mode="score", bandlimit_mode=mode),
        timbres={"fm_keys": model})
    return np.concatenate(tuple(engine.blocks(block))), engine


def smooth(u):
    u = np.clip(u, 0., 1.)
    return u*u*(3.-2.*u)


def oracle_index(ages, gate, velocity):
    """Ramps independently in integer frames at 24 kHz."""
    def held(n):
        return np.where(n < 480, smooth(n/480.),
                        1.-.65*smooth((n-720)/480.))
    level = np.where(ages < gate, held(ages), held(gate)*(1.-smooth((ages-gate)/600.)))
    return MODEL.index*(1.-MODEL.velocity_index*(1.-velocity/127.))*(.1+.9*level)


def test_index_attack_hold_decay_and_key_up_against_independent_pm_oracle():
    # Low carrier: even the highest modeled band is below the taper knee.
    gate = 1558
    note = Note("swelling", 0, gate, 33, 101, "fm_keys")
    wav, engine = render([note], FM)
    ages = np.array([0, 1, 240, 479, 480, 600, 719, 720, 960,
                     1199, 1200, gate-1, gate, gate+1, gate+299, gate+600])
    index = oracle_index(ages, gate, note.velocity)
    cycles = note_frequency(note.key)*ages/RATE
    phase = 2*np.pi*np.arange(4096)/4096
    # Direct quadrature observes signed coefficient normalization without
    # consulting the production table or sample envelope kernel.
    spectrum = np.fft.fft(np.exp(1j*index[:, None]*np.sin(phase)), axis=1)/len(phase)
    norm = np.maximum(1., np.sum(np.abs(spectrum[:, np.arange(-24, 25)]), axis=1))
    reference = np.sin(2*np.pi*(MODEL.carrier_ratio*cycles + MODEL.carrier_phase)
                       + index*np.sin(2*np.pi*(MODEL.modulator_ratio*cycles + MODEL.modulator_phase)))
    gain = (note.velocity/127.)**1.25*engine.mix_gain
    reference *= gain*(1.-smooth((ages-gate)/744.))/norm
    assert np.max(np.abs(wav[ages, 0]-reference)) < 6e-4
    assert engine.frames == gate+744
    assert engine.stats.clipping == 0


@pytest.mark.parametrize("mode", ["adaptive", "conservative"])
def test_block_size_boundaries_with_voice_stealing_and_repeated_key(mode):
    notes = [
        Note("held-then-stolen", 0, 555, 81, 127, "fm_keys"),
        Note("repeat", 384, 874, 81, 100, "fm_keys"),
        Note("short-attack-release", 911, 977, 78, 127, "fm_keys"),
    ]
    wav, reference = render(notes, FM, block=4096, mode=mode)
    for block in (97, 128, 384, 555):
        actual, candidate = render(notes, FM, block=block, mode=mode)
        assert actual.tobytes() == wav.tobytes()
        assert vars_snapshot(candidate) == vars_snapshot(reference)
    assert reference.stats.stolen >= 1
    assert reference.stats.clipping == 0
    assert np.all(np.isfinite(wav))
    assert np.max(np.abs(wav)) <= .9 + 1e-7


def vars_snapshot(engine):
    stats = engine.stats
    return stats.started, stats.stolen, stats.dropped, stats.peak_active, stats.clipping


@pytest.mark.parametrize("raw_index", [0., 6.1])
def test_disabled_route_preserves_fixed_fm_bytes(raw_index):
    notes = [Note("legacy", 17, 317, 66, 118, "fm_keys")]
    old = replace(MODEL, index=raw_index)
    transparent = replace(old, operator_envelope=FMEnvelope(SHAPE, 1.))
    assert render(notes, old)[0].tobytes() == render(notes, transparent)[0].tobytes()
    if raw_index == 0.:
        assert render(notes, old)[0].tobytes() == render(
            notes, replace(old, operator_envelope=FM.operator_envelope))[0].tobytes()


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1e-6, 1.01, True])
def test_bad_index_floor_fails_closed(value):
    with pytest.raises(ValueError, match="floor"):
        FMEnvelope(SHAPE, value)


def test_discontinuous_or_unsupported_envelopes_fail_closed_before_render():
    with pytest.raises(ValueError, match="10 ms"):
        FMEnvelope(replace(SHAPE, attack=0.))
    with pytest.raises(ValueError, match="smooth"):
        FMEnvelope(replace(SHAPE, decay_curve="linear"))
    with pytest.raises(SynthesisError, match="FMEnvelope"):
        replace(FM, operator_envelope=SHAPE)
    near_end = Note("long-gate", 0, 120*RATE-2*RATE, 48, 127, "fm_keys")
    longer = replace(FM, operator_envelope=FMEnvelope(replace(SHAPE, release=3.)))
    with pytest.raises(SynthesisError, match="FM operator envelope"):
        PolyphonicRenderer([near_end], Settings(RATE, 1, 1), timbres={"fm_keys": longer})


def test_normalized_table_headroom_between_grid_points():
    rows = normalized_weight_rows()
    assert len(rows) == 2049 and all(len(row) == 25 for row in rows)
    assert rows[0] == (1.,) + (0.,)*24
    for a, b in zip(rows, rows[1:]):
        for weight in (0., .33, .75, 1.):
            row = tuple((1.-weight)*x+weight*y for x, y in zip(a, b))
            assert math.fsum([abs(row[0]), *[2.*abs(value) for value in row[1:]]]) <= 1.+1e-14
