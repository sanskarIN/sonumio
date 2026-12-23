"""When stateful and analytic sources overlap, their scheduling stays distinct."""
from pathlib import Path

import numpy as np

import sonumio.audio_core.polyphonic_synthesis as synth
from sonumio.audio_core.polyphonic_synthesis_io import parse_plan, render_wav


def test_all_models_dense_filter_bank_and_string_ownership(monkeypatch):
    source = synth.SubtractiveTimbre(
        'saw', 330., synth.Envelope(.001, .01, .8, .011), harmonics=8,
        bright_cutoff_hz=1800.,
        filter_envelope=synth.Envelope(.005, .012, .5, .013),
    )
    string = synth.PluckedStringTimbre(synth.Envelope(.001, .013, .9, .02))
    notes = [synth.Note('released-first', 0, 120, 50, 111, 'string', -.5)]
    notes += [
        synth.Note(f'filter-{i}', 0, 405, 35+i%18, 109, 'sub_bass', (i%7-3)/4)
        for i in range(48)
    ]
    notes += [
        synth.Note(instrument, 0, 432, 59+i*4, 96, instrument)
        for i, instrument in enumerate(('keys', 'fm_keys', 'bell'))
    ]
    notes += [synth.Note('replace-string', 160, 470, 66, 109, 'string')]
    def make():
        return synth.PolyphonicRenderer(
            notes, synth.Settings(24000, 2, 52, seed=186, steal_ms=2., gain_mode='score'),
            timbres={'sub_bass': source, 'string': string})

    batch_calls = []
    original = synth.process_filter_batch
    def record(blocks):
        batch_calls.append(len(blocks))
        return original(blocks)
    monkeypatch.setattr(synth, 'process_filter_batch', record)

    dense = make()
    voices = dense._pending
    assert all(v.string_state is None for v in voices)
    first = dense.render_block(161)
    assert voices[0].stolen_at == 160 and voices[0].stolen_end == 208
    assert voices[0].string_state is not None and voices[-1].string_state is not None
    assert voices[0].string_state is not voices[-1].string_state
    assert all(v.string_state is None for v in voices[1:-1])
    assert voices[0].filtering is None and voices[-1].filtering is None
    second = dense.render_block(47)
    assert voices[0].string_state is None and voices[-1].string_state is not None
    long = np.concatenate((first, second, *dense.blocks(503)))
    assert batch_calls and min(batch_calls) == max(batch_calls) == 48
    assert dense.stats.stolen == 1 and dense.stats.dropped == 0
    assert dense.stats.clipping == 0 and np.isfinite(long).all()
    assert all(v.string_state is None for v in voices)

    batch_calls.clear()
    scalar = make()
    short = np.concatenate(tuple(scalar.blocks(synth.MIN_BATCH_FRAMES - 1)))
    assert not batch_calls
    assert (scalar.stats.started, scalar.stats.stolen, scalar.stats.dropped) == (53, 1, 0)
    np.testing.assert_array_equal(long.view(np.uint64), short.view(np.uint64))


def test_multimodel_listening_fixture_canonical_wav():
    score = (Path(__file__).resolve().parents[1]/'examples/polyphonic_multimodel.json').read_bytes()
    row = parse_plan(score)
    assert {v.note.instrument for v in row._pending} == {'pad', 'sub_bass', 'string', 'fm_keys', 'bell'}
    a, report = render_wav(row, 139)
    b, other = render_wav(parse_plan(score), 2039)
    assert a == b
    assert report['peak'] == other['peak'] and .01 < report['peak'] <= 1.
    assert report['clipping'] == 0 and report['stolen'] == 1
