"""Exact parity and fallback checks for dense subtractive stage batching."""

import numpy as np
import pytest

import sonumio.audio_core.polyphonic_synthesis as synthesis
from sonumio.audio_core.errors import AudioContractError
from sonumio.audio_core.polyphonic_pitch import PitchPoint
from sonumio.audio_core.polyphonic_subtractive import (
    MAX_BATCH_FRAMES, SubtractiveFilter, process_filter_batch,
)
from sonumio.audio_core.polyphonic_synthesis import (
    Envelope, Note, PolyphonicRenderer, Settings, SubtractiveTimbre,
)
from sonumio.audio_core.polyphonic_synthesis_io import render_wav


def _make_pair(i):
    rate = 24000 if i % 2 == 0 else 96000
    cutoff = 40. + i*23
    bright = 3800. + i*19 if i % 3 else None
    spec = (rate, cutoff, bright, .60 + .10*(i % 33))
    return SubtractiveFilter(*spec), SubtractiveFilter(*spec)


def test_stage_batch_is_bitwise_scalar_in_each_state_and_sample():
    rng = np.random.default_rng(810)
    pairs = [_make_pair(i) for i in range(34)]
    offset = 0
    for frames in (1, 7, 257, 64, 431):
        blocks = []
        expected = []
        for fast, scalar in pairs:
            x = rng.uniform(-1., 1., size=frames)
            morph = rng.uniform(0., 1., size=frames) if scalar.bright else None
            blocks.append((fast, x, offset, morph))
            expected.append(scalar.process(x, offset, morph))
        actual = process_filter_batch(blocks)
        assert actual is not None
        assert [x.tobytes() for x in actual] == [x.tobytes() for x in expected]
        offset += frames
        for fast, scalar in pairs:
            assert fast._next == scalar._next == offset
            for a, b in ((fast.dark, scalar.dark), (fast.bright, scalar.bright)):
                if a is not None:
                    assert (a.delay1.hex(), a.delay2.hex()) == (b.delay1.hex(), b.delay2.hex())


def test_batch_allocation_refusal_keeps_scalar_fallback_state(monkeypatch):
    import sonumio.audio_core.polyphonic_subtractive as filter_module

    pair = _make_pair(1)
    x = np.linspace(-.5, .5, 73)
    morph = np.linspace(0., 1., 73)
    expected = pair[1].process(x, 0, morph)
    old_empty = filter_module.np.empty
    def refuse_matrix(size, *args, **kwargs):
        if size == (73, 2):
            raise MemoryError('scratch refusal')
        return old_empty(size, *args, **kwargs)
    monkeypatch.setattr(filter_module.np, 'empty', refuse_matrix)
    assert process_filter_batch([(pair[0], x, 0, morph)]) is None
    assert pair[0]._next == 0 and pair[0].dark.delay1 == pair[0].bright.delay1 == 0.
    assert pair[0].process(x, 0, morph).tobytes() == expected.tobytes()


def test_invalid_batch_does_not_partially_advance_other_voices():
    a,b = _make_pair(1)
    x = np.linspace(-.5, .5, 77)
    morph = np.linspace(0., 1., 77)
    with pytest.raises(AudioContractError, match='contiguous'):
        process_filter_batch([(a,x,0,morph),(b,x,1,morph)])
    with pytest.raises(AudioContractError, match='Duplicate'):
        process_filter_batch([(a,x,0,morph),(a,x,0,morph)])
    assert a._next == b._next == 0
    assert a.dark.delay1 == b.dark.delay1 == 0.
    assert process_filter_batch([(a,np.zeros(MAX_BATCH_FRAMES+1),0,None)]) is None
    assert a._next == 0


def _dense_setup():
    model = SubtractiveTimbre(
        'square', 170., Envelope(.001,.011,.64,.007), q=2.1,
        bright_cutoff_hz=4300., filter_envelope=Envelope(.003,.014,.2,.01),
        key_tracking=.52, harmonics=12,
    )
    curve = (PitchPoint(0,0),PitchPoint(145,-190),PitchPoint(330,210))
    notes = [
        Note(
            f'initial-{i}', i%3, 674+i%7, 44+i%19, 99+i%29,
            'sine' if i != 5 else 'fm_keys', (i%7-3)/3, pitch_curve=curve,
        )
        for i in range(50)
    ] + [
        Note(f'steal-{i}',333+i,831+i,64+i,120,'sine',.2)
        for i in range(3)
    ]
    flags = Settings(24000,2,50,gain_mode='score',bandlimit_mode='adaptive')
    return notes, flags, {'sine':model}


def test_renderer_mixed_batch_steals_and_exact_pcm_partitions(monkeypatch):
    notes, settings, bank = _dense_setup()
    calls = []
    process = synthesis.process_filter_batch
    def capture(blocks):
        calls.append((len(blocks),len(blocks[0][1])))
        return process(blocks)
    monkeypatch.setattr(synthesis,'process_filter_batch',capture)
    def render(block):
        p = PolyphonicRenderer(notes,settings,timbres=bank)
        data, report = render_wav(p,block)
        assert report['peak_active'] == settings.polyphony
        assert report['stolen'] == 3 and report['clipping'] == 0
        return data
    batched = render(1024)
    assert calls and max(frames for _,frames in calls) <= MAX_BATCH_FRAMES
    assert max(voices for voices,_ in calls) > 49  # includes live stealing tails
    calls.clear()
    small_blocks = render(43)
    assert not calls
    assert small_blocks == batched
    monkeypatch.setattr(synthesis,'process_filter_batch',lambda _: None)
    assert render(1024) == batched
