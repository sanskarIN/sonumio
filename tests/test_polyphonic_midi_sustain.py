"""Original Standard MIDI File fixtures for the procedural CC64 adapter."""
import json
import struct
import wave

import numpy as np
import pytest

from sonumio.audio_core.polyphonic_midi import renderable_midi
from sonumio.audio_core.polyphonic_synthesis import Note, PolyphonicRenderer, Settings, SynthesisError
from sonumio.audio_core.polyphonic_synthesis_io import render_wav


def _vlq(value):
    result = [value & 0x7f]
    value >>= 7
    while value:
        result.append(0x80 | (value & 0x7f))
        value >>= 7
    return bytes(reversed(result))


def score(*tracks, ppq=500):
    chunks = []
    for track in tracks:
        previous = 0
        payload = bytearray()
        for tick, message in track:
            payload.extend(_vlq(tick-previous))
            payload.extend(bytes.fromhex(message))
            previous = tick
        payload.extend(bytes.fromhex('00ff2f00'))
        chunks.append(b'MTrk'+len(payload).to_bytes(4, 'big')+payload)
    return b'MThd\x00\x00\x00\x06'+struct.pack('>HHH', len(tracks)>1, len(tracks), ppq)+b''.join(chunks)


# The final two CC values use running status; velocity-zero Note On is
# note-off. A second physical strike of key 60 is possible while the first
# sound is sustained. Channel 1 should end independently of channel 0.
SUSTAIN_SCORE = score((
    (0, '903c70'), (2, '913e61'), (8, 'b04040'),
    (12, '903c00'), (13, '813e00'), (15, '903c45'),
    (20, '803c00'), (21, 'b0407f'), (32, '403f'),
))


def _notes(renderer):
    return [(v.note.identity, v.note.key, v.note.start, v.note.stop) for v in renderer._pending]


def test_channel_isolation_retrigger_velocity_zero_running_status_and_reference():
    settings = Settings(24000, 1, 3)
    renderer, _ = renderable_midi(SUSTAIN_SCORE, settings, 'sine')
    assert _notes(renderer) == [
        ('midi-0', 60, 0, 768), ('midi-1', 62, 48, 312), ('midi-2', 60, 360, 768)]
    reference = PolyphonicRenderer([
        Note('midi-0', 0, 768, 60, 112, 'sine'),
        Note('midi-1', 48, 312, 62, 97, 'sine'),
        Note('midi-2', 360, 768, 60, 69, 'sine'),
    ], settings)
    a = np.concatenate(tuple(renderer.blocks(19)))
    b = np.concatenate(tuple(reference.blocks(937)))
    np.testing.assert_array_equal(a.view(np.uint64), b.view(np.uint64))


@pytest.mark.parametrize(('first', 'second', 'stop'), [
    ('b0407f', '803c00', 20),
    ('803c00', 'b0407f', 10),
])
def test_same_tick_order_within_track(first, second, stop):
    data = score(((0, '903c64'), (10, first), (10, second), (20, 'b04000')))
    renderer, _ = renderable_midi(data, Settings(24000), 'sine')
    assert _notes(renderer)[0][-1] == 24*stop


@pytest.mark.parametrize('controller_track_first', [True, False])
def test_format1_cross_track_same_tick_order_and_tempo(controller_track_first):
    notes = ((0, '903c64'), (10, '803c00'))
    controls = ((10, 'b0407f'), (15, 'ff510303d090'), (20, 'b04000'))
    tracks = (controls, notes) if controller_track_first else (notes, controls)
    renderer, _ = renderable_midi(score(*tracks), Settings(24000), 'sine')
    assert _notes(renderer)[0][-1] == (420 if controller_track_first else 240)


def test_same_tick_pedal_release_then_press_does_not_recapture():
    data = score(((0, '903c64'), (1, 'b0407f'), (5, '803c00'),
                  (10, 'b04000'), (10, '407f'), (20, '4000')))
    renderer, _ = renderable_midi(data, Settings(24000), 'sine')
    assert _notes(renderer)[0][-1] == 240


def test_sustained_note_can_be_stolen_without_recapturing_evicted_voice():
    settings = Settings(24000, 1, 1, steal_ms=1.)
    a, _ = renderable_midi(SUSTAIN_SCORE, settings, 'sine')
    b, _ = renderable_midi(SUSTAIN_SCORE, settings, 'sine')
    assert render_wav(a, 11)[0] == render_wav(b, 1001)[0]
    assert a.stats.stolen == b.stats.stolen == 2
    assert a.stats.dropped == b.stats.dropped == 0
    assert a._pending[0].stolen_at == b._pending[0].stolen_at == 48
    assert a._pending[0].finish == b._pending[0].finish == 72
    assert a._pending[0].note.stop == 768  # nominal pedal gate, not resurrected


@pytest.mark.parametrize(('extra', 'error'), [
    (((35, 'b0017f'),), 'MIDI controls'),
    (((35, 'c002'),), 'MIDI controls'),
    (((35, 'ff210101'),), 'MIDI ports'),
    (((35, '803c00'),), 'no matching note-on'),
    (((35, '903c7f'),), 'unclosed notes'),
    (((35, 'b040ff'),), 'status byte'),
])
def test_full_stream_validation_even_after_a_valid_sustain(extra, error):
    data = score(((0, '903c64'), (1, 'b0407f'), (10, '803c00'),
                  (15, 'b04000'), *extra))
    with pytest.raises(SynthesisError, match=error):
        renderable_midi(data, Settings(24000), 'sine')


def test_malformed_and_short_key_lifetimes_are_not_hidden_by_pedal():
    ids = ((0, 'b0407f'), (0, '903c7f'), (1, '803c00'), (100, 'b04000'))
    with pytest.raises(SynthesisError, match='shorter than one sample'):
        renderable_midi(score(ids, ppq=32767), Settings(24000), 'sine')
    with pytest.raises(SynthesisError, match='needs pedal-up'):
        renderable_midi(score(ids[:-1]), Settings(24000), 'sine')
    with pytest.raises(SynthesisError, match='track chunk size'):
        renderable_midi(SUSTAIN_SCORE[:-1], Settings(24000), 'sine')
    with pytest.raises(SynthesisError, match='percussion'):
        renderable_midi(score(((0, 'b9407f'), (1, '903c64'), (10, '803c00'))),
                        Settings(24000), 'sine')


def test_inactive_pedal_does_not_change_audio():
    plain = score(((0, '903c64'), (10, '803c00')))
    neutral = score(((0, '903c64'), (1, 'b0403f'), (10, '803c00'), (10, 'b0407f')))
    settings = Settings(24000)
    a, _ = renderable_midi(plain, settings, 'sine')
    b, _ = renderable_midi(neutral, settings, 'sine')
    assert render_wav(a, 151)[0] == render_wav(b, 997)[0]


def test_actual_synthesize_midi_cc64_and_atomic_rejection(tmp_path, capsys):
    from sonumio.audio_core.sample_instrument_cli import main
    src = tmp_path/'sustain.mid'
    dst = tmp_path/'pedal.wav'
    src.write_bytes(SUSTAIN_SCORE)
    command = ['synthesize-midi', str(src), '--instrument', 'sine',
               '--sample-rate', '24000', '--output', str(dst), '--block-frames', '137']
    assert main(command) == 0
    report = json.loads(capsys.readouterr().out)
    with wave.open(str(dst), 'rb') as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getnframes()) == (2, 3, 3168)
    assert report['clipping'] == 0 and report['started'] == 3
    src.write_bytes(score(((0, 'b0407f'), (0, '903c64'), (10, '803c00'))))
    bad_dst = tmp_path/'refused.wav'
    command[7] = str(bad_dst)
    assert main(command) == 2
    assert 'needs pedal-up' in capsys.readouterr().err and not bad_dst.exists()


@pytest.mark.parametrize("instrument", ("fm_keys", "bell", "sub_bass", "string"))
def test_new_midi_preset_is_explicit_and_matches_api(instrument, tmp_path, capsys):
    from sonumio.audio_core.sample_instrument_cli import main
    source = tmp_path/"pedal-retrigger.mid"
    source.write_bytes(SUSTAIN_SCORE)
    expected, _ = render_wav(renderable_midi(SUSTAIN_SCORE, Settings(24000), instrument)[0], 61)
    hashes = set()
    for frames in (137, 1001):
        dst = tmp_path/f"render-{frames}.wav"
        assert main(["synthesize-midi", str(source), "--instrument", instrument,
                     "--sample-rate", "24000", "--block-frames", str(frames),
                     "--output", str(dst)]) == 0
        report = json.loads(capsys.readouterr().out)
        assert report["instrument"] == instrument and report["started"] == 3
        assert report["clipping"] == 0 and report["peak"] > 0.
        hashes.add(report["sha256"])
        assert dst.read_bytes() == expected
    assert len(hashes) == 1


@pytest.mark.parametrize("instrument", ("keys", "pluck", "pad", "sine"))
def test_legacy_midi_preset_no_cc64_remains_api_exact(instrument, tmp_path, capsys):
    from sonumio.audio_core.sample_instrument_cli import main
    wire = score(((0, "903c64"), (96, "ff510303d090"), (192, "803c00")), ppq=96)
    source, dst = tmp_path/"note-only.mid", tmp_path/"legacy.wav"
    source.write_bytes(wire)
    reference, reference_report = render_wav(
        renderable_midi(wire, Settings(24000), instrument)[0], 1001)
    assert main(["synthesize-midi", str(source), "--instrument", instrument,
                 "--sample-rate", "24000", "--block-frames", "137", "--output", str(dst)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["instrument"] == instrument and report["midi_tempo_changes"] == 2
    assert report["sha256"] == reference_report["sha256"] and dst.read_bytes() == reference


def test_midi_preset_help_and_parse_failure_before_output(tmp_path, capsys):
    from sonumio.audio_core.sample_instrument_cli import main
    with pytest.raises(SystemExit) as help_exit:
        main(["synthesize-midi", "--help"])
    assert help_exit.value.code == 0
    captured = capsys.readouterr()
    assert "{keys,pluck,pad,sine,fm_keys,bell,sub_bass,string}" in captured.out
    assert "one explicit procedural preset" in captured.out and not captured.err

    source = tmp_path/"input.mid"
    source.write_bytes(SUSTAIN_SCORE)
    for flags, reason in (
        (["--instrument", "invented-synth"], "invalid choice"),
        ([], "required"),
    ):
        dst = tmp_path/"no-output.wav"
        with pytest.raises(SystemExit) as invalid_exit:
            main(["synthesize-midi", str(source), "--output", str(dst), *flags])
        assert invalid_exit.value.code == 2
        captured = capsys.readouterr()
        assert not captured.out and reason in captured.err and not dst.exists()
