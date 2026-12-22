"""Strict MIDI timing, rejection and existing CLI integration."""
import json
import wave

import pytest

from sonumio.audio_core.polyphonic_midi import _SampleClock, renderable_midi
from sonumio.audio_core.polyphonic_synthesis import Settings, SynthesisError


def smf(events):
    prefix = bytes.fromhex('4d546864000000060000000100604d54726b')
    return prefix + len(events).to_bytes(4, 'big') + events


# Two quarters at 500,000 then 250,000 microseconds each, with note 60 held.
TEMPO_SCORE = smf(bytes.fromhex('00903c6460ff510303d09060803c0000ff2f00'))


def test_sample_clock_integrates_changes_without_rounding_each_segment():
    clock = _SampleClock(((0, 500000), (96, 250000)), 96, 48000)
    assert [clock.frame(t) for t in (0, 1, 96, 97, 192)] == [0, 250, 24000, 24125, 36000]
    assert _SampleClock(((0, 500000),), 9600, 48000).frame(1) == 3


def test_renderer_midi_uses_the_document_tempo_map():
    renderer, provenance = renderable_midi(TEMPO_SCORE, Settings(), 'sine')
    assert provenance['midi_tempo_changes'] == 2
    assert renderer.frames >= 36000
    assert renderer.frames < 48000  # note end plus sine release, not constant tempo
    assert provenance['midi_ppq'] == 96


@pytest.mark.parametrize(('wire', 'message'), [
    ('00b0407f00903c6460803c0000ff2f00', 'controls'),
    ('00993c6460893c0000ff2f00', 'percussion'),
    ('00f001f700903c6460803c0000ff2f00', 'SysEx'),
])
def test_midi_never_silently_drops_performance_data(wire, message):
    with pytest.raises(SynthesisError, match=message):
        renderable_midi(smf(bytes.fromhex(wire)), Settings(), 'sine')


def test_synthesize_midi_real_cli_wav(tmp_path, capsys):
    from sonumio.audio_core.sample_instrument_cli import main
    path = tmp_path / 'tempo score.mid'
    output = tmp_path / 'rendered take.wav'
    path.write_bytes(TEMPO_SCORE)
    assert main(['synthesize-midi', str(path), '--instrument', 'sine',
                 '--output', str(output), '--channels', '1']) == 0
    report = json.loads(capsys.readouterr().out)
    assert report['model_inference'] is False and report['midi_tempo_changes'] == 2
    with wave.open(str(output)) as decoded:
        assert decoded.getframerate() == 48000
        assert decoded.getnchannels() == 1
        assert decoded.getsampwidth() == 3
        assert decoded.getnframes() == report['frames']
