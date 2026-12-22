"""Deterministic PPQ MIDI note scheduling for the procedural DSP renderer."""
from bisect import bisect_right

from ..errors import GenerationError
from ..music_midi_read import _tempo_map, decode_midi
from .polyphonic_synthesis import MAX_NOTES, Note, PolyphonicRenderer, Settings, SynthesisError


class _SampleClock:
    """Accumulate exact tick-microseconds, rounding once at each boundary."""
    def __init__(self, changes, ppq, rate):
        self.ticks = tuple(tick for tick, _ in changes)
        self.tempo = tuple(tempo for _, tempo in changes)
        cumulative = [0]
        for left, right, tempo in zip(self.ticks, self.ticks[1:], self.tempo):
            cumulative.append(cumulative[-1] + (right - left) * tempo)
        self.cumulative = cumulative
        self.denominator = ppq * 1_000_000
        self.rate = rate

    def frame(self, tick):
        i = bisect_right(self.ticks, tick) - 1
        ticks_us = self.cumulative[i] + (tick - self.ticks[i]) * self.tempo[i]
        return (2 * ticks_us * self.rate + self.denominator) // (2 * self.denominator)


def renderable_midi(data: bytes, settings: Settings, instrument: str):
    """Return a renderer and provenance for strict note-only MIDI.

    The caller chooses a single synth timbre. MIDI programs, percussion,
    SysEx, and performance controls are rejected rather than guessed.
    """
    try:
        document = decode_midi(data)
        changes = _tempo_map(document)
    except GenerationError as exc:
        raise SynthesisError(str(exc)) from exc
    for track in document.tracks:
        if track.sysex_count:
            raise SynthesisError('MIDI SysEx is unsupported in procedural synthesis')
        if any(event.kind not in (0x80, 0x90) for event in track.channels):
            raise SynthesisError('MIDI controls or program changes are unsupported; use a note-only file')
    if not 1 <= len(document.notes) <= MAX_NOTES:
        raise SynthesisError('MIDI synthesis requires a bounded nonempty note set')
    clock = _SampleClock(changes, document.ppq, settings.sample_rate)
    notes = []
    for index, note in enumerate(document.notes):
        if note.channel == 9:
            raise SynthesisError('MIDI percussion channel is unsupported in procedural synthesis')
        start, stop = clock.frame(note.start), clock.frame(note.stop)
        if start >= stop:
            raise SynthesisError('MIDI note is shorter than one sample after quantization')
        notes.append(Note('midi-' + str(index), start, stop, note.pitch, note.velocity, instrument))
    renderer = PolyphonicRenderer(notes, settings)
    musical_end = clock.frame(document.end)
    if musical_end > renderer.frames:
        renderer = PolyphonicRenderer(notes, settings, duration_frames=musical_end)
    return renderer, {'midi_sha256': document.source_sha256, 'midi_format': document.format,
                      'midi_tracks': len(document.tracks), 'midi_ppq': document.ppq,
                      'midi_tempo_changes': len(changes), 'instrument': instrument}
