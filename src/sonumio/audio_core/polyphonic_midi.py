"""Deterministic PPQ MIDI note and sustain scheduling for the procedural DSP renderer."""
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


def _sustain_stops(document, physical_notes):
    """Project CC64 onto gates while retaining the decoder's note identities."""
    # The decoder already validates physical pairing per track and channel.
    # A positive duration ensures at most one note-off per track/key/tick.
    endings = {(note.track, note.channel, note.pitch, note.stop): i
               for i, note in enumerate(physical_notes)}
    stops = [note.stop for note in physical_notes]
    pending = [[] for _ in range(16)]
    pedal_down = [False] * 16
    # For synchronous format 1 tracks sharing a channel, this is one merged
    # timeline: lower track index wins ties, then on-wire event order.
    # The whole list is bounded by decode_midi's global message budget.
    events = [
        (event.tick, track.index, index, event)
        for track in document.tracks for index, event in enumerate(track.channels)
        if event.kind != 0x90 or not event.data[1]
    ]
    events.sort(key=lambda item: item[:3])
    for tick, track, _, event in events:
        channel = event.channel
        if event.kind == 0xB0:
            down = event.data[1] >= 64
            if pedal_down[channel] and not down:
                for i in pending[channel]:
                    stops[i] = tick
                pending[channel].clear()
            pedal_down[channel] = down
        elif pedal_down[channel]:
            pending[channel].append(endings[(track, channel, event.data[0], tick)])
    if any(pending):
        raise SynthesisError('MIDI controls: CC64 needs pedal-up after deferred note-off')
    return stops


def renderable_midi(data: bytes, settings: Settings, instrument: str):
    """Return a renderer and provenance for strict notes and CC64 MIDI.

    The caller chooses a single synth timbre. MIDI programs, percussion,
    SysEx, and controllers other than binary CC64 are not synthesized.
    """
    try:
        document = decode_midi(data)
        changes = _tempo_map(document)
    except GenerationError as exc:
        raise SynthesisError(str(exc)) from exc
    has_sustain = False
    for track in document.tracks:
        if track.sysex_count:
            raise SynthesisError('MIDI SysEx is unsupported in procedural synthesis')
        for event in track.channels:
            if event.kind in (0x80, 0x90):
                continue
            if event.kind != 0xB0 or event.data[0] != 64:
                raise SynthesisError('MIDI controls or program changes are unsupported except CC64 sustain')
            if event.channel == 9:
                raise SynthesisError('MIDI percussion channel is unsupported in procedural synthesis')
            has_sustain = True
    physical_notes = document.notes
    if not 1 <= len(physical_notes) <= MAX_NOTES:
        raise SynthesisError('MIDI synthesis requires a bounded nonempty note set')
    if any(note.channel == 9 for note in physical_notes):
        raise SynthesisError('MIDI percussion channel is unsupported in procedural synthesis')
    if has_sustain and any(meta.kind == 0x21 and meta.payload != b'\x00'
                           for track in document.tracks for meta in track.meta):
        raise SynthesisError('MIDI controls: CC64 does not support non-default MIDI ports')
    stops = _sustain_stops(document, physical_notes) if has_sustain else None
    clock = _SampleClock(changes, document.ppq, settings.sample_rate)
    notes = []
    for index, note in enumerate(physical_notes):
        start, stop = clock.frame(note.start), clock.frame(note.stop)
        if start >= stop:
            raise SynthesisError('MIDI note is shorter than one sample after quantization')
        if stops is not None:
            stop = clock.frame(stops[index])
        notes.append(Note('midi-' + str(index), start, stop, note.pitch, note.velocity, instrument))
    renderer = PolyphonicRenderer(notes, settings)
    musical_end = clock.frame(document.end)
    if musical_end > renderer.frames:
        renderer = PolyphonicRenderer(notes, settings, duration_frames=musical_end)
    return renderer, {'midi_sha256': document.source_sha256, 'midi_format': document.format,
                      'midi_tracks': len(document.tracks), 'midi_ppq': document.ppq,
                      'midi_tempo_changes': len(changes), 'instrument': instrument}
