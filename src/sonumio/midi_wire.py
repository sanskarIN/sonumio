"""Shared Standard MIDI File transport limits and variable-length encoding.

This deliberately has no arrangement or audio-engine dependency, allowing
MIDI inspection and multiple exporters to share the same wire contracts.
"""
from .errors import GenerationError

MAX_MIDI_BYTES = 1024 * 1024
MAX_MIDI_TICK = 0x0fffffff


def vlq(value: int) -> bytes:
    if type(value) is not int or not 0 <= value <= MAX_MIDI_TICK:
        raise GenerationError("Invalid MIDI variable length integer")
    out = [value & 127]
    value >>= 7
    while value:
        out.append((value & 127) | 128)
        value >>= 7
    return bytes(reversed(out))
