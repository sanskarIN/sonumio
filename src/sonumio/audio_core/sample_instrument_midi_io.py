"""Strict JSON MIDI mapping policies and checked local import/export."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from .errors import AudioIntegrityError, AudioLimitError
from .sample_instrument_bundle import VerifiedInstrumentBundle, publish_instrument_bundle
from .sample_instrument_io import parse_options
from .sample_instrument_midi import InstrumentMidiOptions, MidiMeter, MidiPartBinding, export_instrument_midi
from .sample_instrument_midi_import import MidiImportBinding, MidiImportOptions, import_instrument_midi
from .sample_instrument_model import MAX_INSTRUMENTS
from .sample_sequence import SequenceError
from .sample_sequence_bundle import _atomic_publish
from .sample_sequence_io import _array, _object
from .sample_sequence_project import _decode, _json, _sha

EXPORT_FORMAT = "sonumio-instrument-midi-export-options-v1"
IMPORT_FORMAT = "sonumio-instrument-midi-import-options-v1"
MAX_MAPPING_BYTES = 128 * 1024


def _options(data: bytes) -> object:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_MAPPING_BYTES:
        raise AudioLimitError("invalid bounded MIDI mapping JSON")
    return _decode(data)


def parse_midi_export_options(data: bytes) -> InstrumentMidiOptions:
    row = _object(_options(data), {"format", "bindings"},
        {"meters", "allow_note_attribute_loss", "probability", "max_tempo_drift_us"}, "MIDI export options")
    if row["format"] != EXPORT_FORMAT:
        raise SequenceError("unsupported MIDI export mapping format")
    bindings = tuple(MidiPartBinding(**_object(item, {"part", "channel"}, {"program", "bank_msb", "bank_lsb"},
        "MIDI part binding")) for item in _array(row["bindings"], 16, "MIDI bindings"))
    meters = tuple(MidiMeter(**_object(item, {"tick", "numerator", "denominator"}, {"clocks_per_click"}, "MIDI meter"))
        for item in _array(row.get("meters", []), 256, "MIDI meters"))
    return InstrumentMidiOptions(bindings, meters, row.get("allow_note_attribute_loss", False),
        row.get("probability", "reject"), row.get("max_tempo_drift_us", 1000))


def parse_midi_import_options(data: bytes) -> MidiImportOptions:
    row = _object(_options(data), {"format", "bindings"}, {"target_ppq", "max_target_tick_error", "max_timing_drift_us",
        "allow_unsupported", "allow_unmapped_channels", "channel_scope", "tail_frames", "seed", "render"}, "MIDI import options")
    if row["format"] != IMPORT_FORMAT:
        raise SequenceError("unsupported MIDI import mapping format")
    bindings = tuple(MidiImportBinding(**_object(item, {"track", "channel", "part", "program"},
        {"expected_midi_program", "gain", "pan", "transpose"}, "MIDI import binding"))
        for item in _array(row["bindings"], MAX_INSTRUMENTS, "MIDI import bindings"))
    return MidiImportOptions(**{**{key: value for key, value in row.items() if key not in ("format", "bindings", "render")},
        "bindings": bindings, "render": parse_options(row.get("render", {}))})


def encode_midi_options(options: InstrumentMidiOptions | MidiImportOptions) -> bytes:
    if type(options) is InstrumentMidiOptions:
        kind = EXPORT_FORMAT
    elif type(options) is MidiImportOptions:
        kind = IMPORT_FORMAT
    else:
        raise SequenceError("expected MIDI import or export options")
    data = _json({"format": kind, **asdict(options)})
    if len(data) > MAX_MAPPING_BYTES:
        raise AudioLimitError("MIDI mapping exceeds byte budget")
    return data


def publish_instrument_midi(path: str | Path, bundle: VerifiedInstrumentBundle, options: InstrumentMidiOptions,
                           *, expected_sha256: str | None = None, overwrite: bool = False):
    if type(bundle) is not VerifiedInstrumentBundle:
        raise SequenceError("expected verified sample instrument source bundle")
    result = export_instrument_midi(bundle.project, options)
    if expected_sha256 is not None:
        _sha(expected_sha256)
        if result.sha256 != expected_sha256:
            raise AudioIntegrityError("MIDI output checksum mismatch")
    # Reuse the existing bounded parser as a wire-level postcondition.
    from ..music_midi_read import decode_midi
    parsed = decode_midi(result.data)
    if parsed.ppq != result.ppq or parsed.end != result.end_tick or len(parsed.notes) != sum(row.notes for row in result.parts):
        raise AudioIntegrityError("MIDI export failed symbolic wire-level postcondition")
    _atomic_publish(Path(path), result.data, suffix=".mid", overwrite=overwrite)
    return result


def publish_imported_midi(path: str | Path, bundle: VerifiedInstrumentBundle, data: bytes, options: MidiImportOptions,
                          *, expected_midi_sha256: str | None = None, expected_sha256: str | None = None, overwrite: bool = False):
    if type(bundle) is not VerifiedInstrumentBundle:
        raise SequenceError("expected verified bank source bundle")
    result = import_instrument_midi(data, bundle.project.bank, options, expected_sha256=expected_midi_sha256)
    verified = publish_instrument_bundle(path, result.project, bundle.sources, expected_sha256=expected_sha256, overwrite=overwrite)
    return result, verified
