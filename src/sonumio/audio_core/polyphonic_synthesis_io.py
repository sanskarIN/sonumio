"""Strict score JSON, deterministic PCM encoding, and existing CLI registration."""
from __future__ import annotations

from dataclasses import fields
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import wave

import numpy as np

from .polyphonic_synthesis import (
    MAX_BLOCK, MAX_NOTES, PRESETS, DelayBus, Envelope, FMTimbre, Note, PolyphonicRenderer,
    PluckedStringTimbre, Settings, SpectralPartial, SpectrumTimbre, SubtractiveTimbre, SynthesisError, Timbre, integer,
)

from .polyphonic_pitch import PitchPoint, MAX_PITCH_POINTS
from .polyphonic_modulation import MAX_VOICE_LFOS, VoiceLFO
from .polyphonic_expression import ExpressionPoint, MAX_EXPRESSION_POINTS
from .polyphonic_fm_envelope import FMEnvelope
from .polyphonic_stage_envelope import EnvelopeError, EnvelopeSpec

FORMAT = 'sonumio-polyphonic-score-v1'
MAX_PLAN_BYTES = 1024*1024
_STAGE_SECONDS = {
    'attack_seconds': 'attack',
    'hold_seconds': 'hold',
    'decay_seconds': 'decay',
    'release_seconds': 'release',
}
_STAGE_CURVES = ('attack_curve', 'decay_curve', 'release_curve')
_STAGE_LEVEL = 'sustain_level'
_REQUIRED_STAGE_FIELDS = (*_STAGE_SECONDS, _STAGE_LEVEL)


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise SynthesisError(f'duplicate JSON key: {key}')
        result[key] = value
    return result


def _constant(value):
    raise SynthesisError(f'nonfinite JSON constant: {value}')


def _object(value, name, allowed, required=()):
    if type(value) is not dict:
        raise SynthesisError(f'{name} must be an object')
    if value.keys()-set(allowed) or set(required)-value.keys():
        raise SynthesisError(f'{name}: unexpected or missing fields')
    return value


def _names(cls):
    return {f.name for f in fields(cls)}


def _parse_staged_envelope(obj, name, *, curves):
    """Translate the score's unit-qualified names to the typed DSP controls."""
    row = _object(obj, name, (*_REQUIRED_STAGE_FIELDS, *_STAGE_CURVES), _REQUIRED_STAGE_FIELDS)
    args = {arg: row[key] for key, arg in _STAGE_SECONDS.items()}
    args['sustain'] = row[_STAGE_LEVEL]
    args.update({key: row.get(key, default) for key, default in zip(_STAGE_CURVES, curves)})
    try:
        return EnvelopeSpec(**args)
    except EnvelopeError as exc:
        raise SynthesisError(f'{name}: {exc}') from exc


def _parse_fm_operator_envelope(obj):
    name = 'FM timbre operator_envelope'
    row = _object(obj, name, ('shape', 'index_floor_ratio'), ('shape',))
    shape = _parse_staged_envelope(row['shape'], f'{name}.shape', curves=('smooth',)*3)
    try:
        return FMEnvelope(shape, row.get('index_floor_ratio', 0.))
    except ValueError as exc:
        raise SynthesisError(f'{name}: {exc}') from exc


def _parse_timbre(row):
    if type(row) is not dict:
        raise SynthesisError('timbre must be an object')
    fields = row.copy()
    model = fields.pop('model', 'additive')
    if model == 'additive':
        _object(fields, 'additive timbre', _names(Timbre), _names(Timbre))
        if type(fields['amplitudes']) is not list or not 1 <= len(fields['amplitudes']) <= 32:
            raise SynthesisError('amplitudes must be an array of 1..32 harmonics')
        fields['amplitudes'] = tuple(fields['amplitudes'])
        factory = Timbre
    elif model == 'spectrum':
        _object(fields, 'spectral timbre', _names(SpectrumTimbre), _names(SpectrumTimbre))
        partials = fields['partials']
        if type(partials) is not list or not 1 <= len(partials) <= 48:
            raise SynthesisError('partials must be an array of 1..48 modes')
        fields['partials'] = tuple(
            SpectralPartial(**_object(partial, 'partial', _names(SpectralPartial), ('ratio', 'amplitude')))
            for partial in partials
        )
        factory = SpectrumTimbre
    elif model == 'plucked_string':
        _object(fields, 'plucked string timbre', _names(PluckedStringTimbre), ('envelope',))
        factory = PluckedStringTimbre
    elif model == 'fm':
        _object(fields, 'FM timbre', _names(FMTimbre), (
            'carrier_ratio', 'modulator_ratio', 'index', 'envelope',
        ))
        if 'operator_envelope' in fields:
            fields['operator_envelope'] = _parse_fm_operator_envelope(fields['operator_envelope'])
        factory = FMTimbre
    elif model == 'subtractive':
        _object(fields, 'subtractive timbre', _names(SubtractiveTimbre), (
            'waveform', 'cutoff_hz', 'envelope',
        ))
        if 'filter_envelope' in fields:
            fields['filter_envelope'] = Envelope(**_object(
                fields['filter_envelope'], 'filter envelope', _names(Envelope),
            ))
        factory = SubtractiveTimbre
    else:
        raise SynthesisError('unsupported timbre model')
    fields['envelope'] = Envelope(**_object(fields['envelope'], 'envelope', _names(Envelope)))
    return factory(**fields)


def parse_plan(data):
    if type(data) is not bytes or not 1 <= len(data) <= MAX_PLAN_BYTES:
        raise SynthesisError('score JSON exceeds byte budget or is empty')
    try:
        obj = json.loads(data.decode('utf-8'), object_pairs_hook=_pairs, parse_constant=_constant)
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise SynthesisError(f'invalid score JSON: {exc}') from exc
    _object(obj,'score',('format','settings','notes','duration_frames','timbres','delay_bus','reverb_bus','compressor_bus'),('format','notes'))
    if obj['format'] != FORMAT:
        raise SynthesisError('unsupported score format')
    settings = Settings(**_object(obj.get('settings',{}),'settings',_names(Settings)))
    rows = obj['notes']
    if type(rows) is not list or len(rows)>MAX_NOTES:
        raise SynthesisError('notes must be a bounded array')
    notes = []
    voice_envelopes = {}
    for row in rows:
        row = _object(row,'note',(*_names(Note), 'amplitude_envelope'),
                      ('identity','start','stop','key')).copy()
        has_staged = 'amplitude_envelope' in row
        staged = (_parse_staged_envelope(row.pop('amplitude_envelope'), 'note amplitude_envelope',
                                         curves=('linear', 'exponential', 'exponential'))
                  if has_staged else None)
        if 'pitch_curve' in row:
            points = row['pitch_curve']
            if type(points) is not list or len(points)>MAX_PITCH_POINTS:
                raise SynthesisError('pitch_curve must be a bounded array')
            row['pitch_curve'] = tuple(PitchPoint(**_object(point,'pitch point',_names(PitchPoint),_names(PitchPoint))) for point in points)
        if 'expression_curve' in row:
            points = row['expression_curve']
            if type(points) is not list or len(points)>MAX_EXPRESSION_POINTS:
                raise SynthesisError('expression_curve must be a bounded array')
            row['expression_curve'] = tuple(ExpressionPoint(**_object(point,'expression point',
                _names(ExpressionPoint),_names(ExpressionPoint))) for point in points)
        if 'modulation' in row:
            routes = row['modulation']
            if type(routes) is not list or len(routes) > MAX_VOICE_LFOS:
                raise SynthesisError('modulation must be an array of at most four LFO routes')
            row['modulation'] = tuple(VoiceLFO(**_object(
                route, 'LFO route', _names(VoiceLFO), ('target', 'frequency_hz', 'depth'),
            )) for route in routes)
        note = Note(**row)
        notes.append(note)
        if staged is not None:
            voice_envelopes[note.identity] = staged
    timbres = {
        name: _parse_timbre(row)
        for name, row in _object(obj.get('timbres', {}), 'timbres', PRESETS).items()
    }
    if 'duration_frames' in obj and type(obj['duration_frames']) is not int:
        raise SynthesisError('duration_frames must be an integer')
    delay = (DelayBus(**_object(obj['delay_bus'], 'delay_bus', _names(DelayBus), ('frames',)))
             if 'delay_bus' in obj else None)
    compressor = None
    if 'compressor_bus' in obj:
        from .polyphonic_compressor import CompressorScoreRenderer, parse_compressor_bus
        compressor = parse_compressor_bus(obj['compressor_bus'])
    reverb = None
    if 'reverb_bus' in obj:
        from .polyphonic_reverb import ReverbScoreRenderer, parse_reverb_bus
        reverb = parse_reverb_bus(obj['reverb_bus'], settings.sample_rate)
        if reverb is not None:
            if delay is not None and delay.wet > 0:
                raise SynthesisError('reverb_bus and delay_bus cannot both be active')
            if settings.channels != 2 or not notes:
                raise SynthesisError('active reverb_bus requires a stereo score with notes')
    dry = PolyphonicRenderer(notes,settings,duration_frames=obj.get('duration_frames'),
                             timbres=timbres,delay_bus=delay,voice_envelopes=voice_envelopes or None)
    output = dry if reverb is None else ReverbScoreRenderer(dry, reverb)
    return output if compressor is None else CompressorScoreRenderer(output, compressor)


def _pcm24(block):
    # Symmetric signed 24-bit rounding, no implicit clipping or dither.
    if not np.isfinite(block).all() or np.any(np.abs(block)>1.):
        raise SynthesisError('PCM would clip or is not finite')
    codes = np.rint(block*8388607).astype(np.int32).ravel()
    bytes24 = np.empty((codes.size,3),dtype=np.uint8)
    for i in range(3):
        bytes24[:,i] = (codes >> (8*i)) & 255
    return bytes24.tobytes()


def render_wav(renderer, block_frames=4096):
    """Encode a complete canonical WAV; max 69,120,000 PCM bytes at 96k stereo."""
    integer(block_frames,'block_frames',1,MAX_BLOCK)
    if renderer.position or not renderer.frames:
        raise SynthesisError('WAV export requires a fresh nonempty renderer')
    dest = BytesIO()
    settings = renderer.settings
    with wave.open(dest,'wb') as out:
        out.setnchannels(settings.channels)
        out.setsampwidth(3)
        out.setframerate(settings.sample_rate)
        out.setnframes(renderer.frames)
        for block in renderer.blocks(block_frames):
            out.writeframesraw(_pcm24(block))
    pcm_bytes = renderer.frames * settings.channels * 3
    padding = pcm_bytes & 1
    if padding:
        # RIFF word-aligns chunks; data.ckSize excludes this pad byte.
        dest.seek(0, 2)
        dest.write(b'\0')
        dest.seek(4)
        dest.write((36 + pcm_bytes + padding).to_bytes(4, 'little'))
    data = dest.getvalue()
    # Validate geometry and actual payload length, not merely header values.
    with wave.open(BytesIO(data),'rb') as check:
        if (check.getnchannels(),check.getsampwidth(),check.getframerate(),check.getnframes()) != (
                settings.channels,3,settings.sample_rate,renderer.frames):
            raise SynthesisError('encoded WAV geometry mismatch')
        if len(data) != 44 + pcm_bytes + padding:
            raise SynthesisError('encoded WAV byte length mismatch')
    report = {'protocol':'sonumio-polyphonic-render-v1','model_inference':False,
              'sample_rate':settings.sample_rate,'channels':settings.channels,'frames':renderer.frames,
              'duration_seconds':renderer.frames/settings.sample_rate,'seed':settings.seed,
              'sha256':sha256(data).hexdigest(),'bits':24, 'gain_mode':settings.gain_mode,
              'mix_gain':renderer.mix_gain, 'bandlimit_mode':settings.bandlimit_mode, **renderer.stats.summary()}
    reverb_receipt = getattr(renderer, 'post_mix_reverb_receipt', None)
    if reverb_receipt is not None:
        report['post_mix_reverb'] = reverb_receipt()
    return data,report


def render_audio_buffer(renderer, block_frames=4096):
    """Bridge into Sonumio's existing channel-first AudioBuffer contract."""
    from .contracts import make_buffer, validate_allocation
    if renderer.position or not renderer.frames:
        raise SynthesisError('buffer export requires a fresh nonempty renderer')
    validate_allocation(renderer.settings.channels,renderer.frames,itemsize=4)
    pcm = np.empty((renderer.settings.channels,renderer.frames),dtype=np.float32)
    for block in renderer.blocks(block_frames):
        pcm[:,renderer.position-len(block):renderer.position] = block.T
    return make_buffer(pcm,renderer.settings.sample_rate,source_note='original procedural polyphonic synthesis')


def _run(args):
    # Use existing source snapshot, destination and atomic publication policies.
    from .sample_sequence import SequenceError
    from .sample_sequence_bundle import _atomic_publish, _read_local_bytes
    from .sample_project_cli import _different_destination
    try:
        _different_destination(args.output,[args.plan])
        raw = _read_local_bytes(args.plan,MAX_PLAN_BYTES)
        encoding = getattr(args, 'wav_format', None)
        if encoding is None:
            data,report = render_wav(parse_plan(raw),args.block_frames)
            if args.expected_output_sha256 is not None and args.expected_output_sha256 != report['sha256']:
                raise SynthesisError('expected output SHA-256 mismatch')
            _atomic_publish(args.output,data,suffix='.wav',overwrite=args.overwrite)
        else:
            from .polyphonic_wav_export import stream_score_wav
            report = stream_score_wav(
                parse_plan(raw), args.output, encoding=encoding, block_frames=args.block_frames,
                expected_sha256=args.expected_output_sha256, overwrite=args.overwrite,
            )
        return {**report,'score_sha256':sha256(raw).hexdigest(),'output':str(args.output)}
    except SynthesisError as exc:
        raise SequenceError(str(exc)) from exc


def register_polyphonic_command(commands, output_options):
    command = commands.add_parser('synthesize',help='render original polyphonic DSP score (not neural inference)')
    command.add_argument('plan',type=Path)
    command.add_argument('--block-frames',type=int,default=4096)
    command.add_argument(
        '--wav-format', choices=('pcm16', 'pcm24', 'float32'),
        help='opt in to bounded exact-frame WAV export; omit for legacy PCM24 output',
    )
    output_options(command)
    command.set_defaults(handler=_run)
    midi = commands.add_parser('synthesize-midi', help='render PPQ MIDI notes and CC64 with one procedural timbre')
    midi.add_argument('midi', type=Path)
    midi.add_argument('--instrument', required=True,
                      choices=('keys', 'pluck', 'pad', 'sine', 'fm_keys', 'bell', 'sub_bass', 'string'),
                      help='one explicit procedural preset for every MIDI note')
    midi.add_argument('--sample-rate', type=int, choices=(24000, 44100, 48000, 96000), default=48000)
    midi.add_argument('--channels', type=int, choices=(1, 2), default=2)
    midi.add_argument('--polyphony', type=int, default=16)
    midi.add_argument('--block-frames', type=int, default=4096)
    output_options(midi)
    midi.set_defaults(handler=_run_midi)


def _run_midi(args):
    from ..midi_wire import MAX_MIDI_BYTES
    from .polyphonic_midi import renderable_midi
    from .sample_sequence import SequenceError
    from .sample_archive_transport import _atomic_publish, _read_local_bytes
    from .sample_project_cli import _different_destination
    try:
        _different_destination(args.output, [args.midi])
        renderer, provenance = renderable_midi(
            _read_local_bytes(args.midi, MAX_MIDI_BYTES),
            Settings(sample_rate=args.sample_rate, channels=args.channels, polyphony=args.polyphony),
            args.instrument,
        )
        data, report = render_wav(renderer, args.block_frames)
        if args.expected_output_sha256 is not None and args.expected_output_sha256 != report['sha256']:
            raise SynthesisError('expected output SHA-256 mismatch')
        _atomic_publish(args.output, data, suffix='.wav', overwrite=args.overwrite)
        return {**report, **provenance, 'output': str(args.output)}
    except SynthesisError as exc:
        raise SequenceError(str(exc)) from exc
