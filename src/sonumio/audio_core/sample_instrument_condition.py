"""Explicit, source-bound sample-bank conditioning transactions.

The sample clock is changed only when requested. Every zone and loop boundary
is mapped through the same exact integer ratio; envelope clocks are unchanged.
Processing operates on independent immutable source assets, not a rendered
mix. No claim of lossless playback or perceptual improvement is made for
resampling, DC removal, channel selection, or fades.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import math
from typing import Mapping

import numpy as np

from .contracts import AudioBuffer, AudioLayout, AudioSpec, check_rate, make_buffer
from .errors import AudioIntegrityError, AudioLimitError
from .sample_instrument_library import BankSelection
from .sample_instrument_model import InstrumentBank, InstrumentZone, MAX_INSTRUMENT_ASSET_BYTES, MAX_INSTRUMENT_ASSETS
from .sample_instrument_sinc import sinc_geometry, sinc_sample, MAX_SINC_RATIO
from .sample_sequence import MAX_FRAMES, SequenceError, _integer, _label, _number, _tuple
from .sample_sequence_io import _array, _object
from .sample_sequence_project import MAX_ASSET_BYTES, SourceIdentity, _decode, _json, _sha

FORMAT = 'sonumio-bank-condition-v1'
MAX_PLAN_BYTES = 256 * 1024
MAX_CONDITION_TAPS = 150_000_000
MAX_CONDITION_WORK_BYTES = 384 * 1024 * 1024
BLOCK = 4096
CHANNEL_MODES = ('keep', 'mean', 'left', 'right', 'swap')


def _boolean(value, name):
    if type(value) is not bool:
        raise SequenceError(f'{name} must be Boolean')


@dataclass(frozen=True, slots=True)
class AssetCondition:
    source: str
    expected_sha256: str
    target_rate: int | None = None
    interpolation: str = 'sinc32'
    channel_mode: str = 'keep'
    remove_dc: bool = False
    invert: bool = False
    gain_db: float | None = None
    target_peak: float | None = None
    maximum_boost_db: float = 12.
    fade_in: int = 0
    fade_out: int = 0
    allow_loop_fade: bool = False
    compensate_zone_gain: bool = False
    allow_overrange: bool = False
    expected_output_sha256: str | None = None

    def __post_init__(self):
        _label(self.source, 'conditioning source')
        _sha(self.expected_sha256)
        if self.expected_output_sha256 is not None:
            _sha(self.expected_output_sha256)
        if self.target_rate is not None:
            check_rate(self.target_rate)
        if self.interpolation not in ('sinc16', 'sinc32'):
            raise SequenceError('conditioning requires explicit windowed-sinc quality')
        if self.channel_mode not in CHANNEL_MODES:
            raise SequenceError('unsupported source channel operation')
        for name in ('remove_dc', 'invert', 'allow_loop_fade', 'compensate_zone_gain', 'allow_overrange'):
            _boolean(getattr(self, name), name)
        if self.gain_db is not None:
            _number(self.gain_db, 'source gain dB', -60, 60)
        if self.target_peak is not None:
            _number(self.target_peak, 'source target peak', 1e-6, 1.)
        if self.gain_db is not None and self.target_peak is not None:
            raise SequenceError('select explicit gain or target peak, not both')
        _number(self.maximum_boost_db, 'maximum source boost dB', 0, 60)
        _integer(self.fade_in, 'source fade-in frames', 0, MAX_FRAMES)
        _integer(self.fade_out, 'source fade-out frames', 0, MAX_FRAMES)
        if self.allow_loop_fade and not (self.fade_in or self.fade_out):
            raise SequenceError('loop-fade acknowledgement requires an actual fade')
        if self.compensate_zone_gain and self.gain_db is None and self.target_peak is None:
            raise SequenceError('zone gain compensation requires a gain operation')
        if not (self.target_rate is not None or self.channel_mode != 'keep' or self.remove_dc
                or self.invert or self.gain_db is not None or self.target_peak is not None
                or self.fade_in or self.fade_out):
            raise SequenceError('conditioning operation is empty')


@dataclass(frozen=True, slots=True)
class ConditionPlan:
    expected_bank_sha256: str
    operations: tuple[AssetCondition, ...]

    def __post_init__(self):
        _sha(self.expected_bank_sha256)
        _tuple(self.operations, AssetCondition, 'conditioning operations', 1, MAX_INSTRUMENT_ASSETS)
        if len({o.source for o in self.operations}) != len(self.operations):
            raise SequenceError('each source may be conditioned only once per transaction')

    def encode(self):
        data = _json({'format': FORMAT, **asdict(self)})
        if len(data) > MAX_PLAN_BYTES:
            raise AudioLimitError('conditioning plan exceeds JSON budget')
        return data

    @property
    def sha256(self):
        return sha256(self.encode()).hexdigest()


def parse_condition_plan(data: bytes) -> ConditionPlan:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_PLAN_BYTES:
        raise AudioLimitError('invalid conditioning plan byte count')
    obj = _object(_decode(data), {'format', 'expected_bank_sha256', 'operations'}, set(), 'condition plan')
    if obj['format'] != FORMAT:
        raise SequenceError('unsupported conditioning plan')
    required = {'source', 'expected_sha256'}
    ops = tuple(AssetCondition(**_object(row, required, set(AssetCondition.__dataclass_fields__) - required,
        'conditioning operation')) for row in _array(obj['operations'], MAX_INSTRUMENT_ASSETS, 'conditioning operations'))
    return ConditionPlan(obj['expected_bank_sha256'], ops)


def map_boundary(frame: int, old_rate: int, new_rate: int) -> int:
    """Map a half-open boundary with exact rational half-up rounding."""
    check_rate(old_rate)
    check_rate(new_rate)
    _integer(frame, 'source frame boundary', 0, MAX_FRAMES)
    return (2 * frame * new_rate + old_rate) // (2 * old_rate)


@dataclass(frozen=True, slots=True)
class ZoneMapping:
    program: str
    before: InstrumentZone
    after: InstrumentZone
    touches_fade: bool
    loop_touches_fade: bool
    maximum_error_seconds: float

    def summary(self):
        return {'program': self.program, 'zone': self.before.name,
            'old_span': [self.before.start, self.before.stop], 'new_span': [self.after.start, self.after.stop],
            'old_loop': asdict(self.before.loop) if self.before.loop else None,
            'new_loop': asdict(self.after.loop) if self.after.loop else None,
            'touches_fade': self.touches_fade, 'loop_touches_fade': self.loop_touches_fade,
            'maximum_boundary_error_seconds': self.maximum_error_seconds}


def _touches(start, stop, frames, fade_in, fade_out):
    return (fade_in > 0 and start < fade_in) or (fade_out > 0 and stop > frames - fade_out)


def _map_zone(program, zone, old_rate, new_rate, frames, operation):
    def mapping(frame):
        return map_boundary(frame, old_rate, new_rate)
    start, stop = mapping(zone.start), mapping(zone.stop)
    if start >= stop:
        raise SequenceError(f'conditioning collapses zone {program}/{zone.name}')
    loop = zone.loop
    error_pairs = [(zone.start, start), (zone.stop, stop)]
    loop_fade = False
    if loop is not None:
        low, high = mapping(loop.start), mapping(loop.stop)
        # Crossfade width is mapped as a duration, not as an absolute coordinate.
        crossfade = mapping(loop.crossfade)
        if high-low < 2 or (loop.crossfade and not crossfade) or crossfade > (high-low)//2:
            raise SequenceError(f'conditioning collapses loop geometry in {program}/{zone.name}')
        loop_fade = _touches(low, high, frames, operation.fade_in, operation.fade_out)
        if loop_fade and not operation.allow_loop_fade:
            raise SequenceError(f'conditioning fades intersect loop {program}/{zone.name}; explicit acknowledgement required')
        error_pairs.extend(((loop.start, low), (loop.stop, high), (loop.crossfade, crossfade)))
        loop = replace(loop, start=low, stop=high, crossfade=crossfade)
    after = replace(zone, start=start, stop=stop, loop=loop)
    error = max(abs(a * new_rate - b * old_rate) / (old_rate * new_rate) for a, b in error_pairs)
    return ZoneMapping(program, zone, after, _touches(start, stop, frames, operation.fade_in, operation.fade_out),
        loop_fade, error)


@dataclass(frozen=True, slots=True)
class AssetGeometry:
    operation: AssetCondition
    before: SourceIdentity
    target_rate: int
    target_frames: int
    target_channels: int
    estimated_taps: int
    estimated_work_bytes: int
    zones: tuple[ZoneMapping, ...]

    @property
    def output_spec(self):
        return AudioSpec(self.target_rate, AudioLayout.for_channels(self.target_channels), self.target_frames)

    def summary(self):
        return {'source': self.before.name, 'source_sha256': self.before.sha256,
            'old_rate': self.before.sample_rate, 'old_frames': self.before.frames, 'old_channels': self.before.channels,
            'target_rate': self.target_rate, 'target_frames': self.target_frames, 'target_channels': self.target_channels,
            'estimated_taps': self.estimated_taps, 'estimated_work_bytes': self.estimated_work_bytes,
            'zones': [z.summary() for z in self.zones]}


@dataclass(frozen=True, slots=True)
class ConditionPreflight:
    plan_sha256: str
    geometries: tuple[AssetGeometry, ...]
    output_pcm_bytes: int
    estimated_taps: int
    peak_work_bytes: int

    def summary(self):
        return {'protocol': 'sonumio-bank-condition-preflight-v1', 'plan_sha256': self.plan_sha256,
            'output_pcm_bytes': self.output_pcm_bytes, 'estimated_taps': self.estimated_taps,
            'peak_work_bytes': self.peak_work_bytes, 'assets': [g.summary() for g in self.geometries],
            'transformed_pcm_allocated': False}


def preflight_condition(selection: BankSelection, plan: ConditionPlan) -> ConditionPreflight:
    if type(selection) is not BankSelection or type(plan) is not ConditionPlan:
        raise SequenceError('expected verified bank and conditioning plan')
    if selection.digest != plan.expected_bank_sha256:
        raise AudioIntegrityError('conditioning bank checksum mismatch')
    operations = {op.source: op for op in plan.operations}
    if set(operations) - set(selection.sources):
        raise SequenceError('conditioning operation references unknown source')
    geometries = []
    total = sum(a.spec.byte_count for a in selection.bank.assets)
    input_bytes = total
    peak_scratch = 0
    taps = 0
    for identity in selection.bank.assets:
        op = operations.get(identity.name)
        if op is None:
            continue
        if op.expected_sha256 != identity.sha256:
            raise AudioIntegrityError('conditioning source checksum mismatch')
        rate = op.target_rate or identity.sample_rate
        frames = map_boundary(identity.frames, identity.sample_rate, rate)
        if frames < 1:
            raise SequenceError('conditioning collapses source to zero frames')
        channels = identity.channels
        if op.channel_mode != 'keep':
            if channels != 2:
                raise SequenceError('channel operation requires stereo source')
            if op.channel_mode != 'swap':
                channels = 1
        if op.fade_in+op.fade_out > frames:
            raise SequenceError('conditioning edge fades overlap')
        spec = AudioSpec(rate, AudioLayout.for_channels(channels), frames)
        if spec.byte_count > MAX_ASSET_BYTES:
            raise AudioLimitError('conditioned asset exceeds source byte budget')
        total += spec.byte_count - identity.spec.byte_count
        ratio = identity.sample_rate / rate
        work = 0
        filter_scratch = 0
        if rate != identity.sample_rate:
            if not 1/MAX_SINC_RATIO <= ratio <= MAX_SINC_RATIO:
                raise SequenceError('conditioning rate ratio exceeds eightfold bound')
            kernel = sinc_geometry(op.interpolation, ratio)
            work = frames * identity.channels * kernel.taps
            filter_scratch = 128 * kernel.taps * (identity.channels + 4) * 8
        # Include float64 intermediate, copies, immutable output and diagnostics.
        scratch = frames * (identity.channels + channels * 3) * 8 + filter_scratch
        zones = tuple(_map_zone(p.name, z, identity.sample_rate, rate, frames, op)
            for p in selection.bank.programs for z in p.zones if z.source == identity.name)
        if op.allow_loop_fade and not any(z.loop_touches_fade for z in zones):
            raise SequenceError('unused loop-fade acknowledgement')
        geometries.append(AssetGeometry(op, identity, rate, frames, channels, work, scratch, zones))
        taps += work
        peak_scratch = max(peak_scratch, scratch)
    peak_work = input_bytes + total + peak_scratch
    if total > MAX_INSTRUMENT_ASSET_BYTES or taps > MAX_CONDITION_TAPS or peak_work > MAX_CONDITION_WORK_BYTES:
        raise AudioLimitError('bank conditioning exceeds combined PCM, tap or working-memory budget')
    return ConditionPreflight(plan.sha256, tuple(geometries), total, taps, peak_work)


@dataclass(frozen=True, slots=True)
class SignalMetrics:
    peak: float
    rms: float
    dc: tuple[float, ...]
    overrange_samples: int


def _metrics(samples: np.ndarray) -> SignalMetrics:
    peaks = np.max(np.abs(samples), axis=1)
    energy = np.sum(samples.astype(np.float64)**2, dtype=np.float64)
    return SignalMetrics(float(max(peaks)), math.sqrt(float(energy)/samples.size),
        tuple(float(x) for x in np.mean(samples, axis=1, dtype=np.float64)),
        int(np.count_nonzero(np.abs(samples) > 1.)))


@dataclass(frozen=True, slots=True)
class LoopConditionMetrics:
    program: str
    zone: str
    before_jump: float
    after_jump: float


def _loop_jump(samples, loop):
    if loop.mode == 'pingpong':
        # The turn repeats direction, not an abrupt endpoint-to-start wrap.
        return 0.
    start = loop.start + loop.crossfade
    last = samples[:, loop.stop-1].astype(np.float64)
    if loop.crossfade:
        alpha = (loop.crossfade-1)/loop.crossfade
        last = last*(1-alpha) + samples[:, start-1].astype(np.float64)*alpha
    return float(np.max(np.abs(last-samples[:, start].astype(np.float64))))


@dataclass(frozen=True, slots=True)
class ConditionRecord:
    geometry: AssetGeometry
    identity: SourceIdentity
    gain_factor: float
    before: SignalMetrics
    after: SignalMetrics
    loops: tuple[LoopConditionMetrics, ...]

    def summary(self):
        return {**self.geometry.summary(), 'output_sha256': self.identity.sha256, 'gain_factor': self.gain_factor,
            'before': asdict(self.before), 'after': asdict(self.after), 'loop_discontinuities': [asdict(r) for r in self.loops]}


def _resample(audio, geometry):
    if audio.sample_rate == geometry.target_rate:
        return audio.mutable_copy(dtype='float64')
    zone = InstrumentZone('resample', 'source', 0, audio.frames, interpolation=geometry.operation.interpolation)
    output = np.empty((audio.channels, geometry.target_frames), dtype=np.float64)
    ratio = audio.sample_rate / geometry.target_rate
    for start in range(0, geometry.target_frames, BLOCK):
        stop = min(start+BLOCK, geometry.target_frames)
        # Use absolute output positions, never accumulated floating point phase.
        distances = np.arange(start, stop, dtype=np.float64)*ratio
        output[:, start:stop] = sinc_sample(audio, zone, distances, ratio)
    return output


def _channel(samples, mode):
    if mode == 'mean':
        return np.mean(samples, axis=0, keepdims=True, dtype=np.float64)
    if mode == 'left':
        return samples[:1].copy()
    if mode == 'right':
        return samples[1:].copy()
    if mode == 'swap':
        return samples[::-1].copy()
    return samples


def _gain(samples, op):
    if op.gain_db is not None:
        db = float(op.gain_db)
    elif op.target_peak is not None:
        peak = float(np.max(np.abs(samples)))
        if peak == 0:
            raise SequenceError('cannot peak-normalize silent source')
        db = 20*math.log10(op.target_peak/peak)
    else:
        return 1.
    if db > op.maximum_boost_db+1e-10:
        raise AudioLimitError('source conditioning exceeds explicit maximum boost')
    return 10**(db/20)


def _condition_asset(audio: AudioBuffer, geometry: AssetGeometry):
    op = geometry.operation
    samples = _channel(_resample(audio, geometry), op.channel_mode)
    if op.remove_dc:
        samples -= np.mean(samples, axis=1, keepdims=True, dtype=np.float64)
    if op.invert:
        samples *= -1.
    # Endpoint-inclusive ramps, with a one-frame fade explicitly zeroed.
    if op.fade_in:
        samples[:, :op.fade_in] *= np.linspace(0., 1., op.fade_in, dtype=np.float64)
    if op.fade_out:
        samples[:, -op.fade_out:] *= np.linspace(0., 1., op.fade_out, dtype=np.float64)[::-1]
    factor = _gain(samples, op)
    samples *= factor
    if not np.isfinite(samples).all() or np.max(np.abs(samples)) > np.finfo(np.float32).max:
        raise SequenceError('conditioned PCM exceeds finite float32 range')
    if not op.allow_overrange and np.max(np.abs(samples)) > 1.+1e-12:
        raise SequenceError('conditioned PCM exceeds normalized range')
    output = make_buffer(samples.astype(np.float32), geometry.target_rate, source_note='explicit bank conditioning')
    identity = SourceIdentity.from_audio(op.source, output)
    if op.expected_output_sha256 is not None and identity.sha256 != op.expected_output_sha256:
        raise AudioIntegrityError('conditioned source output checksum mismatch')
    loops = tuple(LoopConditionMetrics(row.program, row.before.name,
        _loop_jump(audio.samples, row.before.loop), _loop_jump(output.samples, row.after.loop))
        for row in geometry.zones if row.before.loop is not None)
    return output, ConditionRecord(geometry, identity, factor, _metrics(audio.samples), _metrics(output.samples), loops)


@dataclass(frozen=True, slots=True)
class ConditionResult:
    selection: BankSelection
    preflight: ConditionPreflight
    records: tuple[ConditionRecord, ...]

    def summary(self):
        return {'protocol': 'sonumio-bank-condition-result-v1', 'plan_sha256': self.preflight.plan_sha256,
            'bank_sha256': self.selection.digest, 'assets': [r.summary() for r in self.records],
            'original_pcm_modified': False, 'lossless_playback_guaranteed': False, 'rights_verified': False}


def condition_bank(selection: BankSelection, plan: ConditionPlan) -> ConditionResult:
    prepared = preflight_condition(selection, plan)
    sources = dict(selection.sources)
    identities = {a.name: a for a in selection.bank.assets}
    changed = {}
    records = []
    for geometry in prepared.geometries:
        audio, record = _condition_asset(sources[geometry.before.name], geometry)
        sources[geometry.before.name] = audio
        identities[geometry.before.name] = record.identity
        records.append(record)
        for mapping in geometry.zones:
            after = mapping.after
            if geometry.operation.compensate_zone_gain:
                gain = after.gain/record.gain_factor
                if gain > 2.:
                    raise SequenceError('source gain compensation would exceed zone gain limit')
                after = replace(after, gain=gain)
            changed[(mapping.program, after.name)] = after
    programs = tuple(replace(p, zones=tuple(changed.get((p.name, z.name), z) for z in p.zones)) for p in selection.bank.programs)
    bank = InstrumentBank(tuple(identities[a.name] for a in selection.bank.assets), programs)
    return ConditionResult(BankSelection(bank, sources), prepared, tuple(records))
