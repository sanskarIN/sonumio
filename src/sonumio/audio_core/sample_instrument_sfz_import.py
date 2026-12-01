"""Convert a bounded SFZ subset into an explicit, source-verified sample bank.

The conversion deliberately records approximations. An SFZ preset is not
assumed to sound identical to another sampler: velocity, envelope, choke,
round-robin and loop-release semantics differ across engines. Unsupported
opcodes are rejected unless their omission is explicitly acknowledged.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from hashlib import sha256
from typing import Mapping

from .contracts import AudioBuffer, check_rate
from .errors import AudioIntegrityError, AudioLimitError
from .sample_instrument_library import BankSelection
from .sample_instrument_model import (InstrumentBank, InstrumentProgram, InstrumentZone,
    SampleLoop, VoiceEnvelope, MAX_INSTRUMENT_ASSETS, MAX_INSTRUMENT_ZONES,
    MAX_INSTRUMENT_ASSET_BYTES, MAX_ENVELOPE_FRAMES)
from .sample_instrument_sfz import SFZRegion, parse_sfz, sample_token, sfz_integer, sfz_key, sfz_number
from .sample_sequence import SequenceError, _integer, _label, _round_frame
from .sample_sequence_io import _array, _object
from .sample_sequence_project import SourceIdentity, _decode, _json, _sha

FORMAT = 'sonumio-sfz-import-v1'
MAX_PLAN_BYTES = 256 * 1024
MAX_LOSSES = 256
SUPPORTED = frozenset(('key','lokey','hikey','pitch_keycenter','lovel','hivel','offset','end',
    'loop_mode','loop_start','loop_end','tune','transpose','volume','pan','ampeg_attack','ampeg_hold',
    'ampeg_decay','ampeg_sustain','ampeg_release','amp_veltrack','pitch_keytrack','direction',
    'seq_length','seq_position','group','off_by','off_mode','trigger'))
BASE_LOSSES = ('amplitude-envelope-linearized', 'velocity-law-approximated')


@dataclass(frozen=True, slots=True)
class SFZBinding:
    token: str
    identity: SourceIdentity

    def __post_init__(self):
        if sample_token(self.token) != self.token or type(self.identity) is not SourceIdentity:
            raise SequenceError('expected canonical sample token and source identity')


@dataclass(frozen=True, slots=True)
class SFZImportPlan:
    source_sha256: str
    program: str
    bindings: tuple[SFZBinding, ...]
    output_rate: int = 24000
    interpolation: str = 'sinc16'
    accepted_losses: tuple[str, ...] = ()

    def __post_init__(self):
        _sha(self.source_sha256); _label(self.program, 'SFZ destination program'); check_rate(self.output_rate)
        if (type(self.bindings) is not tuple or not 1 <= len(self.bindings) <= MAX_INSTRUMENT_ASSETS
                or any(type(b) is not SFZBinding for b in self.bindings)):
            raise SequenceError('expected bounded SFZ source bindings')
        if len({b.token for b in self.bindings}) != len(self.bindings):
            raise SequenceError('duplicate SFZ sample token')
        names = {}
        for binding in self.bindings:
            identity = binding.identity
            if identity.name in names and identity != names[identity.name]:
                raise AudioIntegrityError('same bound source name declares different PCM')
            names[identity.name] = identity
        if sum(i.spec.byte_count for i in names.values()) > MAX_INSTRUMENT_ASSET_BYTES:
            raise AudioLimitError('SFZ bound sources exceed aggregate PCM byte budget')
        if self.interpolation not in ('nearest','linear','sinc16','sinc32'):
            raise SequenceError('invalid SFZ interpolation')
        if (type(self.accepted_losses) is not tuple or len(self.accepted_losses) > MAX_LOSSES
                or len(set(self.accepted_losses)) != len(self.accepted_losses)):
            raise SequenceError('expected bounded unique SFZ loss acknowledgements')
        for loss in self.accepted_losses:
            _label(loss, 'accepted SFZ loss')

    def encode(self) -> bytes:
        raw = _json({'format': FORMAT, **asdict(self)})
        if len(raw) > MAX_PLAN_BYTES:
            raise AudioLimitError('SFZ import plan exceeds JSON byte budget')
        return raw

    @property
    def identities(self) -> tuple[SourceIdentity, ...]:
        return tuple({b.identity.name:b.identity for b in self.bindings}.values())


def parse_sfz_import(data: bytes) -> SFZImportPlan:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_PLAN_BYTES:
        raise AudioLimitError('invalid SFZ import plan byte count')
    obj = _object(_decode(data), {'format','source_sha256','program','bindings'},
                  {'output_rate','interpolation','accepted_losses'}, 'SFZ import plan')
    if obj['format'] != FORMAT:
        raise SequenceError('unsupported SFZ import plan format')
    bindings = []
    for value in _array(obj['bindings'], MAX_INSTRUMENT_ASSETS, 'SFZ bindings'):
        row = _object(value, {'token','identity'}, set(), 'SFZ binding')
        identity = SourceIdentity(**_object(row['identity'], {'name','sample_rate','channels','frames','sha256'}, set(), 'SFZ source'))
        bindings.append(SFZBinding(row['token'], identity))
    return SFZImportPlan(obj['source_sha256'],obj['program'],tuple(bindings),obj.get('output_rate',24000),
        obj.get('interpolation','sinc16'),tuple(_array(obj.get('accepted_losses',[]),MAX_LOSSES,'SFZ losses')))


@dataclass(frozen=True, slots=True)
class ConvertedRegion:
    index: int
    line: int
    sample_token: str
    zone: InstrumentZone
    sequence_length: int
    sequence_position: int
    velocity_tracking: int


@dataclass(frozen=True, slots=True)
class SFZImportResult:
    selection: BankSelection
    source_sha256: str
    regions: tuple[ConvertedRegion, ...]
    losses: tuple[str, ...]

    def summary(self, *, include_regions: bool = False) -> dict:
        result = {'protocol':'sonumio-sfz-import-report-v1','source_sha256':self.source_sha256,
            'bank_sha256':self.selection.digest,'program':self.selection.bank.programs[0].name,
            'assets':len(self.selection.bank.assets),'zones':len(self.regions),
            'accepted_losses':self.losses,'source_rights_verified':False,
            'implicit_file_access':False,'sfz_playback_equivalent':False}
        if include_regions:
            result['regions']=[asdict(r) for r in self.regions]
        return result


def _frames(value: str, rate: int, name: str) -> int:
    sfz_number(value, name, 0.,30.)
    result = _round_frame(Fraction(value) * rate)
    return _integer(result, name, 0, MAX_ENVELOPE_FRAMES)


def _convert(region: SFZRegion, identity: SourceIdentity, plan: SFZImportPlan, losses: set[str]) -> ConvertedRegion:
    row = region.values
    # Explicitly acknowledge every unknown opcode, with bounded loss names.
    for opcode in set(row) - SUPPORTED:
        losses.add('opcode-' + opcode + '-omitted')
    key = sfz_key(row['key']) if 'key' in row else None
    low = sfz_key(row.get('lokey',str(key if key is not None else 0)))
    high = sfz_key(row.get('hikey',str(key if key is not None else 127)))
    root = sfz_key(row.get('pitch_keycenter',str(key if key is not None else 60)))
    velocity_low = sfz_integer(row.get('lovel','1'),'low velocity',0,127)
    velocity_high = sfz_integer(row.get('hivel','127'),'high velocity',1,127)
    # MIDI velocity zero denotes note-off. No note-on at zero is generated.
    velocity_low = max(1,velocity_low)
    start = sfz_integer(row.get('offset','0'),'sample offset',0,identity.frames-1)
    stop = sfz_integer(row.get('end',str(identity.frames-1)),'inclusive sample end',start,identity.frames-1)+1
    direction = row.get('direction','forward')
    if direction not in ('forward','reverse'):
        raise SequenceError('unsupported SFZ sample direction')
    mode = row.get('loop_mode','no_loop')
    if mode not in ('no_loop','one_shot','loop_continuous','loop_sustain'):
        raise SequenceError('unsupported SFZ loop mode')
    loop = None
    if mode in ('loop_continuous','loop_sustain'):
        # Embedded WAV loop metadata is not inferred. Both points are explicit.
        if not {'loop_start','loop_end'} <= set(row):
            raise SequenceError('SFZ loops require explicit start and end points')
        lo = sfz_integer(row['loop_start'],'loop start',start,stop-2)
        hi = sfz_integer(row['loop_end'],'inclusive loop end',lo+1,stop-1)+1
        release_mode = 'continuous' if mode == 'loop_continuous' else 'exit'
        if release_mode == 'exit':
            losses.add('sustain-loop-exits-at-boundary')
        loop = SampleLoop(lo,hi,release_mode=release_mode)
    elif 'loop_start' in row or 'loop_end' in row:
        losses.add('inactive-loop-points-ignored')
    if mode == 'one_shot':
        losses.add('one-shot-note-off-not-preserved')
    track = sfz_integer(row.get('pitch_keytrack','100'),'pitch key tracking',-1200,1200)
    if track != 100:
        losses.add('nonstandard-pitch-tracking-omitted')
    velocity = sfz_integer(row.get('amp_veltrack','100'),'amplitude velocity tracking',-100,100)
    if velocity not in (0,100):
        losses.add('nonstandard-velocity-tracking-omitted')
        velocity = 100
    tune = sfz_number(row.get('tune','0'),'fine tuning',-1200,1200)
    transpose = sfz_integer(row.get('transpose','0'),'transpose',-127,127)
    gain = 10 ** (sfz_number(row.get('volume','0'),'volume dB',-120,6)/20)
    pan = sfz_number(row.get('pan','0'),'pan',-100,100)/100
    trigger = row.get('trigger','attack')
    if trigger not in ('attack','release'):
        raise SequenceError('unsupported SFZ region trigger')
    release = _frames(row.get('ampeg_release','0'),plan.output_rate,'release')
    if trigger == 'release' and release:
        losses.add('release-trigger-envelope-release-omitted')
        release = 0
    envelope = VoiceEnvelope(_frames(row.get('ampeg_attack','0'),plan.output_rate,'attack'),
        _frames(row.get('ampeg_hold','0'),plan.output_rate,'hold'),
        _frames(row.get('ampeg_decay','0'),plan.output_rate,'decay'),
        sfz_number(row.get('ampeg_sustain','100'),'sustain',0,100)/100,release)
    group = sfz_integer(row.get('group','0'),'exclusive group',0,65535)
    off_by = sfz_integer(row.get('off_by','0'),'off-by group',0,65535)
    off_mode = row.get('off_mode','fast')
    if off_mode not in ('fast','normal'):
        raise SequenceError('unsupported SFZ exclusive cutoff mode')
    choke = None
    if group != off_by:
        losses.add('asymmetric-exclusive-group-omitted')
    elif group:
        choke = f'choke-{group}'
        losses.add('exclusive-cutoff-approximated')
    elif 'off_mode' in row:
        losses.add('inactive-off-mode-ignored')
    length = sfz_integer(row.get('seq_length','1'),'sequence length',1,MAX_INSTRUMENT_ZONES)
    position = sfz_integer(row.get('seq_position','1'),'sequence position',1,length)
    zone = InstrumentZone(f'z-{region.index:04d}',identity.name,start,stop,root,low,high,
        velocity_low,velocity_high,tune+100*transpose,gain,pan,envelope,loop,
        reverse=direction=='reverse',interpolation=plan.interpolation,trigger=trigger,choke_group=choke)
    return ConvertedRegion(region.index,region.line,region.sample,zone,length,position,velocity)


def _round_robin(rows: tuple[ConvertedRegion, ...], groups: Mapping[int,int], losses: set[str]):
    # Within each inheritance group, RR alternatives must have exactly the
    # same key/velocity/trigger coverage and one region at every position.
    # This avoids approximating sparse or overlapping SFZ sequence counters.
    sequences = {}
    for row in rows:
        if row.sequence_length == 1:
            continue
        zone = row.zone
        key = (groups[row.index], zone.key_low, zone.key_high, zone.velocity_low,
               zone.velocity_high, zone.trigger, row.sequence_length)
        sequences.setdefault(key,[]).append(row)
    updated = {}
    for index,(key,alternatives) in enumerate(sorted(sequences.items())):
        length = key[-1]
        if sorted(r.sequence_position for r in alternatives) != list(range(1,length+1)):
            raise SequenceError('SFZ round-robin group must contain every sequence position exactly once')
        for row in alternatives:
            zone = replace(row.zone, name=f'rr-{index:04d}-{row.sequence_position:03d}',alternate_group=f'rr-{index:04d}')
            updated[row.index] = replace(row,zone=zone)
        losses.add('round-robin-counter-approximated')
    return tuple(updated.get(row.index,row) for row in rows)


def import_sfz(data: bytes, plan: SFZImportPlan, sources: Mapping[str, AudioBuffer]) -> SFZImportResult:
    if type(plan) is not SFZImportPlan:
        raise SequenceError('expected SFZ import plan')
    if type(data) is not bytes or sha256(data).hexdigest() != plan.source_sha256:
        raise AudioIntegrityError('SFZ source digest mismatch')
    doc = parse_sfz(data)
    if len(doc.regions) > MAX_INSTRUMENT_ZONES:
        raise AudioLimitError('SFZ exceeds destination program zone budget')
    bindings = {b.token:b.identity for b in plan.bindings}
    if set(bindings) != set(doc.samples):
        raise SequenceError('SFZ bindings must cover exactly the referenced sample tokens')
    identities = plan.identities
    if not isinstance(sources, Mapping) or set(sources) != {i.name for i in identities}:
        raise SequenceError('SFZ PCM bindings must cover exact declared source identities')
    bound = dict(sources)
    for identity in identities:
        identity.verify(bound[identity.name])
    losses = set(BASE_LOSSES)
    for opcode,_ in doc.control_opcodes:
        if opcode != 'default_path':
            losses.add('control-'+opcode+'-omitted')
    rows = tuple(_convert(r,bindings[r.sample],plan,losses) for r in doc.regions)
    rows = _round_robin(rows,{r.index:r.group for r in doc.regions},losses)
    tracking = {r.velocity_tracking for r in rows}
    if len(tracking) > 1:
        # The current velocity law belongs to a program, not each zone.
        losses.add('mixed-velocity-tracking-approximated')
    exponent = 0. if tracking == {0} else 1.
    if len(losses) > MAX_LOSSES:
        raise AudioLimitError('SFZ conversion exceeds acknowledgement budget')
    missing = losses-set(plan.accepted_losses)
    unused = set(plan.accepted_losses)-losses
    if missing:
        raise SequenceError('unacknowledged SFZ conversion losses: '+', '.join(sorted(missing)))
    if unused:
        raise SequenceError('unused SFZ loss acknowledgements: '+', '.join(sorted(unused)))
    bank = InstrumentBank(identities,(InstrumentProgram(plan.program,tuple(r.zone for r in rows),velocity_exponent=exponent),))
    return SFZImportResult(BankSelection(bank,bound),doc.source_sha256,rows,tuple(sorted(losses)))
