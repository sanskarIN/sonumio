"""Atomic, digest-chained MIDI workstation transactions.

Combine independent conductor, automation, recorded-take and clip-paste
operations into one all-or-nothing MIDI result. Every stage is pinned to
its EXACT previous verified bytes. There is no automatic digest rebinding,
because rebinding could replay an edit on unintended media. This helps
reproduce offline composition workflows without hidden filesystem writes.

All steps render to memory; no output is published until all pass. The
stage receipt exposes inputs/outputs, the action digest and contribution
counts without claiming that arbitrary external MIDI equipment or sound
banks will interpret the output identically. The local CLI uses the existing
atomic no-clobber publisher as the only durable write operation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256 as _sha256
import re

from .contracts import (
    MAX_MIDI_BYTES, MidiFormatError, MidiIntegrityError, MidiLimitError,
    MidiWorkstationError, assert_keys, canonical_json, integer, parse_json,
    sha256,
)
from .model import MidiFile, MidiSnapshot
from .smf import encode_smf, parse_smf

PROTOCOL='sonumio-source-pinned-midi-transaction-v1'
MAX_STEPS=16
MAX_PLAN_BYTES=2*1024*1024
MAX_STEP_PAYLOAD_BYTES=1024*1024
LABEL_RE=re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z')
_TYPES=frozenset(('conductor','automation','take','clip_paste'))


@dataclass(frozen=True,slots=True)
class TransactionStep:
    label:str
    kind:str
    source_sha256:str
    payload:bytes
    expected_output_sha256:str|None=None
    placement:dict|None=None

    def __post_init__(self):
        if type(self.label) is not str or LABEL_RE.fullmatch(self.label) is None:
            raise MidiWorkstationError('Transaction step label must be a portable identifier')
        if self.kind not in _TYPES:
            raise MidiWorkstationError('Unknown offline MIDI transaction operation')
        sha256(self.source_sha256,'transaction step source SHA256')
        if self.expected_output_sha256 is not None:
            sha256(self.expected_output_sha256,'transaction expected output SHA256')
        if type(self.payload) is not bytes or not 1<=len(self.payload)<=MAX_STEP_PAYLOAD_BYTES:
            raise MidiLimitError('Transaction payload bytes exceed bounded stage limit')
        if self.kind=='clip_paste':
            if type(self.placement) is not dict:
                raise MidiWorkstationError('Clip paste step requires explicit target placement')
            required={'target_sha256','track','channel','tick','repeats','transpose',
                      'velocity_percent','policy','clip_velocity'}
            if set(self.placement)!=required:
                raise MidiFormatError('Clip placement must declare exact schema')
            if self.placement['target_sha256'] != self.source_sha256:
                raise MidiIntegrityError('Clip paste placement pins the wrong transaction input')
            from .midi_regions import MidiRegionPasteOptions
            MidiRegionPasteOptions(**self.placement)
        elif self.placement is not None:
            raise MidiFormatError('Non-paste transaction step cannot carry MIDI placement')

    def as_dict(self):
        return {'label':self.label,'kind':self.kind,
                'source_sha256':self.source_sha256,
                'payload_hex':self.payload.hex(),
                'expected_output_sha256':self.expected_output_sha256,
                'placement':self.placement}

    @property
    def sha256(self):return _sha256(canonical_json(self.as_dict(),limit=MAX_PLAN_BYTES)).hexdigest()


@dataclass(frozen=True,slots=True)
class MidiTransactionPlan:
    source_sha256:str
    steps:tuple[TransactionStep,...]
    expected_result_sha256:str|None=None

    def __post_init__(self):
        sha256(self.source_sha256,'transaction starting source revision')
        if (type(self.steps) is not tuple or not 1<=len(self.steps)<=MAX_STEPS
                or any(not isinstance(step,TransactionStep) for step in self.steps)):
            raise MidiWorkstationError('MIDI transaction requires 1..16 typed steps')
        labels=[step.label for step in self.steps]
        if len(labels)!=len(set(labels)):
            raise MidiFormatError('Transaction step names must be unique')
        if self.steps[0].source_sha256!=self.source_sha256:
            raise MidiIntegrityError('First transaction action must pin original source')
        if self.expected_result_sha256 is not None:
            sha256(self.expected_result_sha256,'transaction expected final SHA256')

    def as_dict(self):
        return {'protocol':PROTOCOL,'source_sha256':self.source_sha256,
                'steps':[step.as_dict() for step in self.steps],
                'expected_result_sha256':self.expected_result_sha256}

    @property
    def sha256(self):return _sha256(encode_transaction_plan(self)).hexdigest()


def encode_transaction_plan(plan:MidiTransactionPlan)->bytes:
    if not isinstance(plan,MidiTransactionPlan):
        raise MidiWorkstationError('Expected typed MIDI transaction plan')
    return canonical_json(plan.as_dict(),limit=MAX_PLAN_BYTES)


def decode_transaction_plan(raw:bytes,*,require_canonical=True)->MidiTransactionPlan:
    obj=parse_json(raw,limit=MAX_PLAN_BYTES)
    attrs=assert_keys(obj,{'protocol','source_sha256','steps','expected_result_sha256'},
                      context='MIDI transaction plan')
    if attrs['protocol']!=PROTOCOL:
        raise MidiFormatError('Unknown MIDI transaction version')
    steps=attrs['steps']
    if type(steps) is not list or not 1<=len(steps)<=MAX_STEPS:
        raise MidiFormatError('MIDI transaction steps violate count budget')
    parsed=[]
    for step in steps:
        row=assert_keys(step,{'label','kind','source_sha256','payload_hex',
                             'expected_output_sha256','placement'},
                        context='MIDI transaction operation')
        hx=row['payload_hex']
        if (type(hx) is not str or not 2<=len(hx)<=MAX_STEP_PAYLOAD_BYTES*2
                or len(hx)%2 or any(ch not in '0123456789abcdef' for ch in hx)):
            raise MidiFormatError('Transaction stage payload requires lowercase bounded hex')
        parsed.append(TransactionStep(row['label'],row['kind'],row['source_sha256'],
                      bytes.fromhex(hx),row['expected_output_sha256'],row['placement']))
    plan=MidiTransactionPlan(attrs['source_sha256'],tuple(parsed),attrs['expected_result_sha256'])
    if type(require_canonical) is not bool:
        raise MidiWorkstationError('Transaction canonical option must be boolean')
    if require_canonical and encode_transaction_plan(plan)!=raw:
        raise MidiFormatError('Transaction document must be canonical JSON')
    return plan


@dataclass(frozen=True,slots=True)
class TransactionStageReceipt:
    label:str
    kind:str
    input_sha256:str
    action_sha256:str
    output_sha256:str
    output_bytes:int
    track_count:int
    event_count:int
    stage_report:dict

    def as_dict(self):return asdict(self)


@dataclass(frozen=True,slots=True)
class MidiTransactionReceipt:
    original_source_sha256:str
    transaction_plan_sha256:str
    output_sha256:str
    output_bytes:int
    stages:tuple[TransactionStageReceipt,...]
    protocol:str='sonumio-midi-atomic-transaction-receipt-v1'

    def __post_init__(self):
        if not self.stages:
            raise MidiWorkstationError('Empty MIDI transaction receipt')
        if self.stages[0].input_sha256!=self.original_source_sha256:
            raise MidiIntegrityError('Transaction receipt omits source identity')
        if self.stages[-1].output_sha256!=self.output_sha256:
            raise MidiIntegrityError('Transaction receipt ends on different output')
        for previous,current in zip(self.stages,self.stages[1:]):
            if previous.output_sha256!=current.input_sha256:
                raise MidiIntegrityError('MIDI transaction receipt stage chain broken')

    def as_dict(self):
        return {'protocol':self.protocol,
                'original_source_sha256':self.original_source_sha256,
                'transaction_plan_sha256':self.transaction_plan_sha256,
                'output_sha256':self.output_sha256,
                'output_bytes':self.output_bytes,
                'stages':[r.as_dict() for r in self.stages],
                'original_source_modified':False,
                'intermediate_file_artifacts_published':False,
                'remote_publication':False,
                'trained_model_inference':False}


@dataclass(frozen=True,slots=True)
class MidiTransactionResult:
    midi:MidiFile
    binary:bytes
    receipt:MidiTransactionReceipt

    def __post_init__(self):
        if not isinstance(self.midi,MidiFile) or type(self.binary) is not bytes:
            raise MidiWorkstationError('Transaction result requires typed MIDI and bytes')
        if _sha256(self.binary).hexdigest()!=self.receipt.output_sha256:
            raise MidiIntegrityError('Transaction final bytes fail receipt verification')


def _execute(current:MidiSnapshot,step:TransactionStep):
    if step.kind=='conductor':
        from .midi_conductor import decode_conductor_plan,edit_conductor
        plan=decode_conductor_plan(step.payload)
        result=edit_conductor(current,plan)
        return result.midi,result.raw,result.receipt.as_dict()
    if step.kind=='automation':
        from .automation_lanes import decode_automation_plan
        from .automation_render import apply_automation
        plan=decode_automation_plan(step.payload)
        result=apply_automation(current,plan)
        return result.midi,result.binary,result.report.as_dict()
    if step.kind=='take':
        from .midi_take import decode_take,import_take
        plan=decode_take(step.payload)
        result=import_take(current,plan)
        return result.midi,result.encoded,result.receipt.as_dict()
    from .midi_regions import decode_region,MidiRegionPasteOptions,paste_midi_region
    region=decode_region(step.payload)
    settings=MidiRegionPasteOptions(**step.placement)
    result=paste_midi_region(current,region,settings)
    return result.midi,result.encoded,result.receipt.as_dict()


def run_midi_transaction(source:MidiSnapshot,plan:MidiTransactionPlan)->MidiTransactionResult:
    """Run all typed stages in memory; never publish a partial revision."""
    if not isinstance(source,MidiSnapshot) or not isinstance(plan,MidiTransactionPlan):
        raise MidiWorkstationError('Expected verified MIDI source and transaction')
    if source.sha256!=plan.source_sha256:
        raise MidiIntegrityError('Transaction is stale relative to source MIDI')
    current=source
    records=[]
    for step in plan.steps:
        if current.sha256!=step.source_sha256:
            raise MidiIntegrityError('MIDI transaction stage source digest does not match prior output')
        output,content,report=_execute(current,step)
        if not isinstance(output,MidiFile) or type(content) is not bytes:
            raise MidiWorkstationError('MIDI transaction stage returned invalid result')
        if len(content)>MAX_MIDI_BYTES:
            raise MidiLimitError('Transaction stage output exceeds MIDI byte cap')
        verified=parse_smf(content)
        if verified.midi!=output:
            raise MidiIntegrityError('Transaction stage changed during encode/decode replay')
        if step.expected_output_sha256 is not None and verified.sha256!=step.expected_output_sha256:
            raise MidiIntegrityError('MIDI transaction output differs from stage pin')
        current=verified
        records.append(TransactionStageReceipt(step.label,step.kind,
                step.source_sha256,step.sha256,current.sha256,len(content),
                len(current.midi.tracks),sum(len(t.events) for t in current.midi.tracks),report))
    if plan.expected_result_sha256 is not None and current.sha256!=plan.expected_result_sha256:
        raise MidiIntegrityError('MIDI transaction final output differs from pinned result')
    binary=encode_smf(current.midi)
    if _sha256(binary).hexdigest()!=current.sha256:
        raise MidiIntegrityError('Transaction binary serialization changed at final verification')
    receipt=MidiTransactionReceipt(source.sha256,plan.sha256,
             current.sha256,len(binary),tuple(records))
    return MidiTransactionResult(current.midi,binary,receipt)
