"""Generate source-pinned semantic edit patches from two MIDI revisions.

Both inputs are parsed Standard MIDI Files with identical header format,
division, track count and track end ticks. The result is a bounded original-
event-index patch; it never rewrites the musical clock implicitly. Patched
MIDI must reproduce the target's *typed* events and canonical SMF bytes,
including all channel, meta and SysEx payloads. A mismatch is rejected,
not silently represented as an approximate diff.
"""
from __future__ import annotations

from dataclasses import asdict,dataclass
from difflib import SequenceMatcher
from hashlib import sha256 as _sha256

from .contracts import (
    MidiIntegrityError,MidiLimitError,MidiWorkstationError,integer,
)
from .model import MidiSnapshot
from .smf import encode_smf
from .midi_event_patch import (
    EventPatchOperation,MidiEventPatch,apply_event_patch,event_sha,
    MAX_EVENT_OPERATIONS,
)

MAX_DIFF_EVENTS_PER_TRACK=4096
MAX_DIFF_TOTAL_EVENTS=24000
MAX_DIFF_TRACKS=64


@dataclass(frozen=True,slots=True)
class SemanticDiffOptions:
    allow_conductor_edits:bool=False
    allow_stateful_controller_edits:bool=False
    allow_sysex_edits:bool=False
    maximum_operations:int=MAX_EVENT_OPERATIONS

    def __post_init__(self):
        for field in ('allow_conductor_edits','allow_stateful_controller_edits','allow_sysex_edits'):
            if type(getattr(self,field)) is not bool:
                raise MidiWorkstationError('Diff authorization flags must be boolean')
        integer(self.maximum_operations,'maximum semantic diff operations',1,MAX_EVENT_OPERATIONS)


@dataclass(frozen=True,slots=True)
class SemanticDiffReport:
    base_sha256:str
    target_sha256:str
    base_canonical_sha256:str
    target_canonical_sha256:str
    patch_sha256:str
    added_events:int
    removed_events:int
    replaced_events:int
    changed_tracks:tuple[int,...]
    resulting_notes:int
    similarity_ratio:float
    protocol:str='sonumio-source-pinned-midi-semantic-diff-v1'

    def as_dict(self):return {**asdict(self),
           'model_inference':False,
           'source_files_modified':False,
           'hardware_output':False,
           'lossless_typed_midi_replay_verified':True,
           'performance_grade_assigned':False}


@dataclass(frozen=True,slots=True)
class SemanticDiffResult:
    patch:MidiEventPatch
    report:SemanticDiffReport

    def __post_init__(self):
        if not isinstance(self.patch,MidiEventPatch):
            raise MidiWorkstationError('Semantic diff result requires canonical patch')
        if self.patch.sha256!=self.report.patch_sha256:
            raise MidiIntegrityError('Generated semantic patch identity mismatch')


def _messages(snapshot:MidiSnapshot,track:int):
    messages=snapshot.midi.tracks[track].events[:-1]
    if len(messages)>MAX_DIFF_EVENTS_PER_TRACK:
        raise MidiLimitError('Track exceeds bounded source MIDI semantic diff size')
    return messages


def _diff_operations(source:MidiSnapshot,target:MidiSnapshot,limit:int):
    operations=[]
    changed=set()
    similarity_sum=0.
    similarity_weight=0
    for track_index in range(len(source.midi.tracks)):
        before=_messages(source,track_index)
        after=_messages(target,track_index)
        # Tuple equality hashes immutable event data; SequenceMatcher does not
        # need to materialize textual or mutable event representations.
        matcher=SequenceMatcher(None,before,after,autojunk=False)
        similarity_sum+=matcher.ratio()*max(len(before),len(after),1)
        similarity_weight+=max(len(before),len(after),1)
        for opcode,i1,i2,j1,j2 in matcher.get_opcodes():
            if opcode=='equal':continue
            changed.add(track_index)
            if opcode=='replace':
                overlap=min(i2-i1,j2-j1)
                for i in range(overlap):
                    old=before[i1+i]
                    new=after[j1+i]
                    operations.append(EventPatchOperation(track_index,i1+i,'replace',
                                      event_sha(old),new))
                i1+=overlap;j1+=overlap
            for i in range(i1,i2):
                operations.append(EventPatchOperation(track_index,i,'remove',
                                  event_sha(before[i])))
            for serial,j in enumerate(range(j1,j2)):
                operations.append(EventPatchOperation(track_index,i1,'insert',
                                  None,after[j],serial))
            if len(operations)>limit:
                raise MidiLimitError('Semantic revision diff exceeds operation budget')
    operations.sort(key=lambda op:op.identity)
    return tuple(operations),tuple(sorted(changed)),similarity_sum/max(1,similarity_weight)


def semantic_diff(source:MidiSnapshot,target:MidiSnapshot,
                 options:SemanticDiffOptions=SemanticDiffOptions())->SemanticDiffResult:
    if (not isinstance(source,MidiSnapshot) or not isinstance(target,MidiSnapshot)
            or not isinstance(options,SemanticDiffOptions)):
        raise MidiWorkstationError('Expected two typed source snapshots and diff settings')
    a,b=source.midi,target.midi
    if a.format!=b.format or a.division!=b.division or len(a.tracks)!=len(b.tracks):
        raise MidiWorkstationError('Semantic event diff requires matching MIDI format, division and tracks')
    if any(x.end!=y.end for x,y in zip(a.tracks,b.tracks)):
        raise MidiWorkstationError('Track duration changes require an explicit clock/region workflow')
    total=sum(len(t.events) for t in (*a.tracks,*b.tracks))
    if total>MAX_DIFF_TOTAL_EVENTS:
        raise MidiLimitError('Semantic diff source and target exceed bounded event budget')
    ops,changed,similarity=_diff_operations(source,target,options.maximum_operations)
    if not ops:
        raise MidiWorkstationError('Source and target have identical typed MIDI event sequences')
    target_bytes=encode_smf(target.midi)
    patch=MidiEventPatch(source.sha256,ops,
         options.allow_conductor_edits,options.allow_stateful_controller_edits,
         options.allow_sysex_edits,_sha256(target_bytes).hexdigest())
    replay=apply_event_patch(source,patch)
    if replay.midi!=target.midi or replay.encoded!=target_bytes:
        raise MidiIntegrityError('Semantic diff cannot exactly reproduce target MIDI events')
    report=SemanticDiffReport(source.sha256,target.sha256,
        _sha256(encode_smf(a)).hexdigest(),_sha256(target_bytes).hexdigest(),
        patch.sha256,sum(x.action=='insert' for x in ops),
        sum(x.action=='remove' for x in ops),sum(x.action=='replace' for x in ops),
        changed,replay.receipt.output_notes,similarity)
    return SemanticDiffResult(patch,report)
