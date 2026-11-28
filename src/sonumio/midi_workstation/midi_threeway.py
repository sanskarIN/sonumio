"""Conflict-aware three-way MIDI merge directly from complete branch files.

Unlike merging two opaque byte files, this operation compiles two exact
original-index event patches against the same pinned base. It detects when
two branches update the same base event or write incompatible messages at
an insertion anchor, and refuses those merges without a success artifact.

All generated changes are replayed through Sonumio's existing strict MIDI
semantic validator before an immutable output is exposed to publication.
The merge does not claim to resolve sound-bank or controller semantics.
"""
from __future__ import annotations

from dataclasses import asdict,dataclass,replace
from hashlib import sha256 as _sha256

from .contracts import MidiIntegrityError,MidiWorkstationError,integer
from .midi_event_patch import (
    MidiEventPatch,EventPatchOperation,merge_event_patches,apply_event_patch,
    event_sha,
)
from .midi_semantic_diff import SemanticDiffOptions,semantic_diff
from .model import MidiFile,MidiSnapshot
from .smf import encode_smf,parse_smf

PROTOCOL='sonumio-source-pinned-midi-threeway-v1'


@dataclass(frozen=True,slots=True)
class ThreeWayOptions:
    diff:SemanticDiffOptions=SemanticDiffOptions()
    deduplicate_identical_edits:bool=True
    maximum_combined_operations:int=1024

    def __post_init__(self):
        if not isinstance(self.diff,SemanticDiffOptions):
            raise MidiWorkstationError('Three-way merge requires semantic diff policies')
        if type(self.deduplicate_identical_edits) is not bool:
            raise MidiWorkstationError('Identical-edit deduplication flag must be bool')
        integer(self.maximum_combined_operations,'threeway event budget',1,1024)


@dataclass(frozen=True,slots=True)
class ThreeWayReport:
    source_sha256:str
    left_sha256:str
    right_sha256:str
    output_sha256:str
    applied_left_operations:int
    applied_right_operations:int
    shared_identical_operations:int
    applied_total_operations:int
    affected_tracks:tuple[int,...]
    output_bytes:int
    left_unchanged:bool
    right_unchanged:bool
    protocol:str=PROTOCOL

    def as_dict(self):return {**asdict(self),
         'source_modified':False,'left_modified':False,'right_modified':False,
         'source_indexes_used':True,'automatic_conflict_resolution_claimed':False,
         'trained_model_inference':False,'external_hardware_used':False}


@dataclass(frozen=True,slots=True)
class ThreeWayResult:
    midi:MidiFile
    encoded:bytes
    report:ThreeWayReport

    def __post_init__(self):
        if not isinstance(self.midi,MidiFile) or type(self.encoded) is not bytes:
            raise MidiWorkstationError('Invalid MIDI three-way result')
        if _sha256(self.encoded).hexdigest()!=self.report.output_sha256:
            raise MidiIntegrityError('MIDI three-way merge digest mismatch')


def _branch_patch(base:MidiSnapshot,other:MidiSnapshot,policy:SemanticDiffOptions):
    if base.midi==other.midi:
        return None
    generated=semantic_diff(base,other,policy)
    # The branch's individual output SHA is not the merged output SHA. Remove
    # only the target pin, retaining original-index expected-event checks.
    return replace(generated.patch,expected_output_sha256=None)


def _dedupe_independent(left:MidiEventPatch,right:MidiEventPatch,enabled:bool):
    if not enabled:return left,right,0
    l={}
    for operation in left.operations:
        l[(operation.track,operation.index,operation.action,
           operation.insert_order)]=operation
    right_unique=[]
    common=0
    for operation in right.operations:
        key=(operation.track,operation.index,operation.action,
             operation.insert_order)
        other=l.get(key)
        if other is not None and other==operation:
            common+=1
        else:
            right_unique.append(operation)
    if not common:
        return left,right,0
    if not right_unique:
        # MidiEventPatch intentionally disallows an empty operation tuple.
        # All changes are already present in the left branch; keep only it.
        return left,None,common
    return left,replace(right,operations=tuple(right_unique)),common


def merge_midi_revisions(base:MidiSnapshot,left:MidiSnapshot,right:MidiSnapshot,
                         options:ThreeWayOptions=ThreeWayOptions())->ThreeWayResult:
    if (not isinstance(base,MidiSnapshot) or not isinstance(left,MidiSnapshot)
            or not isinstance(right,MidiSnapshot) or not isinstance(options,ThreeWayOptions)):
        raise MidiWorkstationError('Expected three verified MIDI sources and merge policies')
    if base.midi.format!=left.midi.format or base.midi.format!=right.midi.format:
        raise MidiWorkstationError('Three-way merge requires matching MIDI formats')
    if base.midi.division!=left.midi.division or base.midi.division!=right.midi.division:
        raise MidiWorkstationError('Three-way merge requires matching source time divisions')
    if (len(base.midi.tracks)!=len(left.midi.tracks)
            or len(base.midi.tracks)!=len(right.midi.tracks)):
        raise MidiWorkstationError('Three-way merge cannot implicitly add or remove tracks')
    first=_branch_patch(base,left,options.diff)
    second=_branch_patch(base,right,options.diff)
    if first is None and second is None:
        raise MidiWorkstationError('Both branches are identical to the original MIDI')
    left_count=len(first.operations) if first is not None else 0
    right_count=len(second.operations) if second is not None else 0
    shared=0
    if first is None:combined=second
    elif second is None:combined=first
    else:
        first,second,shared=_dedupe_independent(first,second,
                                        options.deduplicate_identical_edits)
        if second is None:
            combined=first
        else:
            combined=merge_event_patches(first,second)
    if len(combined.operations)>options.maximum_combined_operations:
        from .contracts import MidiLimitError
        raise MidiLimitError('Concurrent MIDI edit budget exceeded')
    result=apply_event_patch(base,combined)
    output_sha=_sha256(result.encoded).hexdigest()
    if parse_smf(result.encoded).midi!=result.midi:
        raise MidiIntegrityError('Threeway result changes after binary replay')
    report=ThreeWayReport(base.sha256,left.sha256,right.sha256,output_sha,
         left_count,right_count,shared,len(combined.operations),
         result.receipt.affected_tracks,len(result.encoded),
         base.midi==left.midi,base.midi==right.midi)
    return ThreeWayResult(result.midi,result.encoded,report)
