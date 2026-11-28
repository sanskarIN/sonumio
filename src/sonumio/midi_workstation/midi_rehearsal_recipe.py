"""Atomic, source-bound composition of cue, arpeggio and click MIDI operations.

An offline rehearsal recipe operates on one verified original MIDI file.
The stages are deliberately ordered: textual cue edits -> original arpeggio
track -> metronome click track. Every intermediate artifact is constructed
and validated in memory; only the completed result is offered to the caller.

The nested document is strict canonical JSON, with a source SHA256 and an
optional expected output digest. All disabled stages are explicitly null.
The recipe is descriptive source code: never interprets plugin scripts,
network paths, sound banks or untrusted MIDI SysEx as executable actions.
"""
from __future__ import annotations

from dataclasses import asdict,dataclass
from hashlib import sha256 as _sha256

from .contracts import (MidiIntegrityError,MidiLimitError,MidiFormatError,
                         MidiWorkstationError,assert_keys,canonical_json,
                         parse_json,sha256)
from .midi_arpeggio import ArpeggioOptions,arpeggiate_midi
from .midi_click_track import ClickTrackOptions,append_click_track
from .midi_cues import CueEditPlan,decode_cue_plan,encode_cue_plan
from .midi_cues import apply_cue_plan
from .model import MidiFile,MidiSnapshot
from .smf import encode_smf,parse_smf

RECIPE_PROTOCOL='sonumio-original-midi-rehearsal-recipe-v1'
RESULT_PROTOCOL='sonumio-rehearsal-recipe-render-result-v1'
MAX_RECIPE_BYTES=128*1024
MAX_RESULT_BYTES=4*1024*1024


@dataclass(frozen=True,slots=True)
class RehearsalRecipe:
    source_sha256:str
    cues:CueEditPlan|None=None
    arpeggio:ArpeggioOptions|None=None
    click:ClickTrackOptions|None=None
    expected_output_sha256:str|None=None

    def __post_init__(self):
        sha256(self.source_sha256,'rehearsal base source digest')
        if self.cues is None and self.arpeggio is None and self.click is None:
            raise MidiWorkstationError('Rehearsal recipe must contain an enabled stage')
        if self.cues is not None:
            if not isinstance(self.cues,CueEditPlan):
                raise MidiWorkstationError('Cue stage must use typed canonical CueEditPlan')
            if self.cues.source_sha256!=self.source_sha256:
                raise MidiIntegrityError('Cue stage references a different source MIDI revision')
        if self.arpeggio is not None and not isinstance(self.arpeggio,ArpeggioOptions):
            raise MidiWorkstationError('Arpeggio stage must use validated ArpeggioOptions')
        if self.click is not None and not isinstance(self.click,ClickTrackOptions):
            raise MidiWorkstationError('Click stage must use validated ClickTrackOptions')
        if self.expected_output_sha256 is not None:
            sha256(self.expected_output_sha256,'rehearsal final output digest')

    @property
    def sha256(self):return _sha256(encode_rehearsal_recipe(self)).hexdigest()

    @property
    def stages(self):
        return tuple(name for name,config in (
          ('cues',self.cues),('arpeggio',self.arpeggio),('click',self.click))
          if config is not None)

    def as_dict(self):
        return {'protocol':RECIPE_PROTOCOL,'source_sha256':self.source_sha256,
                'cues':None if self.cues is None else self.cues.as_dict(),
                'arpeggio':None if self.arpeggio is None else asdict(self.arpeggio),
                'click':None if self.click is None else asdict(self.click),
                'expected_output_sha256':self.expected_output_sha256}


def encode_rehearsal_recipe(recipe:RehearsalRecipe)->bytes:
    if not isinstance(recipe,RehearsalRecipe):
        raise MidiWorkstationError('Expected typed rehearsal recipe')
    return canonical_json(recipe.as_dict(),limit=MAX_RECIPE_BYTES)


def decode_rehearsal_recipe(raw:bytes)->RehearsalRecipe:
    object_=assert_keys(parse_json(raw,limit=MAX_RECIPE_BYTES),
       {'protocol','source_sha256','cues','arpeggio','click','expected_output_sha256'},
       context='complete rehearsal recipe')
    if object_['protocol']!=RECIPE_PROTOCOL:
        raise MidiFormatError('Unsupported source-pinned rehearsal recipe protocol')
    cues=None
    if object_['cues'] is not None:
        if type(object_['cues']) is not dict:
            raise MidiFormatError('Cue stage requires explicit nested schema object')
        cues=decode_cue_plan(canonical_json(object_['cues'],limit=MAX_RECIPE_BYTES))
    arp=None
    if object_['arpeggio'] is not None:
        kwargs=assert_keys(object_['arpeggio'],set(ArpeggioOptions.__dataclass_fields__),
                           context='rehearsal arpeggio stage')
        arp=ArpeggioOptions(**kwargs)
    click=None
    if object_['click'] is not None:
        kwargs=assert_keys(object_['click'],set(ClickTrackOptions.__dataclass_fields__),
                           context='rehearsal click stage')
        click=ClickTrackOptions(**kwargs)
    recipe=RehearsalRecipe(object_['source_sha256'],cues,arp,click,
                            object_['expected_output_sha256'])
    if encode_rehearsal_recipe(recipe)!=raw:
        raise MidiFormatError('Rehearsal recipe must use canonical JSON')
    return recipe


@dataclass(frozen=True,slots=True)
class RehearsalResult:
    midi:MidiFile
    encoded:bytes
    receipt:dict

    def __post_init__(self):
        if (not isinstance(self.midi,MidiFile) or type(self.encoded) is not bytes
                or type(self.receipt) is not dict):
            raise MidiWorkstationError('Invalid completed rehearsal composition')
        if self.receipt.get('output_sha256')!=_sha256(self.encoded).hexdigest():
            raise MidiIntegrityError('Rehearsal result SHA256 does not match encoded MIDI')


def _snapshot(raw:bytes)->MidiSnapshot:
    if type(raw) is not bytes or len(raw)>MAX_RESULT_BYTES:
        raise MidiLimitError('Intermediate MIDI exceeds rehearsable source byte budget')
    return parse_smf(raw)


def rehearse_midi(source:MidiSnapshot,recipe:RehearsalRecipe)->RehearsalResult:
    if not isinstance(source,MidiSnapshot) or not isinstance(recipe,RehearsalRecipe):
        raise MidiWorkstationError('Expected verified rehearsal MIDI source and recipe')
    if source.sha256!=recipe.source_sha256:
        raise MidiIntegrityError('Rehearsal recipe references stale MIDI source')
    before=encode_smf(source.midi)
    # Preserve the original descriptor SHA on the first stage. Canonical
    # re-encoding can differ from an input using legal running status, so
    # source-pinned cue edits must see the exact original snapshot identity.
    current=source
    history=[]
    for stage in recipe.stages:
        if stage=='cues':
            result,details=apply_cue_plan(current,recipe.cues)
            raw=result.encoded
        elif stage=='arpeggio':
            result=arpeggiate_midi(current,recipe.arpeggio)
            raw=result.encoded
            details=result.receipt.as_dict()
        elif stage=='click':
            result=append_click_track(current,recipe.click)
            raw=result.encoded
            details=result.receipt.as_dict()
        else:
            raise MidiWorkstationError('Unrecognized local rehearsal stage')
        current=_snapshot(raw)
        if current.midi!=result.midi:
            raise MidiIntegrityError('Rehearsal stage differs after serialized parse')
        history.append({'stage':stage,'source_sha256':details.get('source_sha256'),
           'output_sha256':current.sha256,
           'output_bytes':len(raw),'details':details})
    if before!=encode_smf(source.midi):
        raise MidiIntegrityError('Rehearsal transaction mutated the original source')
    if recipe.expected_output_sha256 is not None and current.sha256!=recipe.expected_output_sha256:
        raise MidiIntegrityError('Completed rehearsal output differs from expected SHA256')
    if len(current.midi.tracks)!=len(source.midi.tracks)+int(recipe.arpeggio is not None)+int(recipe.click is not None):
        raise MidiIntegrityError('Rehearsal stage unexpectedly changed track geometry')
    receipt={'protocol':RESULT_PROTOCOL,'source_sha256':source.sha256,
             'recipe_sha256':recipe.sha256,
             'output_sha256':current.sha256,'output_bytes':len(raw),
             'stages':history,'original_tracks':len(source.midi.tracks),
             'final_tracks':len(current.midi.tracks),
             'source_files_modified':False,
             'partial_results_published':False,
             'hardware_midi_output':False,'model_inference':False}
    return RehearsalResult(current.midi,raw,receipt)
