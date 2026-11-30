"""Strict JSON transactions for local WAV metadata rewrites."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from .errors import AudioIntegrityError,AudioLimitError
from .sample_instrument_wavmeta import (CuePoint,CueRegion,CueText,WavCueMetadata,WavSamplerMetadata,WavSamplerLoop,
    MAX_ANNOTATIONS,MAX_CUES,MAX_LOOPS,MAX_SAMPLER_DATA,rewrite_wav_metadata)
from .sample_sequence import SequenceError
from .sample_sequence_bundle import _atomic_publish,_read_local_bytes
from .sample_sequence_io import _array,_object
from .sample_sequence_project import _decode,_sha
from .waveio import MAX_WAV_BYTES

FORMAT='sonumio-wav-metadata-edit-v1'
MAX_EDIT_BYTES=2*1024*1024
_HEX=re.compile('[0-9a-f]*\\Z')


def _sampler(raw):
    if raw is None:return None
    fields=set(WavSamplerMetadata.__dataclass_fields__)-{'sampler_data'}
    row=dict(_object(raw,set(),fields|{'sampler_data_hex'},'WAV sampler metadata'))
    rows=_array(row.pop('loops',[]),MAX_LOOPS,'WAV sampler loops')
    loops=tuple(WavSamplerLoop(**_object(r,{'cue_id','mode','start','stop'},{'fraction','play_count'},'WAV sampler loop')) for r in rows)
    data=row.pop('sampler_data_hex','')
    if type(data) is not str or len(data)>2*MAX_SAMPLER_DATA or len(data)%2 or not _HEX.fullmatch(data):
        raise SequenceError('sampler-specific data must be bounded lowercase hexadecimal')
    return WavSamplerMetadata(**row,loops=loops,sampler_data=bytes.fromhex(data))


def _cues(raw):
    if raw is None:return None
    row=_object(raw,set(),{'points','texts','regions'},'WAV cue metadata')
    points=tuple(CuePoint(**_object(p,{'id','frame'},{'position'},'WAV cue point')) for p in _array(row.get('points',[]),MAX_CUES,'cue points'))
    texts=tuple(CueText(**_object(t,{'id','kind','text'},set(),'WAV cue text')) for t in _array(row.get('texts',[]),MAX_ANNOTATIONS,'cue texts'))
    regions=tuple(CueRegion(**_object(r,{'id','frames'},{'purpose','country','language','dialect','codepage','text'},'WAV cue region'))
        for r in _array(row.get('regions',[]),MAX_CUES,'cue regions'))
    return WavCueMetadata(points,texts,regions)


@dataclass(frozen=True,slots=True)
class WavMetadataEdit:
    source_sha256:str
    replace_sampler:bool=False
    sampler:WavSamplerMetadata|None=None
    replace_cues:bool=False
    cues:WavCueMetadata|None=None
    discard_unknown_annotations:bool=False

    def __post_init__(self):
        _sha(self.source_sha256)
        for value in (self.replace_sampler,self.replace_cues,self.discard_unknown_annotations):
            if type(value) is not bool:raise SequenceError('metadata transaction flags must be Boolean')
        if not self.replace_sampler and not self.replace_cues:raise SequenceError('metadata transaction contains no edit')
        if self.sampler is not None and (not self.replace_sampler or type(self.sampler) is not WavSamplerMetadata):
            raise SequenceError('invalid metadata transaction sampler')
        if self.cues is not None and (not self.replace_cues or type(self.cues) is not WavCueMetadata):
            raise SequenceError('invalid metadata transaction cues')
        if self.discard_unknown_annotations and not self.replace_cues:raise SequenceError('discard acknowledgement requires cue replacement')

    def apply(self,data:bytes):
        options={}
        if self.replace_sampler:options['sampler']=self.sampler
        if self.replace_cues:options['cues']=self.cues
        return rewrite_wav_metadata(data,expected_sha256=self.source_sha256,
            discard_unknown_annotations=self.discard_unknown_annotations,**options)


def parse_wav_metadata_edit(data:bytes)->WavMetadataEdit:
    if type(data) is not bytes or not 1<=len(data)<=MAX_EDIT_BYTES:
        raise AudioLimitError('invalid bounded WAV metadata edit JSON')
    row=_object(_decode(data),{'format','source_sha256'},{'sampler','cues','discard_unknown_annotations'},'WAV metadata transaction')
    if row['format']!=FORMAT:raise SequenceError('unsupported WAV metadata transaction format')
    return WavMetadataEdit(row['source_sha256'],'sampler' in row,_sampler(row.get('sampler')),
        'cues' in row,_cues(row.get('cues')),row.get('discard_unknown_annotations',False))


def publish_wav_metadata_edit(source:str|Path,output:str|Path,edit:WavMetadataEdit,*,expected_sha256=None,overwrite=False):
    from .sample_project_cli import _different_destination
    if type(edit) is not WavMetadataEdit:raise SequenceError('expected WAV metadata transaction')
    source=Path(source);output=Path(output)
    _different_destination(output,[source])
    result=edit.apply(_read_local_bytes(source,MAX_WAV_BYTES))
    if expected_sha256 is not None:
        _sha(expected_sha256)
        if result.after.source_sha256!=expected_sha256:raise AudioIntegrityError('WAV metadata output checksum mismatch')
    _atomic_publish(output,result.data,suffix='.wav',overwrite=overwrite)
    return result
