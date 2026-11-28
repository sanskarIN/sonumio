"""Content-addressed, portable, deterministic MIDI workstation library packs.

An immutable library is a single stored ZIP with a SHA-256-pinned canonical
manifest and explicit, strictly typed members. Supported assets are original
MIDI and the workstation's canonical score, clip, automation, conductor,
recording-take and transaction documents. It deliberately rejects arbitrary
file extensions, executable payloads, dangerous member paths, symlinks,
compressed members and noncanonical archive bytes.

A verifier NEVER extracts entries to disk. A caller may separately publish
one fully verified selected asset to an explicit local destination using the
existing no-clobber publisher. The hashes establish byte identity only; they
do not authenticate the claimed author, licenses or training permissions.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256 as _sha256
from io import BytesIO
import re
import zipfile

from .contracts import (
    MidiFormatError,MidiIntegrityError,MidiLimitError,MidiWorkstationError,
    assert_keys,canonical_json,integer,parse_json,sha256,
)
from .smf import parse_smf

PROTOCOL='sonumio-original-midi-library-v1'
MAX_LIBRARY_BYTES=4*1024*1024
MAX_ITEM_BYTES=3*1024*1024
MAX_MANIFEST_BYTES=16384
MAX_MEMBERS=32
FIXED_ZIP_TIME=(1980,1,1,0,0,0)
IDENTIFIER_RE=re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z')
EXTENSIONS={'midi':'.mid','score':'.json','clip':'.json',
            'automation':'.json','conductor':'.json',
            'take':'.json','transaction':'.json'}


@dataclass(frozen=True,slots=True)
class LibraryItem:
    identifier:str
    kind:str
    content:bytes

    def __post_init__(self):
        if type(self.identifier) is not str or IDENTIFIER_RE.fullmatch(self.identifier) is None:
            raise MidiFormatError('Library item identifier must be a portable simple name')
        if self.kind not in EXTENSIONS:
            raise MidiFormatError('Unrecognized MIDI workstation asset kind')
        if type(self.content) is not bytes or not 1<=len(self.content)<=MAX_ITEM_BYTES:
            raise MidiLimitError('Library asset exceeds size budget')
        validate_library_item(self.kind,self.content)

    @property
    def member(self):return self.kind+'/'+self.identifier+EXTENSIONS[self.kind]

    @property
    def sha256(self):return _sha256(self.content).hexdigest()

    def manifest_row(self):
        return {'identifier':self.identifier,'kind':self.kind,
                'member':self.member,'sha256':self.sha256,
                'bytes':len(self.content)}


@dataclass(frozen=True,slots=True)
class LibraryInspection:
    library_sha256:str
    library_bytes:int
    manifest_sha256:str
    member_count:int
    members:tuple[dict,...]
    protocol:str='sonumio-verified-midi-library-v1'

    def as_dict(self):
        return {'protocol':self.protocol,
                'library_sha256':self.library_sha256,
                'library_bytes':self.library_bytes,
                'manifest_sha256':self.manifest_sha256,
                'member_count':self.member_count,
                'members':[dict(row) for row in self.members],
                'remote_publication':False,'member_paths_extracted':False,
                'signature_verified':False,'trained_model_inference':False}


@dataclass(frozen=True,slots=True)
class LibrarySelection:
    identifier:str
    kind:str
    content:bytes
    library_sha256:str
    member_sha256:str

    def __post_init__(self):
        if _sha256(self.content).hexdigest()!=self.member_sha256:
            raise MidiIntegrityError('Selected library content differs from member SHA256')

    @property
    def file_extension(self):return EXTENSIONS[self.kind]

    def as_dict(self):
        return {'protocol':'sonumio-midi-library-selection-v1',
                'identifier':self.identifier,'kind':self.kind,
                'library_sha256':self.library_sha256,
                'member_sha256':self.member_sha256,
                'bytes':len(self.content),'member_extracted':False,
                'source_modified':False,'remote_publication':False}


def validate_library_item(kind:str,raw:bytes):
    if kind not in EXTENSIONS or type(raw) is not bytes:
        raise MidiFormatError('Library member type is unknown')
    if not 1<=len(raw)<=MAX_ITEM_BYTES:
        raise MidiLimitError('Library member exceeds bounded byte count')
    if kind=='midi':
        # Retain the genuine original bytes, including its use of running
        # status. Parsing verifies valid MIDI but does not rewrite content.
        parse_smf(raw)
        return
    if kind=='score':
        from .score_io import decode_score,encode_score
        obj=decode_score(raw)
        if encode_score(obj)!=raw:
            raise MidiFormatError('Library score must use canonical JSON')
        return
    if kind=='clip':
        from .midi_regions import decode_region
        decode_region(raw)
        return
    if kind=='automation':
        from .automation_lanes import decode_automation_plan
        decode_automation_plan(raw)
        return
    if kind=='conductor':
        from .midi_conductor import decode_conductor_plan
        decode_conductor_plan(raw)
        return
    if kind=='take':
        from .midi_take import decode_take
        decode_take(raw)
        return
    from .midi_transaction import decode_transaction_plan
    decode_transaction_plan(raw)


def _info(path):
    info=zipfile.ZipInfo(path,date_time=FIXED_ZIP_TIME)
    info.create_system=3
    info.external_attr=0o100644 << 16
    info.compress_type=zipfile.ZIP_STORED
    info.extra=b''
    info.comment=b''
    return info


def _zip(manifest:bytes,items:tuple[LibraryItem,...])->bytes:
    if type(manifest) is not bytes or not 1<=len(manifest)<=MAX_MANIFEST_BYTES:
        raise MidiLimitError('MIDI library manifest exceeds byte budget')
    memory=BytesIO()
    with zipfile.ZipFile(memory,'w',compression=zipfile.ZIP_STORED,
                         allowZip64=False) as archive:
        archive.writestr(_info('manifest.json'),manifest)
        for item in items:
            archive.writestr(_info(item.member),item.content)
    data=memory.getvalue()
    if len(data)>MAX_LIBRARY_BYTES:
        raise MidiLimitError('MIDI library exceeds archive byte limit')
    return data


def _canonical_items(items):
    if (type(items) is not tuple or not 1<=len(items)<=MAX_MEMBERS
            or any(not isinstance(item,LibraryItem) for item in items)):
        raise MidiWorkstationError('Library needs 1..32 validated typed assets')
    members=[item.member for item in items]
    if members!=sorted(set(members)):
        raise MidiFormatError('Library members must be unique, canonically sorted')
    total=sum(len(item.content) for item in items)
    if total+MAX_MANIFEST_BYTES>MAX_LIBRARY_BYTES:
        raise MidiLimitError('Library members exceed conservative byte budget')
    return items


def encode_library(items:tuple[LibraryItem,...])->tuple[bytes,LibraryInspection]:
    items=_canonical_items(items)
    manifest=canonical_json({'protocol':PROTOCOL,
                             'items':[item.manifest_row() for item in items]},
                            limit=MAX_MANIFEST_BYTES)
    body=_zip(manifest,items)
    inspection=verify_library(body)
    return body,inspection


def _read_library(raw:bytes):
    if type(raw) is not bytes or not 100<=len(raw)<=MAX_LIBRARY_BYTES:
        raise MidiLimitError('MIDI library outside bounded archive byte range')
    try:
        with zipfile.ZipFile(BytesIO(raw),'r') as archive:
            if archive.comment:
                raise MidiFormatError('MIDI library ZIP comments are forbidden')
            entries=archive.infolist()
            if not 2<=len(entries)<=MAX_MEMBERS+1:
                raise MidiLimitError('MIDI library member count exceeds policy')
            if entries[0].filename!='manifest.json':
                raise MidiFormatError('MIDI library manifest must be first entry')
            names=[e.filename for e in entries]
            if len(names)!=len(set(names)):
                raise MidiFormatError('Duplicate member name in MIDI library')
            if names[1:]!=sorted(names[1:]):
                raise MidiFormatError('Library members must be sorted')
            items=[]
            for entry in entries:
                if (entry.flag_bits!=0 or entry.compress_type!=zipfile.ZIP_STORED
                        or entry.file_size!=entry.compress_size
                        or entry.file_size>MAX_ITEM_BYTES
                        or entry.extra or entry.comment or entry.is_dir()
                        or entry.date_time!=FIXED_ZIP_TIME
                        or entry.create_system!=3
                        or (entry.external_attr>>16)!=0o100644):
                    raise MidiFormatError('Noncanonical MIDI library ZIP entry attributes')
                if entry.filename!='manifest.json' and not _member_name_valid(entry.filename):
                    raise MidiFormatError('Unsafe MIDI library member path')
                limit=MAX_MANIFEST_BYTES if entry.filename=='manifest.json' else MAX_ITEM_BYTES
                if entry.file_size>limit:
                    raise MidiLimitError('MIDI archive member length exceeds limit')
                with archive.open(entry,'r') as stream:
                    value=stream.read(limit+1)
                    if len(value)!=entry.file_size or stream.read(1):
                        raise MidiIntegrityError('MIDI archive member byte count mismatch')
                items.append((entry.filename,value))
    except (zipfile.BadZipFile,zipfile.LargeZipFile,EOFError,RuntimeError,
            NotImplementedError,OverflowError) as exc:
        raise MidiFormatError('Malformed or unsupported MIDI library ZIP') from exc
    return items[0][1],tuple(items[1:])


def _member_name_valid(value):
    if type(value) is not str or value.count('/')!=1:return False
    kind,tail=value.split('/')
    if kind not in EXTENSIONS or not tail.endswith(EXTENSIONS[kind]):return False
    identifier=tail[:-len(EXTENSIONS[kind])]
    return IDENTIFIER_RE.fullmatch(identifier) is not None


def _reject_duplicate(pairs):
    result={}
    for key,value in pairs:
        if key in result:
            raise MidiFormatError('Duplicate library manifest JSON key')
        result[key]=value
    return result


def verify_library(raw:bytes,*,expected_sha256:str|None=None)->LibraryInspection:
    if expected_sha256 is not None:
        sha256(expected_sha256,'pinned MIDI library SHA256')
        if _sha256(raw).hexdigest()!=expected_sha256:
            raise MidiIntegrityError('MIDI library archive SHA256 differs from expected')
    manifest,members=_read_library(raw)
    obj=parse_json(manifest,limit=MAX_MANIFEST_BYTES)
    attrs=assert_keys(obj,{'protocol','items'},context='MIDI library manifest')
    if attrs['protocol']!=PROTOCOL:
        raise MidiFormatError('Unknown MIDI library archive protocol')
    rows=attrs['items']
    if type(rows) is not list or len(rows)!=len(members):
        raise MidiFormatError('Library manifest entry count differs from ZIP')
    if canonical_json(attrs,limit=MAX_MANIFEST_BYTES)!=manifest:
        raise MidiFormatError('Library manifest JSON is not canonical')
    validated=[]
    for row,(name,data) in zip(rows,members):
        value=assert_keys(row,{'identifier','kind','member','sha256','bytes'},
                          context='MIDI library member receipt')
        kind=value['kind'];identifier=value['identifier']
        if kind not in EXTENSIONS or type(identifier) is not str or IDENTIFIER_RE.fullmatch(identifier) is None:
            raise MidiFormatError('Malformed MIDI library receipt identity')
        if value['member']!=name or name!=kind+'/'+identifier+EXTENSIONS[kind]:
            raise MidiIntegrityError('Library manifest member name mismatch')
        integer(value['bytes'],'MIDI library manifest member size',1,MAX_ITEM_BYTES)
        if len(data)!=value['bytes']:
            raise MidiIntegrityError('MIDI library member size differs from manifest')
        sha256(value['sha256'],'MIDI library member SHA256')
        if _sha256(data).hexdigest()!=value['sha256']:
            raise MidiIntegrityError('MIDI library member checksum mismatch')
        validated.append(LibraryItem(identifier,kind,data))
    if [item.member for item in validated]!=[name for name,_ in members]:
        raise MidiIntegrityError('Library member identities are not canonical')
    # Reconstruct *the exact bytes*, including ZIP local headers and central
    # directory, to reject prepended/trailing data, comments and alternate
    # representations that share the same decompressed members.
    repacked=_zip(manifest,tuple(validated))
    if repacked!=raw:
        raise MidiIntegrityError('MIDI archive differs from canonical binary representation')
    return LibraryInspection(_sha256(raw).hexdigest(),len(raw),
                             _sha256(manifest).hexdigest(),len(validated),tuple(rows))


def select_library_item(raw:bytes,identifier:str,kind:str,*,
                        expected_library_sha256:str|None=None)->LibrarySelection:
    inspection=verify_library(raw,expected_sha256=expected_library_sha256)
    if type(identifier) is not str or IDENTIFIER_RE.fullmatch(identifier) is None:
        raise MidiFormatError('Invalid selected MIDI library identifier')
    if kind not in EXTENSIONS:
        raise MidiFormatError('Unknown MIDI library asset kind')
    member_name=kind+'/'+identifier+EXTENSIONS[kind]
    rows={item['member']:item for item in inspection.members}
    if member_name not in rows:
        raise MidiWorkstationError('Requested MIDI library item does not exist')
    _,members=_read_library(raw)
    data=dict(members)[member_name]
    return LibrarySelection(identifier,kind,data,
             inspection.library_sha256,rows[member_name]['sha256'])
