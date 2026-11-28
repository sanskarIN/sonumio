"""Portable non-extracting MIDI library archive integrity and schema attacks."""
from hashlib import sha256
from io import BytesIO
import json
import random
import struct
import zipfile
import pytest
from sonumio.midi_workstation.contracts import (
    MidiWorkstationError,MidiFormatError,MidiIntegrityError,MidiLimitError,
)
from sonumio.midi_workstation.midi_library import (
    LibraryItem,encode_library,verify_library,select_library_item,
    MAX_LIBRARY_BYTES,MAX_ITEM_BYTES,FIXED_ZIP_TIME,_info,
)
from sonumio.midi_workstation.midi_regions import (
    MidiRegion,ClipNote,encode_region,
)
from sonumio.midi_workstation.midi_conductor import (
    ConductorEditPlan,ConductorOperation,encode_conductor_plan,
)
from sonumio.midi_workstation.midi_take import MidiTake,TakeEvent,encode_take
from sonumio.midi_workstation.midi_transaction import (
    TransactionStep,MidiTransactionPlan,encode_transaction_plan,
)
from sonumio.midi_workstation.automation_lanes import (
    AutomationLane,AutomationPoint,AutomationPlan,encode_automation_plan,
)
from sonumio.midi_workstation.model import MidiEvent,MidiFile,MidiTrack,TimeDivision
from sonumio.midi_workstation.smf import encode_smf


def midi():
    return encode_smf(MidiFile(0,TimeDivision(480),(
        MidiTrack.from_events((MidiEvent.channel(0,0x9,0,60,90),
                               MidiEvent.channel(100,0x8,0,60,0)),end=960),)))


def items():
    source=sha256(midi()).hexdigest()
    conductor=ConductorEditPlan(source,0,(
        ConductorOperation(0,'tempo','set',tempo_us_per_quarter=300000),))
    automation=AutomationPlan(source,(AutomationLane(0,0,'cc',7,'step',10,
             (AutomationPoint(5,11),AutomationPoint(20,99))),))
    clip=MidiRegion(source,0,0,300,(ClipNote(0,100,60,90,0),),())
    take=MidiTake(source,0,0,0,960,0,'overdub','reject',(
       TakeEvent(250000,0x90,bytes((72,90))),TakeEvent(280000,0x80,bytes((72,0))),))
    step=TransactionStep('conductor','conductor',source,encode_conductor_plan(conductor))
    transaction=MidiTransactionPlan(source,(step,))
    return (
        LibraryItem('automation','automation',encode_automation_plan(automation)),
        LibraryItem('clip','clip',encode_region(clip)),
        LibraryItem('conductor','conductor',encode_conductor_plan(conductor)),
        LibraryItem('original','midi',midi()),
        LibraryItem('take','take',encode_take(take)),
        LibraryItem('transaction','transaction',encode_transaction_plan(transaction)),
    )


def _zip_edit(raw,modify):
    with zipfile.ZipFile(BytesIO(raw),'r') as z:
        members=[(x.filename,z.read(x.filename)) for x in z.infolist()]
    out=BytesIO()
    with zipfile.ZipFile(out,'w') as z:
        for name,data in members:
            new_name,new_data=modify(name,data)
            z.writestr(_info(new_name),new_data)
    return out.getvalue()


def test_deterministic_roundtrip_and_accepted_types():
    files=items()
    a,report_a=encode_library(files)
    b,report_b=encode_library(files)
    assert a==b
    assert report_a==report_b
    assert verify_library(a)==report_a
    assert report_a.member_count==6
    assert report_a.library_sha256==sha256(a).hexdigest()
    assert report_a.as_dict()['signature_verified'] is False


def test_item_selection_returns_exact_original_bytes():
    source=items()
    archive,inspection=encode_library(source)
    for item in source:
        got=select_library_item(archive,item.identifier,item.kind,
                expected_library_sha256=inspection.library_sha256)
        assert got.content==item.content
        assert got.member_sha256==item.sha256
        assert got.file_extension in ('.mid','.json')
        assert got.as_dict()['member_extracted'] is False


def test_library_read_uses_no_filesystem_paths(tmp_path):
    raw,_=encode_library(items())
    previous=set(tmp_path.iterdir())
    verify_library(raw)
    select_library_item(raw,'original','midi')
    assert set(tmp_path.iterdir())==previous


def test_archive_sha_pin_and_source_snapshot_integrity():
    archive,report=encode_library(items())
    assert verify_library(archive,expected_sha256=report.library_sha256)==report
    with pytest.raises(MidiIntegrityError,match='SHA256'):
        verify_library(archive,expected_sha256='f'*64)


def test_missing_asset_is_not_fabricated():
    raw,_=encode_library(items())
    with pytest.raises(MidiWorkstationError,match='does not exist'):
        select_library_item(raw,'unknown','midi')


@pytest.mark.parametrize('bad',['../escape','with space','bad\\name','.hidden','',
                                'folder/sub','é','a'*65])
def test_invalid_member_identifiers_rejected(bad):
    with pytest.raises(MidiFormatError):
        LibraryItem(bad,'midi',midi())


def test_mismatched_extension_and_kind_rejected():
    with pytest.raises(MidiFormatError):
        LibraryItem('sound','png',midi())
    with pytest.raises(MidiWorkstationError):
        LibraryItem('source','clip',midi())


def test_noncanonical_score_json_cannot_enter_library():
    with pytest.raises(MidiWorkstationError):
        LibraryItem('not-score','score',b'{"hello":1}')


def test_member_list_must_be_sorted_uniquely():
    source=items()
    with pytest.raises(MidiFormatError,match='sorted'):
        encode_library(tuple(reversed(source)))
    with pytest.raises(MidiFormatError,match='sorted'):
        encode_library((source[0],source[0]))


def test_reject_unknown_manifest_type():
    raw,_=encode_library(items())
    broken=_zip_edit(raw,lambda name,data:(name,data.replace(b'original-midi-library',b'fake     -midi-library')
                                            if name=='manifest.json' else data))
    with pytest.raises(MidiFormatError,match='Unknown'):
        verify_library(broken)


def test_reject_manifest_member_checksum_mismatch():
    raw,_=encode_library(items())
    broken=_zip_edit(raw,lambda name,data:(name,data.replace(b'\x90\x3c',b'\x90\x3d')
                                            if name=='midi/original.mid' else data))
    with pytest.raises(MidiIntegrityError,match='checksum'):
        verify_library(broken)


def test_reject_manifest_claimed_length_mismatch():
    raw,_=encode_library(items())
    def mutate(name,data):
        if name=='manifest.json':
            doc=json.loads(data)
            doc['items'][0]['bytes']+=1
            data=json.dumps(doc,sort_keys=True,separators=(',',':')).encode()
        return name,data
    with pytest.raises(MidiIntegrityError,match='size differs'):
        verify_library(_zip_edit(raw,mutate))


def test_reject_directory_traversal_name_even_if_zip_is_structurally_valid():
    raw,_=encode_library(items())
    fake=_zip_edit(raw,lambda name,data:(name.replace('midi/original.mid','../secret.mid'),data))
    with pytest.raises(MidiFormatError):
        verify_library(fake)


def test_reject_zip_comment_without_extraction():
    raw,_=encode_library(items())
    out=BytesIO()
    with zipfile.ZipFile(BytesIO(raw),'r') as old, zipfile.ZipFile(out,'w') as new:
        for e in old.infolist():new.writestr(_info(e.filename),old.read(e))
        new.comment=b'untrusted comment'
    with pytest.raises(MidiFormatError,match='comments'):
        verify_library(out.getvalue())


def test_reject_compressed_member():
    raw,_=encode_library(items())
    out=BytesIO()
    with zipfile.ZipFile(BytesIO(raw),'r') as old,zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED) as new:
        for e in old.infolist():
            new.writestr(e.filename,old.read(e.filename),compress_type=zipfile.ZIP_DEFLATED)
    with pytest.raises(MidiFormatError,match='Noncanonical'):
        verify_library(out.getvalue())


def test_reject_arbitrary_suffix_bytes():
    raw,_=encode_library(items())
    with pytest.raises(MidiIntegrityError,match='canonical binary'):
        verify_library(raw+b'APPEND')


def test_reject_prepended_bytes():
    raw,_=encode_library(items())
    with pytest.raises((MidiFormatError,MidiIntegrityError)):
        verify_library(b'prefix'+raw)


def test_reject_tampered_archive_without_recomputing_crc():
    raw,_=encode_library(items())
    pivot=raw.find(b'\x90\x3c\x5a')
    assert pivot!=-1
    broken=raw[:pivot]+bytes((raw[pivot]^1,))+raw[pivot+1:]
    with pytest.raises((MidiFormatError,MidiIntegrityError)):
        verify_library(broken)


def test_reject_duplicate_zip_members():
    raw,_=encode_library(items())
    out=BytesIO()
    with zipfile.ZipFile(BytesIO(raw),'r') as old,zipfile.ZipFile(out,'w') as new:
        for e in old.infolist():new.writestr(_info(e.filename),old.read(e))
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',UserWarning)
            new.writestr(_info('midi/original.mid'),midi())
    with pytest.raises((MidiFormatError,MidiLimitError)):
        verify_library(out.getvalue())


def test_reject_oversize_and_empty_archive():
    for raw in (b'',b'[]',b'x'*(MAX_LIBRARY_BYTES+1)):
        with pytest.raises(MidiLimitError):
            verify_library(raw)


def test_reject_oversize_member_upfront():
    with pytest.raises(MidiLimitError):
        LibraryItem('huge','midi',b'x'*(MAX_ITEM_BYTES+1))


def test_reject_non_midi_bytes():
    for raw in (b'RIFFxxxx',b'GIF89a',b'PK\x03\x04'):
        with pytest.raises(MidiWorkstationError):
            LibraryItem('wrong','midi',raw)


def test_randomized_midi_asset_byte_exact_replay():
    rng=random.Random(23485)
    for count in (1,2,3,4,8):
        selected=[]
        for i in range(count):
            pitch=rng.randrange(25,100)
            m=encode_smf(MidiFile(0,TimeDivision(480),(
                MidiTrack.from_events((MidiEvent.channel(0,0x9,0,pitch,100),
                                       MidiEvent.channel(100,0x8,0,pitch,0)),end=200),)))
            selected.append(LibraryItem(f'clip{i:02}','midi',m))
        source,report=encode_library(tuple(selected))
        assert verify_library(source)==report
        for item in selected:
            assert select_library_item(source,item.identifier,'midi').content==item.content
