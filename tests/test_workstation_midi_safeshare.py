"""Privacy sanitization must preserve typed music semantics and fail closed."""
import json
from hashlib import sha256
import random
import pytest

from sonumio.midi_workstation.midi_safeshare import SafeSharePolicy,safe_share_midi
from sonumio.midi_workstation.model import MidiEvent,MidiFile,MidiTrack,TimeDivision
from sonumio.midi_workstation.smf import encode_smf,parse_smf
from sonumio.midi_workstation.contracts import MidiWorkstationError,MidiLimitError


def ch(t,k,c,*d):return MidiEvent.channel(t,k,c,*d)
def meta(t,k,data):return MidiEvent.meta(t,k,data)


def original(*,sysex=False,unknown=False,routing=False,fmt=1):
    conductor=[meta(0,0x03,b'Surname or user'),
       meta(0,0x02,b'private copyright notice'),
       meta(0,0x06,b'PRIVATE cue'),
       meta(0,0x05,b'private lyrics'),
       meta(0,0x51,(500000).to_bytes(3,'big')),
       meta(0,0x58,bytes((4,2,24,8)))]
    if unknown:conductor.append(meta(0,0x70,b'proprietary bytes'))
    if routing:conductor.append(meta(0,0x20,b'\x02'))
    if sysex:conductor.append(MidiEvent.sysex(20,0xf0,b'\x7d\x01\xf7'))
    notes=[ch(0,0xc,0,30),ch(30,0x9,0,60,100),
           ch(90,0x8,0,60,0),ch(100,0xb,0,1,90)]
    if fmt==0:
        tracks=(MidiTrack.from_events(tuple(conductor+notes),end=240),)
    else:
        tracks=(MidiTrack.from_events(tuple(conductor),end=240),
                MidiTrack.from_events(tuple(notes),end=240))
    return parse_smf(encode_smf(MidiFile(fmt,TimeDivision(480),tracks)))


@pytest.mark.parametrize('fmt',[0,1])
def test_removes_all_sensitive_annotations_preserving_pitched_performance(fmt):
    source=original(fmt=fmt)
    result=safe_share_midi(source)
    assert result.receipt.removed==4
    assert result.receipt.removed_lyrics==1
    assert result.receipt.removed_markers==1
    assert result.receipt.removed_copyright==1
    assert result.receipt.removed_text==1
    assert result.receipt.channel_events_preserved==4
    assert result.receipt.conductor_events_preserved==2
    assert result.midi.format==fmt
    assert all(track.end==240 for track in result.midi.tracks)
    assert b'PRIVATE' not in result.encoded
    assert b'copyright notice' not in result.encoded
    assert result.receipt.as_dict()['privacy_guaranteed'] is False
    assert parse_smf(result.encoded).midi==result.midi


def test_original_source_never_changes():
    source=original()
    first=encode_smf(source.midi)
    safe_share_midi(source)
    assert encode_smf(source.midi)==first


def test_keep_track_name():
    result=safe_share_midi(original(),SafeSharePolicy(keep_track_names=True))
    assert result.receipt.removed==3
    assert b'Surname or user' in result.encoded


def test_keep_lyrics():
    result=safe_share_midi(original(),SafeSharePolicy(keep_lyrics=True))
    assert result.receipt.removed==3
    assert b'private lyrics' in result.encoded


def test_keep_copyright():
    result=safe_share_midi(original(),SafeSharePolicy(keep_copyright=True))
    assert result.receipt.removed==3
    assert b'private copyright notice' in result.encoded


def test_keep_marker():
    result=safe_share_midi(original(),SafeSharePolicy(keep_markers=True))
    assert result.receipt.removed==3
    assert b'PRIVATE cue' in result.encoded


def test_remove_sysex_requires_consent():
    source=original(sysex=True)
    with pytest.raises(MidiWorkstationError,match='SysEx'):
        safe_share_midi(source)
    out=safe_share_midi(source,SafeSharePolicy(allow_remove_sysex=True))
    assert out.receipt.removed_sysex==1
    assert b'\x7d\x01\xf7' not in out.encoded
    assert out.receipt.as_dict()['performance_fidelity_guaranteed_for_removed_sysex'] is False


def test_unknown_meta_explicit_optin():
    source=original(unknown=True)
    with pytest.raises(MidiWorkstationError,match='Unknown MIDI meta'):
        safe_share_midi(source)
    out=safe_share_midi(source,SafeSharePolicy(allow_remove_other_meta=True))
    assert out.receipt.removed_other_meta==1


def test_routing_meta_explicit_optin():
    source=original(routing=True)
    with pytest.raises(MidiWorkstationError,match='Routing-sensitive'):
        safe_share_midi(source)
    out=safe_share_midi(source,SafeSharePolicy(allow_remove_device_routing=True))
    assert out.receipt.removed_device_routing==1


def test_budget_rejected_without_output():
    with pytest.raises(MidiLimitError,match='removal budget'):
        safe_share_midi(original(),SafeSharePolicy(maximum_removed_events=2))


@pytest.mark.parametrize('bad',[-1,0,48001,True])
def test_invalid_removal_budget(bad):
    with pytest.raises(MidiWorkstationError):SafeSharePolicy(maximum_removed_events=bad)


@pytest.mark.parametrize('name',[ 'keep_lyrics','keep_markers','keep_track_names','keep_copyright',
    'allow_remove_sysex','allow_remove_device_routing','allow_remove_other_meta'])
def test_boolean_type_enforced(name):
    with pytest.raises(MidiWorkstationError):SafeSharePolicy(**{name:1})


def test_channel_event_data_stable_across_many_randomized_meta_payloads():
    rng=random.Random(83)
    for index in range(100):
        raw=bytes(rng.randrange(0,128) for _ in range(20))
        base=original()
        track=base.midi.tracks[0]
        midi=MidiFile(1,base.midi.division,(
          MidiTrack.from_events(track.events[:-1]+(meta(10,0x01,raw),),end=240),
          base.midi.tracks[1],))
        obj=parse_smf(encode_smf(midi))
        shared=safe_share_midi(obj)
        assert shared.receipt.removed==5
        assert shared.receipt.channel_events_preserved==4
        assert shared.receipt.output_sha256==sha256(shared.encoded).hexdigest()


def test_no_action_mutates_source_track_identity():
    obj=original()
    result=safe_share_midi(obj)
    assert obj.midi.tracks[1]==result.midi.tracks[1]
    assert obj.midi.tracks[0]!=result.midi.tracks[0]


def test_clean_source_redaction_is_noop_in_semantics():
    obj=parse_smf(encode_smf(MidiFile(0,TimeDivision(480),(
        MidiTrack.from_events((ch(0,0x9,0,60,100),ch(100,0x8,0,60,0)),end=120),))))
    result=safe_share_midi(obj)
    assert result.receipt.removed==0
    assert result.encoded==encode_smf(obj.midi)
