"""Semantic SMF0/SMF1 routing, exact original event invariants and opt-ins."""
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
import random
import pytest

from sonumio.midi_workstation.model import MidiEvent,MidiFile,MidiTrack,TimeDivision
from sonumio.midi_workstation.smf import encode_smf,parse_smf
from sonumio.midi_workstation.midi_track_router import (
    TrackRoutePlan,decode_track_route_plan,encode_track_route_plan,route_midi_tracks,
)
from sonumio.midi_workstation.contracts import (
    MidiFormatError,MidiIntegrityError,MidiLimitError,MidiWorkstationError,
)


def evt(t,k,ch,*d):return MidiEvent.channel(t,k,ch,*d)


def source(fmt=0,*,sysex=False,shared=False,tempo=False,channels=(0,2,9),end=1920):
    tracks=[]
    for channel in channels:
        messages=[evt(0,0xc,channel,10),evt(30,0xb,channel,7,100),
                  evt(100,0x9,channel,60+channel,90),
                  evt(500,0x8,channel,60+channel,0)]
        tracks.append(messages)
    metadata=[MidiEvent.meta(0,0x58,b'\x04\x02\x18\x08')]
    if tempo:metadata.append(MidiEvent.meta(0,0x51,(500000).to_bytes(3,'big')))
    if sysex:metadata.append(MidiEvent.sysex(50,0xf0,b'\x7d\x01\xf7'))
    if fmt==0:
        all_events=metadata+[x for group in tracks for x in group]
        midi=MidiFile(0,TimeDivision(480),(MidiTrack.from_events(tuple(all_events),end=end),))
    else:
        as_tracks=[MidiTrack.from_events(tuple(metadata),end=end)]
        as_tracks.extend(MidiTrack.from_events(tuple(x),end=end) for x in tracks)
        if shared:as_tracks.append(MidiTrack.from_events((
            evt(600,0x9,channels[0],80,90),evt(700,0x8,channels[0],80,0)),end=end))
        midi=MidiFile(1,TimeDivision(480),tuple(as_tracks))
    return parse_smf(encode_smf(midi))


def plan(s,action,**kw):return TrackRoutePlan(s.sha256,action,**kw)


def multiset(midi):
    return Counter((e.tick,e.status,e.data,e.meta_type)
                   for e in midi.events if not e.is_eot)


def test_format0_splits_channel_messages_into_separate_tracks():
    s=source()
    result=route_midi_tracks(s,plan(s,'split_format0'))
    assert result.midi.format==1
    assert len(result.midi.tracks)==4
    assert [e.channel_number for e in result.midi.tracks[0].events if e.is_channel]==[]
    assert [e.channel_number for e in result.midi.tracks[1].events if e.is_channel]==[0]*4
    assert [e.channel_number for e in result.midi.tracks[2].events if e.is_channel]==[2]*4
    assert [e.channel_number for e in result.midi.tracks[3].events if e.is_channel]==[9]*4
    assert multiset(s.midi)==multiset(result.midi)


def test_split_preserves_note_attack_and_release_and_original_clock():
    s=source()
    result=route_midi_tracks(s,plan(s,'split_format0'))
    assert result.midi.division==s.midi.division
    assert result.midi.end==s.midi.end
    assert result.receipt.matched_notes==3
    assert result.receipt.channel_messages==12


def test_split_is_reproducible_and_pins_source():
    s=source()
    p=plan(s,'split_format0')
    a=route_midi_tracks(s,p)
    assert a.encoded==route_midi_tracks(s,p).encoded
    assert a.receipt.source_sha256==s.sha256
    assert a.receipt.output_sha256==sha256(a.encoded).hexdigest()


def test_format1_merge_produces_single_track_with_all_events():
    s=source(fmt=1)
    result=route_midi_tracks(s,plan(s,'merge_format1'))
    assert result.midi.format==0
    assert len(result.midi.tracks)==1
    assert result.receipt.original_tracks==4
    assert multiset(s.midi)==multiset(result.midi)
    assert result.receipt.matched_notes==3
    assert not result.receipt.source_track_boundaries_preserved


def test_original_format0_to_1_to_0_roundtrip_preserves_event_ledger():
    s=source(tempo=True)
    split=route_midi_tracks(s,plan(s,'split_format0'))
    snap=parse_smf(split.encoded)
    merged=route_midi_tracks(snap,plan(snap,'merge_format1'))
    assert multiset(merged.midi)==multiset(s.midi)
    assert merged.midi.division==s.midi.division
    assert merged.midi.end==s.midi.end


def test_empty_channel_track_from_metadata_only_is_valid():
    midi=MidiFile(0,TimeDivision(480),(MidiTrack.from_events((
        MidiEvent.meta(0,0x58,b'\x04\x02\x18\x08'),),end=1920),))
    s=parse_smf(encode_smf(midi))
    result=route_midi_tracks(s,plan(s,'split_format0'))
    assert result.midi.format==1 and len(result.midi.tracks)==1
    assert result.receipt.matched_notes==0


def test_sysex_requires_explicit_permission():
    s=source(sysex=True)
    with pytest.raises(MidiWorkstationError,match='SysEx'):
        route_midi_tracks(s,plan(s,'split_format0'))


def test_sysex_opt_in_preserves_bytes_but_does_not_execute():
    s=source(sysex=True)
    out=route_midi_tracks(s,plan(s,'split_format0',allow_sysex=True))
    assert out.receipt.sysex_events==1
    assert out.receipt.as_dict()['sysex_executed'] is False
    assert multiset(s.midi)==multiset(out.midi)
    assert any(e.is_sysex for e in out.midi.tracks[0].events)


def test_shared_channel_on_two_tracks_requires_optin():
    s=source(fmt=1,shared=True)
    with pytest.raises(MidiWorkstationError,match='Shared MIDI channels'):
        route_midi_tracks(s,plan(s,'merge_format1'))


def test_shared_channel_optin_reports_warning():
    s=source(fmt=1,shared=True)
    out=route_midi_tracks(s,plan(s,'merge_format1',allow_shared_channels=True))
    assert out.receipt.shared_channel_track_count==1
    assert out.receipt.cross_track_order_may_change
    assert not out.receipt.as_dict()['cross_track_order_explicitly_reviewed']


def test_wrong_action_for_format_rejected():
    s=source(fmt=1)
    with pytest.raises(MidiWorkstationError,match='does not match'):
        route_midi_tracks(s,plan(s,'split_format0'))
    t=source(fmt=0)
    with pytest.raises(MidiWorkstationError,match='does not match'):
        route_midi_tracks(t,plan(t,'merge_format1'))


def test_format2_independent_sequences_not_merged():
    original=source(fmt=1)
    s=parse_smf(encode_smf(MidiFile(2,original.midi.division,original.midi.tracks)))
    with pytest.raises(MidiWorkstationError,match='Format-2'):
        route_midi_tracks(s,plan(s,'merge_format1'))


def test_plan_canonical_json_roundtrip():
    s=source()
    p=plan(s,'split_format0')
    assert decode_track_route_plan(encode_track_route_plan(p))==p
    assert p.sha256==sha256(encode_track_route_plan(p)).hexdigest()


def test_plan_noncanonical_whitespace_rejected():
    s=source();raw=encode_track_route_plan(plan(s,'split_format0'))
    with pytest.raises(MidiFormatError,match='canonical'):
        decode_track_route_plan(raw.replace(b'"action":',b' "action":'))


def test_plan_duplicate_json_fields_rejected():
    s=source();raw=encode_track_route_plan(plan(s,'split_format0'))
    with pytest.raises(MidiFormatError):
        decode_track_route_plan(raw.replace(b'"action":',b'"action":"merge_format1","action":'))


def test_plan_unknown_fields_rejected():
    s=source();body=json.loads(encode_track_route_plan(plan(s,'split_format0')))
    body['extension']='untrusted'
    with pytest.raises(MidiFormatError):
        decode_track_route_plan(json.dumps(body).encode())


def test_stale_source_sha_rejected():
    s=source()
    with pytest.raises(MidiIntegrityError,match='source digest'):
        route_midi_tracks(s,replace(plan(s,'split_format0'),source_sha256='f'*64))


def test_wrong_output_sha_rejected():
    s=source()
    with pytest.raises(MidiIntegrityError,match='pinned output'):
        route_midi_tracks(s,replace(plan(s,'split_format0'),expected_output_sha256='f'*64))


def test_correct_output_sha_works():
    s=source();p=plan(s,'split_format0')
    result=route_midi_tracks(s,p)
    assert route_midi_tracks(s,replace(p,
          expected_output_sha256=result.receipt.output_sha256)).encoded==result.encoded


def test_original_source_unchanged():
    s=source()
    before=encode_smf(s.midi)
    route_midi_tracks(s,plan(s,'split_format0'))
    assert encode_smf(s.midi)==before


def test_conflicting_tempo_events_are_rejected_before_merge():
    s=source(fmt=1)
    tracks=list(s.midi.tracks)
    tracks[0]=MidiTrack.from_events((MidiEvent.meta(0,0x51,(500000).to_bytes(3,'big')),),end=1920)
    tracks[1]=MidiTrack.from_events(tuple(e for e in tracks[1].events if not e.is_eot)+(
        MidiEvent.meta(0,0x51,(250000).to_bytes(3,'big')),),end=1920)
    midi=MidiFile(1,TimeDivision(480),tuple(tracks))
    snap=parse_smf(encode_smf(midi))
    with pytest.raises(MidiFormatError,match='Conflicting'):
        route_midi_tracks(snap,plan(snap,'merge_format1'))


def test_conductor_on_two_tracks_requires_approval():
    s=source(fmt=1)
    tracks=list(s.midi.tracks)
    t=tracks[1]
    tracks[1]=MidiTrack.from_events(tuple(e for e in t.events if not e.is_eot)+(
        MidiEvent.meta(0,0x51,(500000).to_bytes(3,'big')),),end=1920)
    midi=MidiFile(1,TimeDivision(480),tuple(tracks))
    snap=parse_smf(encode_smf(midi))
    with pytest.raises(MidiWorkstationError,match='Conductor metadata'):
        route_midi_tracks(snap,plan(snap,'merge_format1'))


def test_format1_with_duplicate_channels_can_be_opted_in_if_no_note_conflict():
    s=source(fmt=1,shared=True)
    result=route_midi_tracks(s,plan(s,'merge_format1',allow_shared_channels=True))
    assert result.midi.format==0
    assert result.receipt.matched_notes==4


def test_source_channel_count_report():
    s=source(channels=(0,1,2,3,4,5,6,7))
    result=route_midi_tracks(s,plan(s,'split_format0'))
    assert len(result.receipt.channel_routes)==8
    assert result.receipt.resulting_tracks==9


def test_randomized_safe_channel_splits_and_merges():
    rng=random.Random(114)
    for _ in range(100):
        channels=tuple(sorted(rng.sample(range(16),rng.randrange(1,8))))
        s=source(channels=channels)
        x=route_midi_tracks(s,plan(s,'split_format0'))
        y=parse_smf(x.encoded)
        z=route_midi_tracks(y,plan(y,'merge_format1'))
        assert multiset(s.midi)==multiset(z.midi)
        assert z.receipt.matched_notes==len(channels)
