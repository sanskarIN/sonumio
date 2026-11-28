"""Explicit alternate-take comping with immutable source revision guarantees."""
from dataclasses import replace
from hashlib import sha256
import json
import random
import pytest

from sonumio.midi_workstation.midi_take_comp import (
    CompTakeRef,CompSection,MidiCompPlan,encode_comp_plan,decode_comp_plan,
    compose_takes,
)
from sonumio.midi_workstation.model import MidiEvent,MidiFile,MidiTrack,TimeDivision
from sonumio.midi_workstation.smf import parse_smf,encode_smf
from sonumio.midi_workstation.contracts import (
    MidiWorkstationError,MidiFormatError,MidiIntegrityError,MidiLimitError,
)


def event(tick,kind,channel,*data):return MidiEvent.channel(tick,kind,channel,*data)


def original(*,notes=((100,200,60),),channel=0,fmt=0,
              extra=(),end=960,program=12,other_track=()):
    events=[event(0,0xc,channel,program),*extra]
    for start,stop,pitch in notes:
        events.extend((event(start,0x9,channel,pitch,100),
                       event(stop,0x8,channel,pitch,25)))
    tracks=(MidiTrack.from_events(tuple(events),end=end),)
    if fmt==1:
        tracks+=(MidiTrack.from_events(tuple(other_track),end=end),)
    return parse_smf(encode_smf(MidiFile(fmt,TimeDivision(480),tracks)))


def prepared():
    base=original(notes=((100,200,60),(400,500,64),(700,800,67)))
    a=original(notes=((120,240,60),(400,500,64),(700,800,67)))
    b=original(notes=((100,200,60),(420,540,64),(700,800,67)))
    refs=(CompTakeRef('take-a',a.sha256),CompTakeRef('take-b',b.sha256))
    sections=(CompSection('take-a',0,0,50,300),CompSection('take-b',0,0,350,600))
    return base,{'take-a':a,'take-b':b},MidiCompPlan(base.sha256,refs,sections)


def note_ons(midi):return [(e.tick,e.data[0]) for e in midi.events if e.is_note_on]


def test_two_sections_select_explicitly_without_auto_scoring():
    base,takes,plan=prepared()
    result=compose_takes(base,takes,plan)
    assert note_ons(result.midi)==[(120,60),(420,64),(700,67)]
    assert result.receipt.removed_original_notes==2
    assert result.receipt.inserted_take_notes==2
    assert result.receipt.sections==2
    assert not result.receipt.as_dict()['takes_auto_ranked']


def test_untouched_tail_is_byte_semantically_preserved():
    base,takes,plan=prepared()
    result=compose_takes(base,takes,plan)
    assert [(e.tick,e.kind,e.data) for e in result.midi.events if e.tick>=700]==[
           (e.tick,e.kind,e.data) for e in base.midi.events if e.tick>=700]


def test_comp_receipt_is_content_addressed():
    base,takes,plan=prepared()
    result=compose_takes(base,takes,plan)
    assert result.receipt.output_sha256==sha256(result.encoded).hexdigest()
    assert result.receipt.plan_sha256==plan.sha256
    assert parse_smf(result.encoded).midi==result.midi
    assert result.receipt.as_dict()['source_files_modified'] is False


def test_comp_is_bit_exact_across_repeat_runs():
    base,takes,plan=prepared()
    assert compose_takes(base,takes,plan).encoded==compose_takes(base,takes,plan).encoded


def test_source_and_alternates_unchanged_in_memory():
    base,takes,plan=prepared()
    originals={name:encode_smf(t.midi) for name,t in takes.items()}
    src=encode_smf(base.midi)
    compose_takes(base,takes,plan)
    assert encode_smf(base.midi)==src
    assert {k:encode_smf(t.midi) for k,t in takes.items()}==originals


def test_comp_plan_exact_roundtrip():
    base,takes,plan=prepared()
    raw=encode_comp_plan(plan)
    assert decode_comp_plan(raw)==plan
    assert plan.sha256==sha256(raw).hexdigest()


def test_reject_duplicate_take_slugs():
    base,takes,plan=prepared()
    with pytest.raises(MidiFormatError,match='distinct'):
        replace(plan,takes=(plan.takes[0],plan.takes[0]))


def test_reject_unsorted_take_slugs():
    base,takes,plan=prepared()
    with pytest.raises(MidiFormatError,match='sorted'):
        replace(plan,takes=tuple(reversed(plan.takes)))


def test_reject_unlisted_take_in_section():
    base,takes,plan=prepared()
    with pytest.raises(MidiWorkstationError,match='undeclared'):
        replace(plan,sections=(CompSection('missing',0,0,0,120),))


def test_overlapping_comp_regions_same_channel_rejected():
    base,takes,plan=prepared()
    sections=(CompSection('take-a',0,0,50,400),CompSection('take-b',0,0,350,600))
    with pytest.raises(MidiWorkstationError,match='overlap'):
        replace(plan,sections=sections)


def test_sections_on_different_channels_may_overlap():
    base,takes,plan=prepared()
    revised=(CompSection('take-a',0,0,50,300),CompSection('take-b',0,1,50,300))
    p=replace(plan,sections=revised)
    assert len(p.sections)==2


def test_noncanonical_json_rejected():
    base,takes,plan=prepared()
    raw=encode_comp_plan(plan)
    with pytest.raises(MidiFormatError,match='canonical'):
        decode_comp_plan(raw.replace(b'"protocol":',b' "protocol":'))


def test_duplicate_json_keys_rejected():
    base,takes,plan=prepared()
    raw=encode_comp_plan(plan)
    with pytest.raises(MidiFormatError):
        decode_comp_plan(raw.replace(b'"protocol":',b'"protocol":"x","protocol":'))


def test_unknown_json_field_rejected():
    base,takes,plan=prepared()
    value=json.loads(encode_comp_plan(plan))
    value['external_command']='unsafe'
    with pytest.raises(MidiFormatError):decode_comp_plan(json.dumps(value).encode())


def test_stale_target_ref_rejected():
    base,takes,plan=prepared()
    with pytest.raises(MidiIntegrityError,match='pinned'):
        compose_takes(base,takes,replace(plan,source_sha256='f'*64))


def test_stale_take_ref_rejected():
    base,takes,plan=prepared()
    refs=(CompTakeRef('take-a','f'*64),plan.takes[1])
    with pytest.raises(MidiIntegrityError,match='source SHA256'):
        compose_takes(base,takes,replace(plan,takes=refs))


def test_missing_take_ref_rejected():
    base,takes,plan=prepared()
    with pytest.raises(MidiWorkstationError,match='exactly'):
        compose_takes(base,{'take-a':takes['take-a']},plan)


def test_extra_take_ref_rejected():
    base,takes,plan=prepared()
    with pytest.raises(MidiWorkstationError,match='exactly'):
        compose_takes(base,{**takes,'undocumented':takes['take-a']},plan)


def test_corrupt_current_source_is_rejected():
    base,takes,plan=prepared()
    mismatched=original(notes=((1,200,60),))
    with pytest.raises(MidiIntegrityError,match='pinned'):
        compose_takes(mismatched,takes,plan)


def test_cross_boundary_original_note_rejected_without_edit():
    base,takes,plan=prepared()
    section=CompSection('take-a',0,0,150,300)
    with pytest.raises(MidiWorkstationError,match='crossing'):
        compose_takes(base,takes,replace(plan,sections=(section,)))


def test_cross_boundary_alternate_note_rejected_without_edit():
    base,takes,plan=prepared()
    section=CompSection('take-a',0,0,50,170)
    with pytest.raises(MidiWorkstationError,match='crossing'):
        compose_takes(base,takes,replace(plan,sections=(section,)))


def test_program_change_in_alternative_rejected():
    base,takes,plan=prepared()
    different=original(notes=((120,240,60),(400,500,64),(700,800,67)),program=20)
    fake={**takes,'take-a':different}
    changed_refs=(CompTakeRef('take-a',different.sha256),plan.takes[1])
    with pytest.raises(MidiWorkstationError,match='non-note'):
        compose_takes(base,fake,replace(plan,takes=changed_refs))


def test_tempo_change_in_alternative_rejected():
    base,takes,plan=prepared()
    original_note=((120,240,60),(400,500,64),(700,800,67))
    other=original(notes=original_note,extra=(MidiEvent.meta(600,0x51,(200000).to_bytes(3,'big')),))
    fake={**takes,'take-a':other}
    refs=(CompTakeRef('take-a',other.sha256),plan.takes[1])
    with pytest.raises(MidiWorkstationError,match='non-note'):
        compose_takes(base,fake,replace(plan,takes=refs))


def test_zero_length_note_in_take_rejected_before_compile():
    base,takes,plan=prepared()
    broken=original(notes=((130,130,60),))
    refs=(CompTakeRef('take-a',broken.sha256),plan.takes[1])
    with pytest.raises(MidiWorkstationError,match='nonpositive'):
        compose_takes(base,{**takes,'take-a':broken},replace(plan,takes=refs))


def test_original_overlapping_same_pitch_is_ambiguous():
    base,takes,plan=prepared()
    broken=original(notes=((100,300,60),(120,200,60)))
    # Alternate instruments must remain consistent in their channel state.
    altered=replace(plan,source_sha256=broken.sha256)
    with pytest.raises(MidiWorkstationError,match='overlapping'):
        compose_takes(broken,takes,altered)


def test_comp_fails_if_alternative_has_other_track_count():
    base,takes,plan=prepared()
    mismatched=original(fmt=1,notes=((120,240,60),))
    refs=(CompTakeRef('take-a',mismatched.sha256),plan.takes[1])
    with pytest.raises(MidiWorkstationError,match='identical MIDI format'):
        compose_takes(base,{**takes,'take-a':mismatched},replace(plan,takes=refs))


def test_cross_track_channel_conflict_rejected_explicitly():
    other=(event(100,0x9,0,72,100),event(300,0x8,0,72,0))
    base=original(fmt=1,other_track=other)
    alt=original(fmt=1,other_track=other)
    p=MidiCompPlan(base.sha256,(CompTakeRef('take-a',alt.sha256),),
                   (CompSection('take-a',0,0,50,400),))
    with pytest.raises(MidiWorkstationError,match='shares channel'):
        compose_takes(base,{'take-a':alt},p)


def test_can_comp_independent_channels_on_different_tracks():
    other=(event(100,0x9,2,72,100),event(300,0x8,2,72,0))
    base=original(fmt=1,other_track=other)
    alt=original(fmt=1,notes=((140,260,60),),other_track=other)
    p=MidiCompPlan(base.sha256,(CompTakeRef('take-a',alt.sha256),),
                   (CompSection('take-a',0,0,50,400),))
    result=compose_takes(base,{'take-a':alt},p)
    assert result.receipt.untouched_midi_tracks==1
    assert [(e.tick,e.data[0]) for e in result.midi.tracks[1].note_events if e.is_note_on]==[(100,72)]


def test_target_missing_destination_track_rejected():
    base,takes,plan=prepared()
    s=CompSection('take-a',5,0,0,100)
    with pytest.raises(MidiWorkstationError,match='missing'):
        compose_takes(base,takes,replace(plan,sections=(s,)))


def test_target_region_cannot_exceed_end_of_track():
    base,takes,plan=prepared()
    s=CompSection('take-a',0,0,800,1000)
    with pytest.raises(MidiWorkstationError,match='exceeds'):
        compose_takes(base,takes,replace(plan,sections=(s,)))


def test_explicit_output_digest_rejected_if_wrong():
    base,takes,plan=prepared()
    with pytest.raises(MidiIntegrityError,match='pinned'):
        compose_takes(base,takes,replace(plan,expected_output_sha256='f'*64))


def test_explicit_output_digest_replays_exactly():
    base,takes,plan=prepared()
    out=compose_takes(base,takes,plan)
    again=compose_takes(base,takes,replace(plan,
                   expected_output_sha256=out.receipt.output_sha256))
    assert again.encoded==out.encoded


def test_section_count_budget_enforced():
    base,takes,plan=prepared()
    many=tuple(CompSection('take-a',0,0,i*2,i*2+1) for i in range(65))
    with pytest.raises(MidiWorkstationError,match='1..64'):
        replace(plan,sections=many)


def test_unsupported_take_identifier_rejected():
    with pytest.raises(MidiFormatError):CompTakeRef('../../bad','a'*64)


def test_duplicate_section_rejected():
    base,takes,plan=prepared()
    s=CompSection('take-a',0,0,50,300)
    with pytest.raises(MidiFormatError,match='canonical'):
        replace(plan,sections=(s,s))


def test_randomized_single_section_uses_only_selected_take_notes():
    rng=random.Random(885)
    for i in range(80):
        start=rng.randrange(50,400)
        stop=start+rng.randrange(20,200)
        base=original(notes=((start,stop,60),))
        alt=original(notes=((start+1,stop+1,62),))
        plan=MidiCompPlan(base.sha256,(CompTakeRef('alt',alt.sha256),),
                         (CompSection('alt',0,0,10,750),))
        out=compose_takes(base,{'alt':alt},plan)
        assert note_ons(out.midi)==[(start+1,62)]
