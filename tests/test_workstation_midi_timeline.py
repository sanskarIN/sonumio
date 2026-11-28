"""Read-only MIDI timeline search, pagination integrity and expressive note views."""
from dataclasses import replace
from fractions import Fraction
import base64
import json
import random

import pytest
from sonumio.midi_workstation.contracts import (
    MidiWorkstationError,MidiIntegrityError,MidiFormatError,MidiLimitError,
)
from sonumio.midi_workstation.midi_timeline import (
    KIND_NAMES, MidiTimelineIndex, MidiTimelineQuery, NoteTimelineQuery,
    MidiTimelinePage, _decode_cursor, _encode_cursor,
)
from sonumio.midi_workstation.model import MidiEvent,MidiTrack,MidiFile,TimeDivision
from sonumio.midi_workstation.smf import parse_smf,encode_smf


def evt(tick,kind,channel,*bytes):
    return MidiEvent.channel(tick,kind,channel,*bytes)


def source(*tracks,fmt=1,end=960):
    if not tracks:
        tracks=((evt(0,0xC,0,11),evt(0,0x9,0,60,100),
                 evt(100,0xB,0,7,80),evt(120,0x8,0,60,30),
                 evt(160,0x9,0,64,90),evt(280,0x8,0,64,10)),)
    midi=MidiFile(fmt,TimeDivision(480),tuple(
        MidiTrack.from_events(tuple(track),end=end) for track in tracks))
    return parse_smf(encode_smf(midi))


def test_complete_event_summary_and_stats():
    src=source()
    index=MidiTimelineIndex(src)
    report=index.summary()
    assert report['events']==7
    assert report['counts']['note_on']==2
    assert report['counts']['note_off']==2
    assert report['counts']['controller']==1
    assert report['counts']['program']==1
    assert report['source_sha256']==src.sha256
    assert report['pitch_min']==60 and report['pitch_max']==64
    assert index.events==7


def test_event_page_count_and_order():
    idx=MidiTimelineIndex(source())
    page=idx.query_events(MidiTimelineQuery(page_size=2))
    assert page.total==6
    assert [e.tick for e in page.entries]==[0,0]
    assert page.entries[0].kind=='program'
    assert page.next_cursor is not None
    second=idx.query_events(MidiTimelineQuery(page_size=2),cursor=page.next_cursor)
    assert second.offset==2
    assert [x.tick for x in second.entries]==[100,120]
    third=idx.query_events(MidiTimelineQuery(page_size=2),cursor=second.next_cursor)
    assert third.next_cursor is None
    assert [x.tick for x in third.entries]==[160,280]
    assert sum(len(x.entries) for x in (page,second,third))==6


def test_kind_channel_pitch_and_controller_filters():
    idx=MidiTimelineIndex(source())
    assert idx.query_events(MidiTimelineQuery(kinds=('note_on',))).total==2
    assert idx.query_events(MidiTimelineQuery(kinds=('note_on',),minimum_pitch=62)).total==1
    assert idx.query_events(MidiTimelineQuery(channel=1)).total==0
    assert idx.query_events(MidiTimelineQuery(controller_number=7)).total==1
    assert idx.query_events(MidiTimelineQuery(controller_number=8)).total==0


def test_half_open_tick_window_excludes_stop():
    idx=MidiTimelineIndex(source())
    p=idx.query_events(MidiTimelineQuery(start_tick=100,stop_tick=160))
    assert [e.tick for e in p.entries]==[100,120]


def test_track_selection_and_source_local_ordinals():
    s=source((evt(0,0x9,0,60,88),evt(120,0x8,0,60,0)),
             (evt(0,0x9,1,64,99),evt(120,0x8,1,64,0)))
    idx=MidiTimelineIndex(s)
    p=idx.query_events(MidiTimelineQuery(track=1))
    assert len(p.entries)==2
    assert all(e.track==1 and e.ordinal in (0,1) for e in p.entries)


def test_format_two_needs_a_selected_track():
    s=source((evt(0,0x9,0,60,88),evt(120,0x8,0,60,0)),fmt=2)
    idx=MidiTimelineIndex(s)
    with pytest.raises(MidiWorkstationError,match='Format-2'):
        idx.query_events()
    with pytest.raises(MidiWorkstationError,match='Format-2'):
        idx.summary()
    with pytest.raises(MidiWorkstationError,match='Format-2'):
        idx.query_notes()
    assert idx.query_events(MidiTimelineQuery(track=0)).total==2


def test_opaque_sysex_and_meta_payload_is_hidden_by_default():
    meta=MidiEvent.meta(40,0x1,b'untrusted source text')
    sysex=MidiEvent.sysex(55,0xf0,b'\x7d\x01\x02')
    s=source((meta,sysex))
    idx=MidiTimelineIndex(s)
    records=idx.query_events(MidiTimelineQuery(kinds=('meta','sysex'))).entries
    assert len(records)==2
    for e in records:
        assert e.payload_hex is None
        assert e.payload_sha256 and len(e.payload_sha256)==64
        assert e.payload_bytes>0
    shown=idx.query_events(MidiTimelineQuery(kinds=('meta','sysex'),
                                             include_opaque_payload=True)).entries
    assert shown[0].payload_hex==b'untrusted source text'.hex()
    assert shown[1].payload_hex=='7d0102'


def test_end_marker_included_only_with_explicit_flag():
    idx=MidiTimelineIndex(source())
    assert idx.query_events(MidiTimelineQuery(stop_tick=961)).total==6
    included=idx.query_events(MidiTimelineQuery(stop_tick=961,include_end_marker=True))
    assert included.total==7
    assert included.entries[-1].meta_type==0x2f


def test_empty_event_window_is_zero_not_error():
    idx=MidiTimelineIndex(source())
    page=idx.query_events(MidiTimelineQuery(start_tick=900,stop_tick=950))
    assert page.total==0 and page.entries==() and page.next_cursor is None


def test_cursor_checksum_binds_source_and_full_query():
    s=source()
    idx=MidiTimelineIndex(s)
    query=MidiTimelineQuery(page_size=1)
    page=idx.query_events(query)
    cursor=page.next_cursor
    assert cursor is not None
    with pytest.raises(MidiIntegrityError,match='another source or filter'):
        idx.query_events(MidiTimelineQuery(page_size=2),cursor=cursor)
    other=source((evt(0,0x9,0,62,100),evt(100,0x8,0,62,0)))
    with pytest.raises(MidiIntegrityError,match='another source or filter'):
        MidiTimelineIndex(other).query_events(query,cursor=cursor)


def test_cursor_tampering_is_refused():
    idx=MidiTimelineIndex(source())
    query=MidiTimelineQuery(page_size=1)
    cursor=idx.query_events(query).next_cursor
    raw=base64.urlsafe_b64decode(cursor+'='*((-len(cursor))%4))
    doc=json.loads(raw)
    doc['offset']+=100
    tampered=base64.urlsafe_b64encode(json.dumps(doc).encode()).decode().rstrip('=')
    with pytest.raises((MidiFormatError,MidiIntegrityError)):
        idx.query_events(query,cursor=tampered)
    with pytest.raises(MidiFormatError):
        idx.query_events(query,cursor='!!')


def test_cursor_offset_beyond_result_is_rejected():
    idx=MidiTimelineIndex(source())
    q=MidiTimelineQuery(page_size=2)
    cursor=_encode_cursor(idx.source_sha256,q.fingerprint,999,'events')
    with pytest.raises(MidiIntegrityError,match='offset'):
        idx.query_events(q,cursor=cursor)


def test_query_kind_order_is_canonical():
    with pytest.raises(MidiWorkstationError):
        MidiTimelineQuery(kinds=('note_on','controller'))
    with pytest.raises(MidiWorkstationError):
        MidiTimelineQuery(kinds=('note_on','note_on'))
    assert MidiTimelineQuery(kinds=('controller','note_on')).kinds==('controller','note_on')


def test_note_search_reports_exact_real_time():
    idx=MidiTimelineIndex(source())
    p=idx.query_notes()
    assert p.total==2
    note=p.entries[0]
    assert note.pitch==60
    assert Fraction(note.release_microseconds_numerator,note.release_microseconds_denominator)==125000
    assert note.start_tick==0 and note.release_tick==120
    assert p.as_dict()['note_reconstruction_exact'] is False


def test_note_overlap_vs_start_filter():
    idx=MidiTimelineIndex(source())
    overlap=idx.query_notes(NoteTimelineQuery(start_tick=100,stop_tick=110))
    starts=idx.query_notes(NoteTimelineQuery(start_tick=100,stop_tick=110,note_overlap=False))
    assert overlap.total==1
    assert starts.total==0


def test_note_query_pagination_is_source_bound():
    idx=MidiTimelineIndex(source())
    query=NoteTimelineQuery(page_size=1)
    first=idx.query_notes(query)
    assert first.total==2
    second=idx.query_notes(query,cursor=first.next_cursor)
    assert [x.pitch for x in second.entries]==[64]
    assert second.next_cursor is None
    with pytest.raises(MidiIntegrityError):
        idx.query_notes(NoteTimelineQuery(page_size=2),cursor=first.next_cursor)


def test_sustain_mode_changes_audible_note_window():
    s=source((evt(0,0xB,0,64,127),evt(10,0x9,0,60,90),
              evt(100,0x8,0,60,0),evt(200,0xB,0,64,0)))
    idx=MidiTimelineIndex(s)
    audible=idx.query_notes(NoteTimelineQuery(start_tick=150,stop_tick=160))
    physical=idx.query_notes(NoteTimelineQuery(start_tick=150,stop_tick=160,include_sustain=False))
    assert audible.total==1
    assert physical.total==0


def test_midi_source_is_immutable_across_all_queries():
    src=source()
    before=encode_smf(src.midi)
    idx=MidiTimelineIndex(src)
    idx.query_events()
    idx.query_notes()
    idx.summary()
    assert before==encode_smf(src.midi)


@pytest.mark.parametrize('invalid',[
    dict(start_tick=0,stop_tick=0),dict(page_size=0),dict(page_size=257),
    dict(channel=16),dict(track=64),dict(minimum_pitch=99,maximum_pitch=3),
    dict(controller_number=128),dict(kinds=('unknown',)),
    dict(include_opaque_payload=1),dict(include_end_marker=None),
])
def test_invalid_timeline_query_rejected(invalid):
    with pytest.raises(MidiWorkstationError):
        MidiTimelineQuery(**invalid)


@pytest.mark.parametrize('invalid',[
    dict(start_tick=0,stop_tick=0),dict(page_size=0),dict(page_size=257),
    dict(channel=16),dict(track=64),dict(minimum_pitch=120,maximum_pitch=5),
    dict(note_overlap=1),dict(include_sustain='yes'),
])
def test_invalid_note_query_rejected(invalid):
    with pytest.raises(MidiWorkstationError):
        NoteTimelineQuery(**invalid)


def test_randomized_search_page_union_equals_single_page_result():
    rng=random.Random(97)
    for count in (5,17,80,120):
        events=tuple(evt(i*4,0xB,0,7,rng.randrange(128)) for i in range(count))
        src=source(events,end=count*4+1)
        idx=MidiTimelineIndex(src)
        full=idx.query_events(MidiTimelineQuery(page_size=256))
        for pagesize in (1,2,3,7,19):
            q=MidiTimelineQuery(page_size=pagesize)
            cursor=None
            seen=[]
            for _ in range(count+2):
                page=idx.query_events(q,cursor=cursor)
                seen.extend((e.tick,e.ordinal,e.payload_hex) for e in page.entries)
                cursor=page.next_cursor
                if cursor is None:break
            assert seen==[(e.tick,e.ordinal,e.payload_hex) for e in full.entries]


def test_meta_events_do_not_execute_opaque_payload():
    src=source((MidiEvent.meta(10,0x01,b'\x1b[31mFAKE PATH: ../injected'),))
    idx=MidiTimelineIndex(src)
    result=idx.query_events()
    assert result.entries[0].payload_hex is None
    assert result.as_dict()['opaque_binary_executed'] is False
