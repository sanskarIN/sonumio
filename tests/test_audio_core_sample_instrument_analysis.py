import random
from dataclasses import replace
import pytest
from sonumio.audio_core.sample_instrument_analysis import OccupancyIndex, Span, inspect_instrument_score
from sonumio.audio_core.sample_instrument_model import InstrumentNote, InstrumentPart
from sonumio.audio_core.sample_sequence import SequenceError
from test_audio_core_sample_instrument_bundle import project_fixture


@pytest.mark.parametrize('seed',range(10))
def test_interval_index_matches_brute_force(seed):
    rng=random.Random(seed);length=70
    spans=tuple(Span(a,a+rng.randint(1,length-a)) for a in (rng.randrange(length) for _ in range(30)))
    index=OccupancyIndex(spans,length)
    for _ in range(100):
        start=rng.randrange(length);stop=rng.randint(start+1,length)
        expected=[sum(s.start<=i<s.stop for s in spans) for i in range(start,stop)]
        row=index.query(start,stop)
        assert row.active_units==sum(v>0 for v in expected)
        assert row.summed_units==sum(expected)
        assert row.maximum_concurrency==max(expected)
        assert row.starts==sum(start<=s.start<stop for s in spans)
        assert row.stops==sum(start<s.stop<=stop for s in spans)


def test_empty_and_touching():
    index=OccupancyIndex((),12)
    assert index.query(1,10).maximum_concurrency==0
    index=OccupancyIndex((Span(0,5),Span(5,12)),12)
    assert index.query(0,12).maximum_concurrency==1
    assert index.query(0,12).active_units==12
    assert index.query(5,6).starts==1
    with pytest.raises(SequenceError):index.query(1,13)


def test_score_metrics_keep_authored_and_compiled_separate():
    p,_=project_fixture(parts=(InstrumentPart('a','patch'),InstrumentPart('b','patch',muted=True)),
       notes=(InstrumentNote('one','a',0,8,60),InstrumentNote('two','a',4,12,64,chance_per_mille=0),
              InstrumentNote('three','b',2,9,67)))
    result=inspect_instrument_score(p,bins=7)
    overall=result['overall']
    assert overall['notes']==3
    assert overall['voices']==1
    assert overall['realized_note_count']==1
    assert overall['pitch_class_note_ticks'][0]==8
    assert overall['pitch_class_note_ticks'][4]==8
    assert overall['pitch_class_note_ticks'][7]==7
    assert overall['authored_ticks']['maximum_concurrency']==3
    assert overall['compiled_frames']['maximum_concurrency']==1
    assert sum(b['summed_units'] for b in overall['tick_bins'])==23
    assert sum(b['summed_units'] for b in overall['frame_bins'])==overall['compiled_frames']['summed_units']
    assert result['parts'][1]['voices']==0
    assert result['parts'][1]['notes']==1
    assert result['audio_rendered'] is False
