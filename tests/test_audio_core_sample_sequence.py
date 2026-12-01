from dataclasses import replace
from fractions import Fraction
import json
import random

import pytest

from sonumio.audio_core.sample_sequence import (
    MAX_EVENTS, Pattern, Placement, SequenceError, SequencePlan, Step,
    TempoMap, TempoPoint, compile_sequence,
)
from sonumio.audio_core.sample_sequence_io import (
    MAX_JSON_BYTES, encode_sequence, parse_sequence,
)


def plan(*, seed=0, steps=None, placements=None):
    if steps is None:
        steps = (Step(0, 0), Step(240, 1), Step(480, 0))
    pattern = Pattern("beat", 960, steps, 240, 60)
    if placements is None:
        placements = (Placement("first", "beat", 0, 2),)
    return SequencePlan(TempoMap(480, (TempoPoint(0, 120_000),)),
                        1920, (pattern,), placements, seed)


def test_exact_tempo_boundary():
    clock = TempoMap(480, (TempoPoint(0, 120_000), TempoPoint(480, 60_000))).clock(48000)
    assert clock.exact_frame(479) == 23950
    assert clock.frame(480) == 24000
    assert clock.frame(481) == 24100
    assert clock.frame(960) == 72000
    assert clock.first_tick_at_or_after(24001, 960) == 481
    assert clock.first_tick_at_or_after(0, 960) == 0
    with pytest.raises(SequenceError):
        clock.first_tick_at_or_after(72001, 960)


def test_rational_rounding_is_not_accumulated():
    clock = TempoMap(480, (TempoPoint(0, 137_123),)).clock(44100)
    for tick in (0, 1, 7, 480, 960, 100_000):
        expected = Fraction(44100 * 60_000 * tick, 137_123 * 480)
        assert clock.exact_frame(tick) == expected
        assert clock.frame(tick) == int(expected + Fraction(1, 2))


def test_half_tie_future_and_collisions():
    clock = TempoMap(9600, (TempoPoint(0, 100_000),)).clock(8000)
    assert clock.exact_frame(1) == Fraction(1, 2)
    assert [clock.frame(t) for t in range(5)] == [0, 1, 1, 2, 2]
    assert clock.first_tick_at_or_after(1, 4) == 1


def test_random_tempo_reference():
    rng = random.Random(71)
    for _ in range(25):
        starts = [0] + sorted(rng.sample(range(1, 4000), 8))
        ppq = rng.randint(1, 9600)
        rate = rng.choice([8000, 24000, 44100, 192000])
        points = tuple(TempoPoint(t, rng.randint(20_000, 400_000)) for t in starts)
        clock = TempoMap(ppq, points).clock(rate)
        for tick in [0, *starts, *[rng.randint(0, 5000) for _ in range(20)]]:
            expected = Fraction(0)
            for i, point in enumerate(points):
                end = points[i + 1].tick if i + 1 < len(points) else tick
                span = max(0, min(tick, end) - point.tick)
                expected += Fraction(span * rate * 60_000, point.milli_bpm * ppq)
            assert clock.exact_frame(tick) == expected
            assert clock.frame(tick) == int(expected + Fraction(1, 2))
            first = clock.first_tick_at_or_after(clock.frame(tick), tick)
            assert first <= tick
            assert clock.frame(first) == clock.frame(tick)
            if first:
                assert clock.frame(first - 1) < clock.frame(tick)


def test_repeat_swing_and_tail():
    result = compile_sequence(plan(), 24000, tail_frames=17)
    assert result.frames == 48017
    assert [e.tick for e in result.events] == [0, 300, 480, 960, 1260, 1440]
    assert [e.frame for e in result.events] == [0, 7500, 12000, 24000, 31500, 36000]
    assert result.candidate_count == 6
    assert result.skipped_count == 0
    assert [e.repeat_index for e in result.events] == [0, 0, 0, 1, 1, 1]


def test_microtiming_unaligned_step_and_gain():
    p = plan(steps=(Step(241, 0, velocity=.8, offset_ticks=-5),
                    Step(240, 1, velocity=.6, offset_ticks=2)),
             placements=(Placement("first", "beat", 0, 1, .5),))
    result = compile_sequence(p, 24000)
    assert [e.tick for e in result.events] == [236, 302]
    assert [e.velocity for e in result.events] == pytest.approx([.4, .3])


def test_tempo_change_inside_pattern():
    p = replace(plan(), tempo=TempoMap(480, (TempoPoint(0, 120000), TempoPoint(480, 60000))))
    result = compile_sequence(p, 24000)
    assert [e.frame for e in result.events] == [0, 7500, 12000, 36000, 51000, 60000]
    assert result.frames == 84000


def test_probability_endpoints_and_seed_reproducibility():
    steps = tuple(Step(i, i, chance_per_mille=500) for i in range(100))
    steps += (Step(200, 100, chance_per_mille=0), Step(201, 101))
    p = plan(seed=17, steps=steps)
    a = compile_sequence(p, 24000)
    assert a == compile_sequence(p, 24000)
    assert a != compile_sequence(replace(p, seed=18), 24000)
    assert all(e.step.slice_index != 100 for e in a.events)
    assert sum(e.step.slice_index == 101 for e in a.events) == 2
    assert len(a.events) + a.skipped_count == a.candidate_count == 204


def test_probability_independent_of_placement_order():
    p = plan(seed=9, steps=tuple(Step(i, 0, chance_per_mille=500) for i in range(20)),
             placements=(Placement("z", "beat", 0), Placement("a", "beat", 0)))
    a = compile_sequence(p, 24000)
    assert a == compile_sequence(replace(p, placements=p.placements[::-1]), 24000)
    reduced = compile_sequence(replace(p, placements=p.placements[:1]), 24000)
    assert reduced.events == tuple(e for e in a.events if e.placement == "z")


def test_colliding_events_stable_order():
    p = plan(steps=(Step(0, 0), Step(0, 1)),
             placements=(Placement("z", "beat", 0), Placement("a", "beat", 0)))
    assert [(e.placement, e.step_index) for e in compile_sequence(p, 24000).events] == [
        ("a", 0), ("a", 1), ("z", 0), ("z", 1),
    ]


@pytest.mark.parametrize("kwargs", [
    {"tick": True}, {"tick": -1}, {"slice_index": 1024}, {"velocity": float("nan")},
    {"velocity": True}, {"rate": float("inf")}, {"rate": 0}, {"pan": 1.1},
    {"reverse": 1}, {"fade_frames": -1}, {"chance_per_mille": 1001}, {"offset_ticks": -9601},
])
def test_invalid_steps(kwargs):
    with pytest.raises(SequenceError):
        Step(**({"tick": 0, "slice_index": 0} | kwargs))


@pytest.mark.parametrize("points", [(), (TempoPoint(1, 120000),),
    (TempoPoint(0, 120000), TempoPoint(0, 60000)),
    (TempoPoint(0, 120000), TempoPoint(3, 60000), TempoPoint(2, 60000))])
def test_invalid_tempo_maps(points):
    with pytest.raises(SequenceError):
        TempoMap(480, points)


def test_invalid_geometry_and_duplicates():
    with pytest.raises(SequenceError):
        Pattern("beat", 960, (Step(0, 0, offset_ticks=-1),))
    with pytest.raises(SequenceError):
        Pattern("beat", 500, (Step(480, 0),), 160, 100)
    with pytest.raises(SequenceError):
        plan(placements=(Placement("x", "missing", 0),))
    with pytest.raises(SequenceError):
        plan(placements=(Placement("x", "beat", 0, 3),))
    with pytest.raises(SequenceError):
        plan(placements=(Placement("x", "beat", 0), Placement("x", "beat", 960)))
    p = plan()
    with pytest.raises(SequenceError):
        replace(p, patterns=(p.patterns[0], p.patterns[0]))
    with pytest.raises(SequenceError):
        replace(p, tempo=TempoMap(480, (TempoPoint(0, 120000), TempoPoint(1920, 60000))))


def test_candidate_and_render_limits():
    pattern = Pattern("beat", 1, tuple(Step(0, 0) for _ in range(512)))
    tempo = TempoMap(480, (TempoPoint(0, 120000),))
    with pytest.raises(SequenceError, match="candidate"):
        SequencePlan(tempo, 100, (pattern,), (Placement("x", "beat", 0, 100),))
    p = SequencePlan(tempo, 10, (pattern,), (Placement("x", "beat", 0, 4),))
    assert len(compile_sequence(p, 24000).events) == MAX_EVENTS
    with pytest.raises(SequenceError, match="trigger"):
        compile_sequence(replace(p, placements=(Placement("x", "beat", 0, 5),)), 24000)
    with pytest.raises(SequenceError, match="duration"):
        compile_sequence(replace(p, length_ticks=1_000_000), 24000)


def test_endpoint_rounding_requires_tail():
    p = SequencePlan(TempoMap(9600, (TempoPoint(0, 100000),)), 2,
                     (Pattern("x", 2, (Step(1, 0),)),), (Placement("p", "x", 0),))
    with pytest.raises(SequenceError, match="endpoint"):
        compile_sequence(p, 8000)
    assert compile_sequence(p, 8000, tail_frames=1).events[0].frame == 1


def test_silent_plan():
    result = compile_sequence(plan(steps=()), 24000)
    assert result.frames == 48000
    assert result.events == ()
    assert result.candidate_count == 0


def test_json_roundtrip_canonical():
    p = plan(seed=42)
    data = encode_sequence(p)
    assert parse_sequence(data) == p
    assert encode_sequence(parse_sequence(data)) == data
    raw = json.loads(data)
    assert raw["format"] == "sonumio-sample-sequence-v1"
    assert compile_sequence(parse_sequence(data), 24000) == compile_sequence(p, 24000)


@pytest.mark.parametrize("data", [b"", b"\xff", b"{", b"[]", b'{"x": 0, "x": 1}',
    b'{"seed": NaN}', b'{"seed": Infinity}', b"[" * 2000 + b"]" * 2000])
def test_malformed_json(data):
    with pytest.raises(SequenceError):
        parse_sequence(data)


def test_json_strict_keys_types_and_size():
    raw = json.loads(encode_sequence(plan()))
    for mutation in [
        {"format": "future"}, {"length_ticks": True}, {"unknown": 1}, {"patterns": {}},
        {"placements": [{"name": "x", "pattern": "beat", "start_tick": 0, "unknown": 1}]},
        {"tempo": {"ppq": 480, "points": [{"tick": 0, "milli_bpm": 120000, "extra": 1}]}},
    ]:
        with pytest.raises(SequenceError):
            parse_sequence(json.dumps(raw | mutation).encode())
    with pytest.raises(SequenceError):
        parse_sequence(b" " * (MAX_JSON_BYTES + 1))


def test_json_defaults():
    raw = {"format": "sonumio-sample-sequence-v1", "length_ticks": 480,
           "tempo": {"ppq": 480, "points": [{"tick": 0, "milli_bpm": 120000}]},
           "patterns": [{"name": "a", "length_ticks": 480, "steps": [{"tick": 0, "slice_index": 0}]}],
           "placements": [{"name": "a", "pattern": "a", "start_tick": 0}]}
    p = parse_sequence(json.dumps(raw).encode())
    assert p.seed == 0
    assert p.patterns[0].steps == (Step(0, 0),)
    assert compile_sequence(p, 24000).frames == 12000
