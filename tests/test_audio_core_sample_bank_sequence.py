from dataclasses import replace
from fractions import Fraction
import json
import random

import pytest

from sonumio.audio_core.sample_bank_sequence import (
    Arrangement, Pattern, Placement, Step, TempoMap, TempoPoint,
    SequenceError, SequenceLimitError, compile_sequence, half_up,
)
from sonumio.audio_core.sample_bank_sequence_io import (
    arrangement_sha256, encode_arrangement, parse_arrangement, schedule_record,
    schedule_sha256,
)


def basic(*, steps=None, **kwargs):
    if steps is None:
        steps = (Step("kick", 0, 0), Step("snare", 240, 1))
    options = dict(tempo=TempoMap(480, (TempoPoint(0, 500_000),)), end_tick=1920,
                   patterns=(Pattern("beat", 480, steps),),
                   placements=(Placement("a", "beat", 0, 4),), channels=2)
    options.update(kwargs)
    return Arrangement(**options)


def compile_plan(plan, lengths=(100, 120), rate=8000, channels=1):
    return compile_sequence(plan, sample_rate=rate, source_channels=channels,
                            slice_lengths=lengths)


def test_exact_tempo_boundary_and_fractional_clock():
    clock = TempoMap(480, (TempoPoint(0, 500_000), TempoPoint(480, 1_000_000)))
    assert clock.microseconds(240) == 250_000
    assert clock.microseconds(480) == 500_000
    assert clock.microseconds(720) == 1_000_000
    assert clock.microseconds(Fraction(1, 2)) == Fraction(3125, 6)
    assert clock.frame(720, 44100) == 44100


@pytest.mark.parametrize("value,expected", [(Fraction(0), 0), (Fraction(1, 2), 1),
    (Fraction(3, 2), 2), (Fraction(499, 1000), 0), (Fraction(1499, 1000), 1)])
def test_rounding(value, expected):
    assert half_up(value) == expected


def test_tempo_matches_independent_piecewise_oracle():
    rng = random.Random(704)
    for _ in range(30):
        points = [0, *sorted(rng.sample(range(1, 1000), 12))]
        periods = [rng.randint(150_000, 6_000_000) for _ in points]
        clock = TempoMap(960, tuple(TempoPoint(tick, period) for tick, period in zip(points, periods)))
        for tick in rng.sample(range(1000), 20):
            elapsed = sum(Fraction(min(max(tick - start, 0), stop - start) * period, 960)
                          for start, stop, period in zip(points, points[1:] + [1000], periods))
            assert clock.microseconds(tick) == elapsed


def test_absolute_clock_no_cumulative_rounding_drift():
    clock = TempoMap(960, (TempoPoint(0, 487_123),))
    rate = 44100
    last = clock.frame(96000, rate)
    assert last == half_up(Fraction(100 * 487123 * rate, 1_000_000))
    assert sum(clock.frame(tick + 1, rate) - clock.frame(tick, rate)
               for tick in range(9600)) == clock.frame(9600, rate)


def test_repeating_pattern_event_geometry():
    result = compile_plan(basic())
    assert result.output_frames == 16000
    assert [event.start_frame for event in result.triggers] == list(range(0, 16000, 2000))
    assert [event.repetition for event in result.triggers] == [0, 0, 1, 1, 2, 2, 3, 3]
    assert result.peak_polyphony == 1
    assert result.rendered_samples == (100 + 120) * 4 * 2


def test_swing_and_ratchets_compose_before_tempo_mapping():
    pattern = Pattern("p", 480, (Step("x", 0, 0, ratchets=4, ratchet_spacing_ticks=120),),
                      swing_grid_ticks=120, swing_ppm=500_000)
    plan = basic(patterns=(pattern,), placements=(Placement("a", "p", 0),), end_tick=480)
    events = compile_plan(plan).triggers
    assert [event.tick for event in events] == [0, 180, 240, 420]
    assert [event.start_frame for event in events] == [0, 1500, 2000, 3500]


def test_fractional_swing_uses_rational_ticks():
    pattern = Pattern("p", 12, (Step("x", 3, 0),), swing_grid_ticks=3, swing_ppm=250_000)
    assert pattern.swung_tick(3) == Fraction(15, 4)
    assert pattern.swung_tick(4) == 4


def test_probability_is_stable_and_order_independent():
    steps = tuple(Step(f"x{i}", i, 0, probability_ppm=500_000, fade_frames=0)
                  for i in range(20))
    plan = basic(steps=steps)
    first = compile_plan(plan, lengths=(1,))
    reversed_plan = replace(plan, patterns=(replace(plan.patterns[0], steps=steps[::-1]),))
    assert first == compile_plan(reversed_plan, lengths=(1,))
    assert 0 < first.probability_skips < 80
    assert first != compile_plan(replace(plan, seed=1), lengths=(1,))
    assert arrangement_sha256(plan) == arrangement_sha256(reversed_plan)


def test_probability_extremes_and_muting_count_ratchets():
    plan = basic(steps=(Step("never", 0, 0, probability_ppm=0, ratchets=3),
                        Step("always", 50, 1, ratchets=2)),
                 placements=(Placement("a", "beat", 0), Placement("b", "beat", 480, muted=True)))
    result = compile_plan(plan)
    assert len(result.triggers) == 2
    assert result.probability_skips == 3
    assert result.muted_hits == 5


def test_half_open_polyphony_and_overlap():
    plan = basic(steps=(Step("a", 0, 0), Step("b", 12, 0)),
                 placements=(Placement("a", "beat", 0),))
    assert compile_plan(plan, lengths=(100,)).peak_polyphony == 1
    assert compile_plan(plan, lengths=(101,)).peak_polyphony == 2


def test_simultaneous_voice_limit_rejected():
    plan = basic(steps=tuple(Step(f"x{i}", 0, 0) for i in range(65)),
                 placements=(Placement("a", "beat", 0),))
    with pytest.raises(SequenceLimitError, match="polyphony"):
        compile_plan(plan, lengths=(1,))


def test_trigger_count_limit_rejected():
    pattern = Pattern("p", 480, tuple(Step(f"x{i}", i, 0) for i in range(256)))
    plan = basic(patterns=(pattern,), placements=(Placement("a", "p", 0, 9),), end_tick=4320)
    with pytest.raises(SequenceLimitError, match="trigger count"):
        compile_plan(plan, lengths=(1,))


def test_expansion_budget_applies_to_muted_hits():
    pattern = Pattern("p", 480, tuple(Step(f"x{i}", i, 0, ratchets=16) for i in range(256)))
    with pytest.raises(SequenceLimitError, match="expansion"):
        basic(patterns=(pattern,), placements=(Placement("a", "p", 0, 9, muted=True),), end_tick=4320)


def test_rate_tail_and_gain():
    plan = basic(steps=(Step("x", 479, 0, rate=.5, velocity=.8),),
                 placements=(Placement("a", "beat", 0, gain=.5),), end_tick=480)
    with pytest.raises(SequenceError, match="tail"):
        compile_plan(plan, lengths=(100,))
    result = compile_plan(replace(plan, tail_frames=200), lengths=(100,))
    event = result.triggers[0]
    assert event.stop_frame - event.start_frame == 200
    assert event.velocity == .4
    assert result.output_frames == 4200


def test_stereo_topology_fails_closed():
    with pytest.raises(SequenceError, match="downmix"):
        compile_plan(basic(channels=1), channels=2)
    for source, output in ((1, 1), (2, 2)):
        with pytest.raises(SequenceError, match="Panning"):
            compile_plan(basic(steps=(Step("a", 0, 0, pan=.2),), channels=output), channels=source)


def test_even_unplaced_pattern_references_must_be_valid():
    with pytest.raises(SequenceError, match="unknown source slice"):
        compile_plan(basic(steps=(Step("x", 0, 12),), placements=()))


def test_duration_and_memory_limits_before_work():
    with pytest.raises(SequenceLimitError, match="duration"):
        compile_plan(basic(end_tick=480 * 1000))
    with pytest.raises(SequenceLimitError, match="memory"):
        compile_plan(basic(end_tick=480 * 220), rate=192000)


def test_canonical_json_roundtrip_and_receipts():
    plan = basic()
    data = encode_arrangement(plan)
    recovered = parse_arrangement(data)
    assert encode_arrangement(recovered) == data
    assert compile_plan(recovered) == compile_plan(plan)
    receipt = schedule_record(compile_plan(plan))
    assert receipt["triggers"][1]["tick"] == [240, 1]
    assert len(schedule_sha256(compile_plan(plan))) == 64
    assert schedule_sha256(compile_plan(plan)) != schedule_sha256(compile_plan(replace(plan, gain=.2)))


@pytest.mark.parametrize("bad", [b"{}", b"{", b"\xff", b"[]", b'{"schema":NaN}',
    b'{"schema":"a","schema":"b"}', b'{"a":Infinity}', b'{"a":123456789012345678901234}',
    b"[" * 50 + b"]" * 50, b" " * (2 * 1024 * 1024 + 1)])
def test_invalid_json(bad):
    with pytest.raises(SequenceError):
        parse_arrangement(bad)


@pytest.mark.parametrize("target,key,value", [("root", "surprise", 1), ("root", "seed", True),
    ("step", "rate", float("inf")), ("step", "slice_index", False),
    ("step", "probability_ppm", -1), ("tempo", "points", []),
    ("placement", "pattern_id", "missing"), ("pattern", "length_ticks", 2)])
def test_schema_rejects_invalid_semantics(target, key, value):
    record = json.loads(encode_arrangement(basic()))
    item = {"root": record, "step": record["patterns"][0]["steps"][0], "tempo": record["tempo"],
            "placement": record["placements"][0], "pattern": record["patterns"][0]}[target]
    item[key] = value
    with pytest.raises(SequenceError):
        parse_arrangement(json.dumps(record).encode())


@pytest.mark.parametrize("factory", [lambda: TempoMap(480, (TempoPoint(1, 500_000),)),
    lambda: TempoMap(480, (TempoPoint(0, 500_000), TempoPoint(0, 600_000))),
    lambda: Step("bad:id", 0, 0), lambda: Step("ok", True, 0),
    lambda: Step("ok", 0, 0, reverse=1), lambda: Step("ok", 0, 0, rate=10**1000),
    lambda: Pattern("p", 10, (Step("a", 9, 0, ratchets=2),)),
    lambda: Pattern("p", 10, (Step("a", 9, 0),), 3, 750_000),
    lambda: basic(steps=(Step("a", 0, 0), Step("a", 1, 0))),
    lambda: basic(placements=(Placement("a", "beat", 1900),))])
def test_invalid_constructs(factory):
    with pytest.raises(SequenceError):
        factory()
