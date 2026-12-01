from dataclasses import replace
import json
import pytest

from sonumio.audio_core.sample_musical_grid import (
    GridHit, GridLane, GridPattern, GridScore, MeterChange, MeterMap, MusicalPosition,
    ScorePlacement, ScoreTempo, encode_grid_score, parse_grid_score,
)
from sonumio.audio_core.sample_sequence import SequenceError, compile_sequence
from sonumio.audio_core.sample_sequence_io import parse_sequence
from sonumio.audio_core.sample_project_cli import main


def score_fixture():
    meter = MeterMap(480, (MeterChange(1, 4, 4), MeterChange(3, 6, 8)))
    a = GridPattern("drums", 1920, 120, (GridLane(2, (GridHit(2, .6), GridHit(0, .5))),
                                             GridLane(0, (GridHit(0), GridHit(3, offset_ticks=-2)))), 10)
    b = GridPattern("ending", 1440, 120, (GridLane(1, (GridHit(0, reverse=True), GridHit(6))),))
    return GridScore(meter, 4, (ScoreTempo(MusicalPosition(1), 120000), ScoreTempo(MusicalPosition(3), 90000)),
                     (a, b), (ScorePlacement("main", "drums", MusicalPosition(1), 2),
                              ScorePlacement("finish", "ending", MusicalPosition(3), 2)), seed=27)


def test_mixed_meter_and_exact_inverse():
    clock = score_fixture().meter.clock()
    assert [clock.bar_start(bar) for bar in range(1, 6)] == [0, 1920, 3840, 5280, 6720]
    assert clock.tick_at(MusicalPosition(3, 6, 239)) == 5279
    for tick in range(0, 6721, 7):
        assert clock.tick_at(clock.position_at(tick)) == tick
    assert clock.position_at(3840) == MusicalPosition(3)
    assert clock.subdivision_tick(3, 2, 3, 2) == 4240
    with pytest.raises(SequenceError, match="exactly"):
        clock.subdivision_tick(3, 1, 7, 1)
    with pytest.raises(SequenceError, match="current meter"):
        clock.tick_at(MusicalPosition(1, 5))
    with pytest.raises(SequenceError, match="current beat"):
        clock.tick_at(MusicalPosition(3, 1, 240))


def test_score_compile_geometry_and_order():
    score = score_fixture()
    plan = score.compile()
    assert plan.length_ticks == 6720
    assert plan.tempo.points[1].tick == 3840
    assert [(s.tick, s.slice_index) for s in plan.patterns[0].steps] == [(0, 0), (0, 2), (240, 2), (360, 0)]
    assert plan.patterns[0].local_tick(plan.patterns[0].steps[-1]) == 368
    assert plan.placements[1].start_tick == 3840
    result = compile_sequence(plan, 8000)
    assert result.frames == 64000
    assert len(result.events) == 12
    assert parse_grid_score(encode_grid_score(score)) == score
    reversed_lanes = replace(score.patterns[0], lanes=score.patterns[0].lanes[::-1])
    assert reversed_lanes.compile() == plan.patterns[0]


@pytest.mark.parametrize("factory", [lambda: MeterChange(1, 4, 3), lambda: MeterChange(True, 4, 4),
    lambda: MeterMap(1, (MeterChange(1, 4, 8),)), lambda: MeterMap(480, (MeterChange(2, 4, 4),)),
    lambda: MeterMap(480, (MeterChange(1, 4, 4), MeterChange(1, 3, 4))),
    lambda: MeterMap(9600, (MeterChange(1, 32, 1), MeterChange(100, 4, 4))),
    lambda: MusicalPosition(0), lambda: GridHit(True), lambda: GridHit(0, rate=0),
    lambda: GridLane(0, (GridHit(0), GridHit(0))), lambda: GridPattern("x", 7, 2, ()),
    lambda: GridPattern("x", 4, 2, (GridLane(0, (GridHit(2),)),)),
    lambda: GridPattern("x", 4, 2, (GridLane(0, (GridHit(0, offset_ticks=-1),)),)),
    lambda: GridPattern("x", 4, 2, (GridLane(0, ()), GridLane(0, ()))),
    lambda: GridPattern("x", 100000, 1, ())])
def test_invalid_meter_and_grid(factory):
    with pytest.raises(SequenceError):
        factory()


@pytest.mark.parametrize("update", [lambda s: s.update(bars=1), lambda s: s.update(format="bad"),
    lambda s: s["meter"]["changes"][0].update(unknown=1),
    lambda s: s["tempo"][0]["at"].update(beat=2),
    lambda s: s["placements"][1].update(repeats=3),
    lambda s: s["patterns"][0]["lanes"][0]["hits"][0].update(slot=True),
    lambda s: s["patterns"][0].update(grid_ticks=119)])
def test_strict_score_schema(update):
    raw = json.loads(encode_grid_score(score_fixture()))
    update(raw)
    with pytest.raises(SequenceError):
        parse_grid_score(json.dumps(raw).encode())


def test_cli_compile_grid(tmp_path, capsys):
    score = score_fixture()
    path, output = tmp_path / "score.json", tmp_path / "sequence.json"
    path.write_bytes(encode_grid_score(score))
    assert main(["compile-grid", str(path), "--output", str(output), "--expected-output-sha256", "0"*64]) == 2
    assert not output.exists()
    capsys.readouterr()
    assert main(["compile-grid", str(path), "--output", str(output)]) == 0
    assert parse_sequence(output.read_bytes()) == score.compile()
    assert json.loads(capsys.readouterr().out)["meter_metadata_retained"] is False
