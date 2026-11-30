from dataclasses import replace
import json

import numpy as np
import pytest

from sonumio.audio_core.errors import AudioIntegrityError
from sonumio.audio_core.sample_instrument_bundle import read_instrument_bundle
from sonumio.audio_core.sample_instrument_edit import FORMAT, apply_instrument_edits, publish_instrument_edits
from sonumio.audio_core.sample_instrument_model import InstrumentNote, InstrumentPart, PerformanceLane, PerformancePoint, SampleLoop
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_project import _json, pcm_bytes
from test_audio_core_sample_instrument_bundle import bundled, project_fixture


def edit(p,*ops,sha=None):
    return _json({"format":FORMAT,"expected_sha256":p.sha256 if sha is None else sha,"operations":list(ops)})


def test_note_part_program_and_zone_transaction_preserves_sources():
    p,s=project_fixture()
    operations=(
        {"op":"rename-program","name":"patch","new_name":"instrument"},
        {"op":"rename-part","name":"main","new_name":"lead"},
        {"op":"rename-note","name":"note","new_name":"first"},
        {"op":"rename-zone","program":"instrument","name":"a","new_name":"region"},
        {"op":"update-zone","program":"instrument","name":"region","changes":{"gain":.5,"loop":{"start":2,"stop":12,"mode":"forward"}}},
        {"op":"update-program","name":"instrument","changes":{"gain":.8}},
        {"op":"update-note","name":"first","changes":{"stop_tick":10,"velocity":80}},
        {"op":"update-part","name":"lead","changes":{"gain":.7}},
        {"op":"add-note","note":{"name":"second","part":"lead","start_tick":12,"stop_tick":16,"key":60}},
        {"op":"set-options","changes":{"master_gain":.8}},
    )
    r=apply_instrument_edits(p,edit(p,*operations));q=r.project
    assert r.operations==10 and r.changed and r.previous_sha256==p.sha256
    assert q.bank.assets==p.bank.assets and q.bank.programs[0].name=="instrument"
    assert q.bank.programs[0].zones[0].loop==SampleLoop(2,12)
    assert q.score.parts[0].name=="lead" and q.score.parts[0].program=="instrument"
    assert [n.name for n in q.score.notes]==["first","second"]
    assert all(n.part=="lead" for n in q.score.notes)
    assert p.score.parts[0].name=="main" and p.bank.programs[0].zones[0].loop is None
    assert r.as_dict()["source_identities_unchanged"]


def test_transaction_can_reassign_program_before_removing_old_one():
    p,s=project_fixture()
    r=apply_instrument_edits(p,edit(p,
        {"op":"add-program","program":{"name":"new","zones":[{"name":"z","source":"src","start":0,"stop":16}]}},
        {"op":"update-part","name":"main","changes":{"program":"new"}},
        {"op":"remove-program","name":"patch"}))
    assert [x.name for x in r.project.bank.programs]==["new"]
    assert r.project.score.parts[0].program=="new"
    with pytest.raises(SequenceError,match="still assigned"):
        apply_instrument_edits(p,edit(p,{"op":"remove-program","name":"patch"}))


def test_add_remove_zone_and_local_program_constraints():
    p,s=project_fixture()
    result=apply_instrument_edits(p,edit(p,
        {"op":"add-zone","program":"patch","zone":{"name":"b","source":"src","start":4,"stop":12}},
        {"op":"remove-zone","program":"patch","name":"a"}))
    assert [z.name for z in result.project.bank.programs[0].zones]==["b"]
    with pytest.raises(SequenceError):
        apply_instrument_edits(p,edit(p,{"op":"remove-zone","program":"patch","name":"a"}))


def test_rename_part_remaps_controls_and_explicit_cascade():
    lane=PerformanceLane("main","expression",(PerformancePoint(0,.5),))
    p,s=project_fixture(controls=(lane,))
    r=apply_instrument_edits(p,edit(p,{"op":"rename-part","name":"main","new_name":"new"}))
    assert r.project.score.controls[0].part=="new" and r.project.score.notes[0].part=="new"
    with pytest.raises(SequenceError,match="cascade"):
        apply_instrument_edits(p,edit(p,{"op":"remove-part","name":"main"}))
    r=apply_instrument_edits(p,edit(p,{"op":"add-part","part":{"name":"empty","program":"patch"}},
                                  {"op":"remove-part","name":"main","cascade":True}))
    assert r.project.score.parts==(InstrumentPart("empty","patch"),)
    assert r.project.score.notes==() and r.project.score.controls==()


def test_control_point_insert_replace_remove_and_put():
    p,s=project_fixture()
    r=apply_instrument_edits(p,edit(p,
        {"op":"set-control-point","part":"main","control":"bend","tick":7,"value":.1},
        {"op":"set-control-point","part":"main","control":"bend","tick":2,"value":.2},
        {"op":"set-control-point","part":"main","control":"bend","tick":7,"value":.3},
        {"op":"remove-control-point","part":"main","control":"bend","tick":2},
        {"op":"put-control","lane":{"part":"main","control":"expression","points":[{"tick":0,"value":.5}]}}))
    assert r.project.score.controls==(PerformanceLane("main","bend",(PerformancePoint(7,.3),)),
        PerformanceLane("main","expression",(PerformancePoint(0,.5),)))
    q=r.project
    out=apply_instrument_edits(q,edit(q,{"op":"remove-control-point","part":"main","control":"bend","tick":7},
                                      {"op":"remove-control","part":"main","control":"expression"})).project
    assert out.score.controls==()


def test_note_transform_operations_and_timeline_reports():
    notes=(InstrumentNote("a","main",3,6,60,80),InstrumentNote("b","main",3,6,64,90))
    p,s=project_fixture(notes=notes,length=64)
    ops=(
        {"op":"arpeggiate-chord","names":["a","b"],"step_ticks":3,"gate_ticks":2},
        {"op":"quantize-notes","names":["a","b"],"settings":{"grid_ticks":4}},
        {"op":"transpose-notes","names":["a"],"semitones":-2},
        {"op":"scale-velocity","names":["b"],"numerator":1,"denominator":2},
        {"op":"scale-timing","names":["a"],"settings":{"numerator":2,"denominator":1,"mode":"duration"}},
        {"op":"shift-notes","names":["b"],"offset_ticks":4},
        {"op":"duplicate-notes","names":["a"],"prefix":"copy","offset_ticks":20},
        {"op":"humanize-notes","names":["copy-1-a"],"settings":{"seed":5}},
        {"op":"legato-notes","names":["a"],"gap_ticks":1},
        {"op":"insert-ticks","at":0,"ticks":4},
        {"op":"delete-ticks","start":0,"stop":4},
        {"op":"convert-ppq","ppq":8000},
        {"op":"extract-ticks","start":0,"stop":100,"crossing":"clip"},
    )
    r=apply_instrument_edits(p,edit(p,*ops))
    assert len(r.timeline_reports)==4 and r.project.score.tempo.ppq==8000
    assert r.project.score.length_ticks==100
    n={note.name:note for note in r.project.score.notes}
    assert n["a"].key==58 and n["b"].velocity==45
    assert (n["a"].start_tick,n["a"].stop_tick)==(8,22)
    assert "copy-1-a" in n


def test_change_clock_score_and_options_as_one_transaction():
    p,s=project_fixture()
    r=apply_instrument_edits(p,edit(p,{"op":"set-score","changes":{"length_ticks":40,"tail_frames":2,"seed":99}},
        {"op":"set-tempo","tempo":{"ppq":4000,"points":[{"tick":0,"milli_bpm":120000},{"tick":20,"milli_bpm":60000}]}},
        {"op":"set-options","changes":{"sample_rate":16000,"channels":2}}))
    assert r.project.score.seed==99 and r.project.score.tail_frames==2
    assert r.project.options.sample_rate==16000 and r.project.options.channels==2


@pytest.mark.parametrize("op",[
    {"op":"unknown"},{"op":"add-note","note":{"name":"note","part":"main","start_tick":1,"stop_tick":2,"key":60}},
    {"op":"update-note","name":"note","changes":{"name":"hidden"}},
    {"op":"remove-notes","names":["missing"]},{"op":"set-options","changes":{}},
    {"op":"update-zone","program":"patch","name":"a","changes":{"source":"missing"}},
    {"op":"set-control-point","part":"main","control":"sustain","tick":3,"value":.5},
    {"op":"remove-control-point","part":"main","control":"bend","tick":0},
    {"op":"rename-part","name":"main","new_name":"main"},
    {"op":"update-part","name":"main","changes":{"program":"missing"}},
    {"op":"set-score","changes":{"length_ticks":1}},
])
def test_invalid_transactions_reject_without_changing_original(op):
    p,s=project_fixture();before=p.encode()
    with pytest.raises(SequenceError):
        apply_instrument_edits(p,edit(p,{"op":"set-options","changes":{"master_gain":.7}},op))
    assert p.encode()==before


def test_stale_digest_and_empty_transaction_are_rejected():
    p,_=project_fixture()
    with pytest.raises(AudioIntegrityError): apply_instrument_edits(p,edit(p,{"op":"set-score","changes":{"seed":3}},sha="0"*64))
    with pytest.raises(SequenceError): apply_instrument_edits(p,edit(p))


def test_publish_edits_keeps_pcm_and_failed_output_does_not_replace(tmp_path):
    b=bundled();p=b.project;path=tmp_path/"updated.zip"
    data=edit(p,{"op":"update-note","name":"note","changes":{"gain":.5}})
    path.write_bytes(b"old")
    with pytest.raises(AudioIntegrityError): publish_instrument_edits(path,b,data,expected_sha256="0"*64,overwrite=True)
    assert path.read_bytes()==b"old"
    r,out=publish_instrument_edits(path,b,data,overwrite=True)
    q=read_instrument_bundle(path,expected_sha256=out.archive_sha256)
    assert q.project==r.project and pcm_bytes(q.sources["src"])==pcm_bytes(b.sources["src"])
    np.testing.assert_array_equal(q.prepare().render().audio.samples,b.prepare().render().audio.samples*.5)
