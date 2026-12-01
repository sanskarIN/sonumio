from dataclasses import replace
from itertools import permutations

import numpy as np
import pytest

from sonumio.audio_core.errors import AudioIntegrityError
from sonumio.audio_core.sample_instrument_bundle import create_instrument_bundle, verify_instrument_bundle
from sonumio.audio_core.sample_instrument_io import InstrumentProject
from sonumio.audio_core.sample_instrument_merge import merge_instrument_projects, _topological_order
from sonumio.audio_core.sample_instrument_model import InstrumentNote, InstrumentZone, PerformanceLane, PerformancePoint
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_project import SourceIdentity
from test_audio_core_sample_instrument import fixture, audio


def bundle(project, sources):
    return verify_instrument_bundle(create_instrument_bundle(project, sources))


def setup(**kwargs):
    bank, score, sources, options = fixture(**kwargs)
    return bundle(InstrumentProject(bank, score, options), sources)


def modify(b, *, bank=None, score=None, options=None, sources=None):
    p = b.project
    return bundle(InstrumentProject(bank or p.bank, score or p.score, options or p.options), sources or b.sources)


def merge(b, l, r, resolutions=None):
    return merge_instrument_projects(b, l, r, expected_base_sha256=b.project.sha256,
        expected_left_sha256=l.project.sha256, expected_right_sha256=r.project.sha256,
        resolutions=resolutions)


def change_note(b, **changes):
    notes = tuple(replace(n, **changes) for n in b.project.score.notes)
    return modify(b, score=replace(b.project.score, notes=notes))


def test_independent_fields_merge_with_source_binding():
    b = setup()
    l = change_note(b, key=61)
    r = change_note(b, velocity=90)
    result = merge(b, l, r)
    assert result.ready and not result.conflicts
    assert result.project.score.notes[0] == replace(b.project.score.notes[0], key=61, velocity=90)
    assert result.summary()['pcm_modified'] is False
    np.testing.assert_array_equal(result.sources['src'].samples, b.sources['src'].samples)
    assert b.project.score.notes[0].key == 60


@pytest.mark.parametrize('side,expected',[('base',60),('left',61),('right',62)])
def test_conflict_resolution(side, expected):
    b = setup(); l = change_note(b,key=61); r = change_note(b,key=62)
    pending = merge(b,l,r)
    assert not pending.ready and pending.project is None
    conflict = pending.conflicts[0]
    assert conflict.path == '/score/notes/note/key'
    assert conflict.base == {'present':True,'value':60}
    assert pending.summary()['unresolved_conflicts'] == 1
    result = merge(b,l,r,{conflict.path:side})
    assert result.ready and result.project.score.notes[0].key == expected
    assert result.summary()['unresolved_conflicts'] == 0


def test_delete_versus_edit_and_explicit_missing_value():
    b = setup(); l = modify(b,score=replace(b.project.score,notes=())); r = change_note(b,key=61)
    pending=merge(b,l,r)
    c=pending.conflicts[0]
    assert c.kind == 'delete-versus-edit' and not c.left['present']
    assert merge(b,l,r,{c.path:'left'}).project.score.notes == ()
    assert merge(b,l,r,{c.path:'right'}).project.score.notes[0].key == 61


def test_new_distinct_notes_merge_in_order():
    b=setup(); s=b.project.score
    l=modify(b,score=replace(s,notes=(*s.notes,InstrumentNote('l','main',9,12,60))))
    r=modify(b,score=replace(s,notes=(*s.notes,InstrumentNote('r','main',13,15,60))))
    assert tuple(n.name for n in merge(b,l,r).project.score.notes)==('note','l','r')


def test_concurrent_same_identity_addition_is_not_silently_combined():
    b=setup(); s=b.project.score
    l=modify(b,score=replace(s,notes=(*s.notes,InstrumentNote('new','main',9,12,60))))
    r=modify(b,score=replace(s,notes=(*s.notes,InstrumentNote('new','main',9,12,61))))
    c=merge(b,l,r).conflicts[0]
    assert c.kind == 'concurrent-addition' and not c.base['present']
    assert merge(b,l,r,{c.path:'base'}).project.score.notes==s.notes


def test_note_pointer_escaping_and_resolution_validation():
    b=setup(notes=(InstrumentNote('a','main',0,8,60),))
    l=change_note(b,key=61); r=change_note(b,key=62)
    with pytest.raises(SequenceError,match='active conflict'):
        merge(b,l,r,{'/score/notes/a/gain':'left'})
    with pytest.raises(SequenceError,match='invalid merge'):
        merge(b,l,r,{'/score/notes/a/key':'ours'})


def test_guard_expected_project_checksum():
    b=setup()
    with pytest.raises(AudioIntegrityError):
        merge_instrument_projects(b,b,b,expected_base_sha256='0'*64,
            expected_left_sha256=b.project.sha256,expected_right_sha256=b.project.sha256)


def test_cross_constraint_failure_never_returns_invalid_project():
    b=setup(); s=b.project.score
    l=modify(b,score=replace(s,length_ticks=10)); r=change_note(b,stop_tick=12)
    result=merge(b,l,r)
    assert not result.ready and not result.conflicts
    assert 'exceeds score' in result.validation_error


def test_asset_identity_replacement_and_note_change():
    b=setup(); s=b.project.score
    a=audio(np.ones(16)*.25)
    l=modify(b,bank=replace(b.project.bank,assets=(SourceIdentity.from_audio('src',a),)),sources={'src':a})
    r=change_note(b,velocity=111)
    result=merge(b,l,r)
    assert result.ready
    assert result.project.bank.assets == l.project.bank.assets
    np.testing.assert_array_equal(result.sources['src'].samples,a.samples)
    assert result.project.score.notes[0].velocity==111


def test_disjoint_control_points_merge_chronologically():
    lane=PerformanceLane('main','expression',(PerformancePoint(0,1),))
    b=setup(controls=(lane,)); s=b.project.score
    l=modify(b,score=replace(s,controls=(replace(lane,points=(*lane.points,PerformancePoint(7,.5))),)))
    r=modify(b,score=replace(s,controls=(replace(lane,points=(*lane.points,PerformancePoint(3,.75))),)))
    assert tuple(p.tick for p in merge(b,l,r).project.score.controls[0].points)==(0,3,7)


def test_order_changes_preserved_when_other_branch_modifies_zone():
    zones=tuple(InstrumentZone(n,'src',0,16,alternate_group='rr') for n in ('a','b','c'))
    b=setup(zones=zones); p=b.project.bank.programs[0]
    l=modify(b,bank=replace(b.project.bank,programs=(replace(p,zones=(zones[2],zones[0],zones[1])),)))
    r=modify(b,bank=replace(b.project.bank,programs=(replace(p,zones=(replace(zones[0],gain=.5),*zones[1:])),)))
    result=merge(b,l,r)
    assert result.ready
    assert tuple(z.name for z in result.project.bank.programs[0].zones)==('c','a','b')
    assert result.project.bank.programs[0].zones[1].gain==.5


def test_incompatible_round_robin_order_requires_resolution():
    zones=tuple(InstrumentZone(n,'src',0,16,alternate_group='rr') for n in ('a','b','c'))
    b=setup(zones=zones); p=b.project.bank.programs[0]
    def order(indices):
        return modify(b,bank=replace(b.project.bank,programs=(replace(p,zones=tuple(zones[i] for i in indices)),)))
    l=order((1,0,2));r=order((0,2,1))
    c=merge(b,l,r).conflicts[0]
    assert c.path=='/bank/programs/patch/zones/@order'
    assert c.kind=='incompatible-order'
    assert merge(b,l,r,{c.path:'right'}).project.bank==r.project.bank


def test_simultaneous_ordered_insertions_at_distinct_positions():
    zones=tuple(InstrumentZone(n,'src',0,16,alternate_group='rr') for n in ('a','b','c'))
    b=setup(zones=zones);p=b.project.bank.programs[0]
    l=modify(b,bank=replace(b.project.bank,programs=(replace(p,zones=(zones[0],replace(zones[0],name='x'),*zones[1:])),)))
    r=modify(b,bank=replace(b.project.bank,programs=(replace(p,zones=(*zones[:2],replace(zones[0],name='y'),zones[2])),)))
    result=merge(b,l,r)
    assert tuple(z.name for z in result.project.bank.programs[0].zones)==('a','x','b','y','c')


def test_topological_solver_against_exhaustive_small_graph():
    nodes=('a','b','c','d'); priority=dict(zip(nodes,range(4)))
    graphs=[(('a','b'),('c','d')), (('a','b'),('b','c'),('c','a')), (('b','a'),('c','a')), ()]
    for edges in graphs:
        valid=[p for p in permutations(nodes) if all(p.index(a)<p.index(b) for a,b in edges)]
        assert _topological_order(nodes,edges,priority)==(min(valid) if valid else None)
