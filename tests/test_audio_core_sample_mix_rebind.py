from dataclasses import replace
import json

import numpy as np
import pytest

from sonumio.audio_core.contracts import make_buffer
from sonumio.audio_core.errors import AudioIntegrityError
from sonumio.audio_core.sample_mix_effects import GainInsert
from sonumio.audio_core.sample_mix_io import parse_recipe
from sonumio.audio_core.sample_mix_rebind import FORMAT, RebindPlan, TrackBinding, migrate_recipe, parse_rebind, _trim_curve
from sonumio.audio_core.sample_mix_render import PreparedMix
from sonumio.audio_core.sample_project_cli import main
from sonumio.audio_core.sample_sequence import SequenceError, TempoMap, TempoPoint
from sonumio.audio_core.sample_sequence_bundle import create_bundle, verify_bundle
from sonumio.audio_core.sample_sequence_preview import GainCurve, GainPoint, FrameRegion
from sonumio.audio_core.sample_sequence_project import SourceIdentity
from sonumio.audio_core.sample_slicer import SampleSlice
from test_audio_core_sample_mix_archive import fixture


def revised(bundle, project=None, sources=None):
    return verify_bundle(create_bundle(project or bundle.project, sources or bundle.sources))


def plan(recipe, target, **kwargs):
    return RebindPlan(recipe.sha256,target.archive_sha256,(TrackBinding('first','first'),TrackBinding('second','second')),**kwargs)


def test_rename_preserves_render_and_node_identity():
    before,recipe=fixture(); p=before.project
    renamed=replace(p,tracks=tuple(replace(t,name='renamed-'+t.name) for t in p.tracks),
                    routes=tuple(replace(r,track='renamed-'+r.track) for r in p.routes))
    after=revised(before,renamed)
    migration=replace(plan(recipe,after),bindings=tuple(TrackBinding(t.name,'renamed-'+t.name) for t in p.tracks))
    result=migrate_recipe(before,after,recipe,migration)
    assert result.recipe.graph.track_names==('renamed-first','renamed-second')
    assert result.recipe.graph.edges==recipe.graph.edges
    assert result.recipe.bundle_sha256==after.archive_sha256
    assert not any(t.asset_changed for t in result.tracks)
    a=PreparedMix(p,before.sources,recipe.graph,recipe.options).render()
    b=PreparedMix(renamed,after.sources,result.recipe.graph,result.recipe.options).render()
    np.testing.assert_array_equal(a.audio.samples,b.audio.samples)
    assert result.as_dict()['audio_equivalence_verified'] is False


@pytest.mark.parametrize('mode',['source','slice'])
def test_asset_change_requires_explicit_permission(mode):
    before,recipe=fixture(); p=before.project; sources=dict(before.sources)
    if mode=='source':
        sources['one']=make_buffer(np.array([.1,.2,.3],dtype=np.float32),8000)
        p=replace(p,sources=tuple(SourceIdentity.from_audio(s.name,sources[s.name]) for s in p.sources))
    else:
        p=replace(p,tracks=(replace(p.tracks[0],slices=(SampleSlice(0,2),)),p.tracks[1]))
    after=revised(before,p,sources)
    with pytest.raises(AudioIntegrityError,match='source or slice'):
        migrate_recipe(before,after,recipe,plan(recipe,after))
    result=migrate_recipe(before,after,recipe,plan(recipe,after,allow_asset_change=True))
    assert result.tracks[0].asset_changed and not result.tracks[1].asset_changed


def test_track_gain_and_region_policy():
    before,recipe=fixture(); p=before.project
    after=revised(before,replace(p,tracks=(replace(p.tracks[0],gain=.4),p.tracks[1]),tail_frames=10))
    result=migrate_recipe(before,after,recipe,plan(recipe,after,region_policy='full'))
    assert result.recipe.options.region==FrameRegion(0,8010)
    assert result.old_frames==8000 and result.new_frames==8010
    assert result.tracks[0].source_gain_changed and not result.tracks[0].asset_changed
    result=migrate_recipe(before,after,recipe,plan(recipe,after,region_policy='explicit',region=FrameRegion(4000,4010)))
    assert result.recipe.options.region==FrameRegion(4000,4010)
    with pytest.raises(SequenceError,match='region exceeds'):
        migrate_recipe(before,after,recipe,plan(recipe,after,region_policy='explicit',region=FrameRegion(8000,8020)))


def automated(recipe):
    c=GainCurve((GainPoint(0,0),GainPoint(7999,2)))
    a,b,m=recipe.graph.nodes
    graph=replace(recipe.graph,nodes=(replace(a,curve=c,inserts=(GainInsert(1,c),)),b,m),
                  edges=(replace(recipe.graph.edges[0],curve=c),recipe.graph.edges[1]))
    return replace(recipe,graph=graph),c


def test_changed_tempo_and_curves():
    before,recipe=fixture(); recipe,curve=automated(recipe); p=before.project
    after=revised(before,replace(p,sequence=replace(p.sequence,tempo=TempoMap(480,(TempoPoint(0,240000),)))))
    with pytest.raises(SequenceError,match='tempo changed'):
        migrate_recipe(before,after,recipe,plan(recipe,after))
    with pytest.raises(SequenceError,match='automation extends'):
        migrate_recipe(before,after,recipe,plan(recipe,after,automation_policy='keep-frames'))
    trimmed=migrate_recipe(before,after,recipe,plan(recipe,after,automation_policy='trim'))
    assert len(trimmed.curves)==3 and {c.action for c in trimmed.curves}=={'trimmed'}
    expected=curve.values(FrameRegion(0,4000))
    np.testing.assert_allclose(trimmed.recipe.graph.nodes[0].curve.values(FrameRegion(0,4000)),expected,rtol=1e-15)
    dropped=migrate_recipe(before,after,recipe,plan(recipe,after,automation_policy='drop'))
    assert {c.action for c in dropped.curves}=={'dropped'}
    assert dropped.recipe.graph.nodes[0].curve is None
    assert dropped.recipe.graph.nodes[0].inserts[0].curve is None
    assert dropped.recipe.graph.edges[0].curve is None
    slower=revised(before,replace(p,sequence=replace(p.sequence,tempo=TempoMap(480,(TempoPoint(0,60000),)))))
    kept=migrate_recipe(before,slower,recipe,plan(recipe,slower,automation_policy='keep-frames'))
    assert {c.action for c in kept.curves}=={'kept'} and kept.tempo_changed
    assert kept.recipe.graph==recipe.graph


@pytest.mark.parametrize('mode',['linear','hold'])
@pytest.mark.parametrize('frames',[1,2,6,12,13,20])
def test_trim_preserves_retained_frame_values(mode,frames):
    c=GainCurve((GainPoint(3,.2),GainPoint(7,.8),GainPoint(13,.1)),mode)
    np.testing.assert_allclose(_trim_curve(c,frames).values(FrameRegion(0,frames)),c.values(FrameRegion(0,frames)),rtol=1e-14)


def test_clock_topology_and_checksum_guards():
    before,recipe=fixture(); p=before.project
    stereo=revised(before,replace(p,channels=2))
    with pytest.raises(SequenceError,match='topology'):
        migrate_recipe(before,stereo,recipe,plan(recipe,stereo))
    with pytest.raises(AudioIntegrityError,match='digest'):
        migrate_recipe(before,before,recipe,replace(plan(recipe,before),expected_bundle_sha256='0'*64))
    with pytest.raises(AudioIntegrityError,match='result digest'):
        migrate_recipe(before,before,recipe,plan(recipe,before,expected_result_sha256='0'*64))
    with pytest.raises(SequenceError,match='every old'):
        migrate_recipe(before,before,recipe,replace(plan(recipe,before),bindings=(TrackBinding('first','first'),)))
    with pytest.raises(SequenceError,match='one-to-one'):
        replace(plan(recipe,before),bindings=(TrackBinding('first','second'),TrackBinding('second','second')))


def raw_plan(recipe,bundle):
    return {'format':FORMAT,'expected_recipe_sha256':recipe.sha256,'expected_bundle_sha256':bundle.archive_sha256,
            'bindings':[{'before':'first','after':'first'},{'before':'second','after':'second'}]}


@pytest.mark.parametrize('change',[lambda r:r.update(format='bad'),lambda r:r.update(extra=True),lambda r:r.update(region_policy='explicit'),lambda r:r.update(allow_asset_change=1),lambda r:r.update(automation_policy='auto'),lambda r:r.update(region={'start':0,'stop':10})])
def test_parse_invalid(change):
    b,r=fixture(); data=raw_plan(r,b); change(data)
    with pytest.raises(SequenceError):
        parse_rebind(json.dumps(data).encode())


def test_cli_rebind(tmp_path,capsys):
    before,recipe=fixture(); after=revised(before,replace(before.project,tail_frames=1))
    a,b,r,p,out=[tmp_path/name for name in ('a.zip','b.zip','r.json','p.json','out.json')]
    a.write_bytes(create_bundle(before.project,before.sources)); b.write_bytes(create_bundle(after.project,after.sources))
    r.write_bytes(recipe.encode()); p.write_text(json.dumps(raw_plan(recipe,after)))
    args=['mix-rebind',str(a),str(b),str(r),str(p),'--output',str(out)]
    assert main(args)==0
    assert json.loads(capsys.readouterr().out)['bundle_sha256']==after.archive_sha256
    saved=out.read_bytes(); assert parse_recipe(saved).bundle_sha256==after.archive_sha256
    assert main(args)!=0
    assert out.read_bytes()==saved and r.read_bytes()==recipe.encode()
