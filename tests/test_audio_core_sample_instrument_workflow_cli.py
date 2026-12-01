"""Exercise the public CLI paths, not only their internal workflow functions."""
from hashlib import sha256
import json

import pytest

from sonumio.audio_core.sample_instrument_bundle import create_instrument_bundle, read_instrument_bundle
from sonumio.audio_core.sample_instrument_cli import main
from sonumio.audio_core.sample_instrument_history_io import read_instrument_history
from sonumio.audio_core.sample_instrument_library import read_bank_library
from sonumio.audio_core.sample_instrument_quality import InstrumentQualityPolicy
from sonumio.audio_core.sample_mix_quality import QualityRule
from sonumio.audio_core.sample_sequence_preview import FrameRegion
from test_audio_core_sample_instrument_merge import setup, change_note
from test_audio_core_sample_instrument_batch import plan as batch_plan
from test_audio_core_sample_instrument_recording import plan as recording_plan, KeyOn, KeyOff
from test_audio_core_sample_instrument_sf2 import sf2, plan as sf2_plan
from test_audio_core_sample_instrument_tuning import scl


def write_bundle(path,b):
    path.write_bytes(create_instrument_bundle(b.project,b.sources));return path


def call(capsys,*args,code=0):
    assert main([str(a) for a in args])==code
    captured=capsys.readouterr()
    if code==2:
        assert not captured.out and captured.err
        return captured.err
    assert not captured.err
    return json.loads(captured.out)


def test_cli_history_commit_merge_extract(tmp_path,capsys):
    base=setup();left=change_note(base,key=61);right=change_note(base,velocity=90)
    bp=write_bundle(tmp_path/'base.zip',base);lp=write_bundle(tmp_path/'left.zip',left);rp=write_bundle(tmp_path/'right.zip',right)
    p=tmp_path/'h0.zip';summary=call(capsys,'history-init',bp,'--output',p)
    def next_(command,*args):
        nonlocal p,summary
        output=tmp_path/f'h{int(p.stem[1:])+1}.zip'
        summary=call(capsys,command,p,*args,'--expected-sha256',summary['archive_sha256'],
            '--expected-head',summary['head'],'--output',output)
        p=output
        return summary
    next_('history-branch','other')
    next_('history-commit',lp,'--expected-bundle-sha256',left.archive_sha256)
    next_('history-checkout','other')
    next_('history-commit',rp,'--expected-bundle-sha256',right.archive_sha256)
    other=summary['head']
    next_('history-checkout','main')
    result=next_('history-merge','other','--expected-incoming',other)
    assert result['merge']['status']=='merged' and result['merge_count']==1
    log=call(capsys,'history-log',p,'--revisions');assert len(log['revisions'])==4
    out=tmp_path/'result.zip';call(capsys,'history-extract',p,'--output',out)
    note=read_instrument_bundle(out).project.score.notes[0]
    assert (note.key,note.velocity)==(61,90)
    assert read_instrument_history(p).history.head==result['head']
    error=call(capsys,'history-branch',p,'old','--expected-sha256','0'*64,'--expected-head',result['head'],
        '--output',tmp_path/'bad.zip',code=2)
    assert 'digest mismatch' in error and not (tmp_path/'bad.zip').exists()


def test_cli_merge_conflicts_and_atomic_output(tmp_path,capsys):
    base=setup();left=change_note(base,key=61);right=change_note(base,key=62)
    args=[]
    for name,b in [('base',base),('left',left),('right',right)]:
        args.append(write_bundle(tmp_path/f'{name}.zip',b))
    flags=[f'--expected-{name}' for name in ('base','left','right')]
    for f,b in zip(flags,(base,left,right)):
        args.extend([f,b.project.sha256])
    out=tmp_path/'out.zip';out.write_bytes(b'keep')
    pending=call(capsys,'merge',*args,'--output',out,'--overwrite',code=1)
    assert not pending['ready'] and not pending['published'] and out.read_bytes()==b'keep'
    path=tmp_path/'resolve.json';path.write_text(json.dumps({pending['conflicts'][0]['path']:'left'}))
    result=call(capsys,'merge',*args,'--resolutions',path,'--output',out,'--overwrite')
    assert result['published'] and read_instrument_bundle(out).project.score.notes[0].key==61


def test_cli_tuning_bank_and_rebinding(tmp_path,capsys):
    b=setup();source=write_bundle(tmp_path/'project.zip',b)
    scale=tmp_path/'scale.scl';scale.write_bytes(scl(*(f'{100*i}.0' for i in range(1,13))))
    result=call(capsys,'tuning-inspect',scale);assert result['maximum_offset_cents']==0
    retuned=tmp_path/'tuned.zip';call(capsys,'tuning-apply',source,scale,'--program','patch',
        '--expected-project',b.project.sha256,'--output',retuned)
    updated=read_instrument_bundle(retuned)
    assert len(updated.project.bank.programs[0].key_tuning_cents)==128
    library=tmp_path/'bank.zip';call(capsys,'bank-select',retuned,'--output',library,'--program','patch')
    checked=call(capsys,'bank-verify',library);assert checked['programs']==['patch']
    mapping=tmp_path/'map.json';mapping.write_text(json.dumps({'parts':{'main':'patch'},
        'project_sha256':b.project.sha256,'bank_sha256':checked['bank_sha256']}))
    rebound=tmp_path/'rebound.zip';call(capsys,'bank-replace',source,library,mapping,'--output',rebound)
    assert read_instrument_bundle(rebound).project==updated.project


def test_cli_bank_merge(tmp_path,capsys):
    b=setup();source=write_bundle(tmp_path/'project.zip',b);library=tmp_path/'bank.zip'
    checked=call(capsys,'bank-select',source,'--output',library)
    mapping=tmp_path/'map.json';mapping.write_text(json.dumps({'programs':{'patch':'extra'},'assets':{'src':'alt'},
        'base_bank_sha256':checked['bank_sha256'],'incoming_bank_sha256':checked['bank_sha256']}))
    out=tmp_path/'merged.zip';result=call(capsys,'bank-merge',library,library,mapping,'--output',out)
    assert result['merge']['deduplicated_assets']==1
    assert {p.name for p in read_bank_library(out).selection.bank.programs}=={'patch','extra'}


def test_cli_soundfont_interchange(tmp_path,capsys):
    raw,_=sf2();source=tmp_path/'original.sf2';source.write_bytes(raw)
    info=call(capsys,'sf2-inspect',source,'--expected-sha256',sha256(raw).hexdigest(),'--samples')
    assert info['sample_count']==1 and info['samples'][0]['sample_rate']==8000
    plan=tmp_path/'import.json';plan.write_bytes(sf2_plan(raw).encode())
    out=tmp_path/'library.zip';report=call(capsys,'sf2-import',source,plan,'--zones','--output',out)
    assert report['conversion']['zones']==1 and read_bank_library(out).selection.bank.programs[0].name=='imported'


def test_cli_batch_and_quality_workflow(tmp_path,capsys):
    b=setup();source=write_bundle(tmp_path/'project.zip',b)
    plan=tmp_path/'batch.json';plan.write_bytes(batch_plan(b).encode())
    estimate=call(capsys,'batch-estimate',source,plan);assert len(estimate['jobs'])==2
    out=tmp_path/'batch.zip';call(capsys,'batch-render',source,plan,'--output',out)
    checked=call(capsys,'batch-verify',out,'--bundle',source);assert checked['replay_verified']
    selection=tmp_path/'selected.zip';result=call(capsys,'batch-select',out,'body','--output',selection)
    assert result['record']['sha256']==sha256(selection.read_bytes()).hexdigest()
    policy=tmp_path/'policy.json';policy.write_bytes(InstrumentQualityPolicy(b.archive_sha256,FrameRegion(0,16),4,(QualityRule(None),)).encode())
    result=call(capsys,'quality-inspect',source,policy,'--include-bins');assert result['passed']
    delivery=tmp_path/'delivery.zip';result=call(capsys,'quality-publish',source,policy,'--output',delivery)
    assert delivery.exists() and result['quality']['passed']
    analysis=call(capsys,'score-analysis',source,'--bins',4);assert analysis['project_sha256']==b.project.sha256


def test_cli_failed_quality_inspection_is_nonzero(tmp_path,capsys):
    b=setup(values=[1.5]*16);source=write_bundle(tmp_path/'project.zip',b)
    policy=tmp_path/'policy.json';policy.write_bytes(InstrumentQualityPolicy(b.archive_sha256,FrameRegion(0,16),4,(QualityRule(None),)).encode())
    assert not call(capsys,'quality-inspect',source,policy,code=1)['passed']
    out=tmp_path/'bad.zip';call(capsys,'quality-publish',source,policy,'--output',out,code=2)
    assert not out.exists()


def test_cli_recording_import(tmp_path,capsys):
    b=setup();source=write_bundle(tmp_path/'project.zip',b)
    plan=tmp_path/'recording.json';plan.write_bytes(recording_plan((KeyOn(2,'main','a',60,100),KeyOff(8,'main','a'))).encode())
    out=tmp_path/'take.zip';call(capsys,'recording-import',source,plan,'--output',out)
    note=read_instrument_bundle(out).project.score.notes[0];assert (note.start_tick,note.stop_tick)==(2,8)


def test_cli_sfz_explicit_source(tmp_path,capsys):
    from test_audio_core_sample_instrument_sfz import setup as sfz_setup
    from sonumio.audio_core.waveio import encode_wav_bytes
    raw=b'<region> sample=untrusted/path.wav key=60'
    plan,sources=sfz_setup(raw)
    sfz=tmp_path/'patch.sfz';sfz.write_bytes(raw)
    manifest=tmp_path/'plan.json';manifest.write_bytes(plan.encode())
    source=tmp_path/'explicit.wav';source.write_bytes(encode_wav_bytes(sources['sample-0']))
    assert call(capsys,'sfz-inspect',sfz)['sample_tokens']==['untrusted/path.wav']
    out=tmp_path/'bank.zip'
    call(capsys,'sfz-import',sfz,manifest,'--output',out,code=2)
    assert not out.exists()
    result=call(capsys,'sfz-import',sfz,manifest,'--source',f'sample-0={source}','--output',out)
    assert result['programs']==['patch']
    assert read_bank_library(out).selection.bank.programs[0].zones[0].root_note==60


def test_cli_wav_capture_and_metadata_edit(tmp_path,capsys):
    from test_audio_core_sample_instrument_wavcapture import fixture,plan
    raw=fixture();source=tmp_path/'source.wav';source.write_bytes(raw)
    manifest=tmp_path/'capture.json';manifest.write_bytes(plan(raw).encode())
    inspected=call(capsys,'wav-metadata-inspect',source)
    assert inspected['source_sha256']==sha256(raw).hexdigest()
    args=(manifest,'--source',f'src={source}')
    assert not call(capsys,'wav-capture-preflight',*args)['pcm_allocated']
    output=tmp_path/'bank.zip';call(capsys,'wav-capture-import',*args,'--output',output)
    assert read_bank_library(output).selection.bank.programs[0].zones[0].loop.start==4
    edit=tmp_path/'edit.json';edit.write_text(json.dumps({'format':'sonumio-wav-metadata-edit-v1',
        'source_sha256':inspected['source_sha256'],'sampler':None}))
    updated=tmp_path/'updated.wav';result=call(capsys,'wav-metadata-edit',source,edit,'--output',updated)
    assert result['pcm_unchanged'] and result['metadata']['sampler'] is None
    assert source.read_bytes()==raw
    call(capsys,'wav-capture-import',manifest,'--source',f'src={updated}','--output',output,'--overwrite',code=2)
    assert read_bank_library(output).selection.bank.programs[0].zones[0].loop.start==4


def test_cli_bank_condition_and_audit(tmp_path,capsys):
    from sonumio.audio_core.sample_instrument_condition import AssetCondition,ConditionPlan
    from sonumio.audio_core.sample_instrument_audit import BankAuditPolicy,BankAuditRule,CoverageDomain,BankAuditLimits
    from sonumio.audio_core.sample_instrument_library import BankSelection,publish_bank_library
    b=setup();bank=BankSelection(b.project.bank,b.sources)
    source=tmp_path/'bank.zip';publish_bank_library(source,bank)
    condition=ConditionPlan(bank.digest,(AssetCondition('src',bank.bank.assets[0].sha256,gain_db=-3),))
    manifest=tmp_path/'condition.json';manifest.write_bytes(condition.encode())
    result=call(capsys,'bank-condition-preflight',source,manifest)
    assert result['output_pcm_bytes']==bank.bank.assets[0].spec.byte_count
    out=tmp_path/'conditioned.zip';call(capsys,'bank-condition',source,manifest,'--output',out)
    conditioned=read_bank_library(out).selection
    assert conditioned.digest!=bank.digest
    assert read_bank_library(source).selection.digest==bank.digest
    rule=BankAuditRule('patch',CoverageDomain(60,60),BankAuditLimits(maximum_zone_peak=.1))
    policy=BankAuditPolicy(conditioned.digest,8000,(rule,));path=tmp_path/'audit.json';path.write_bytes(policy.encode())
    assert not call(capsys,'bank-audit-preflight',out,path)['samples_analyzed']
    failure=call(capsys,'bank-audit',out,path,'--details',8,code=1)
    assert not failure['passed'] and failure['programs'][0]['findings'][0]['metric']=='zone_peak'
    call(capsys,'bank-condition',source,manifest,'--output',source,'--overwrite',code=2)


def test_cli_sfz_export_verify_select_and_reimport(tmp_path,capsys):
    from dataclasses import replace
    from sonumio.audio_core.sample_instrument_library import BankSelection,publish_bank_library
    from sonumio.audio_core.sample_instrument_sfz_export import SFZExportPlan
    b=setup();bank=BankSelection(b.project.bank,b.sources);source=tmp_path/'bank.zip';publish_bank_library(source,bank)
    plan=SFZExportPlan(bank.digest,('patch',),8000)
    manifest=tmp_path/'export.json';manifest.write_bytes(plan.encode())
    prep=call(capsys,'sfz-export-preflight',source,manifest)
    assert not prep['ready'] and prep['missing_losses']
    manifest.write_bytes(replace(plan,accepted_losses=tuple(prep['required_losses'])).encode())
    assert call(capsys,'sfz-export-preflight',source,manifest)['ready']
    out=tmp_path/'export.zip';result=call(capsys,'sfz-export',source,manifest,'--output',out)
    checked=call(capsys,'sfz-export-verify',out,'--replay-bank',source)
    assert checked['source_replayed'] and checked['archive_sha256']==result['archive_sha256']
    text=tmp_path/'selected.sfz';selected=call(capsys,'sfz-export-select',out,'program-000.sfz','--output',text)
    assert sha256(text.read_bytes()).hexdigest()==selected['member_sha256']
    reimported=tmp_path/'imported.zip';call(capsys,'sfz-export-reimport',out,'--output',reimported)
    assert read_bank_library(reimported).selection.digest==checked['reimported_bank_sha256']
    call(capsys,'sfz-export-select',out,'../evil.wav','--output',tmp_path/'evil.wav',code=2)


def test_cli_compare_and_null_workflows(tmp_path,capsys):
    from test_audio_core_sample_instrument_compare import plan
    from sonumio.audio_core.waveio import decode_wav_bytes
    before=setup();after=change_note(before,key=72)
    a=write_bundle(tmp_path/'before.zip',before);b=write_bundle(tmp_path/'after.zip',after)
    manifest=tmp_path/'comparison.json';manifest.write_bytes(plan(before,after).encode())
    prep=call(capsys,'compare-preflight',a,b,manifest)
    assert not prep['rendered'] and prep['frames']==24
    result=call(capsys,'compare-audio',a,b,manifest,'--details',32,'--block-frames',5)
    assert not result['streams'][0]['samples_equal'] and result['schedule']['voice_counts']['voice']['modified']==1
    wav=tmp_path/'null.wav';report=call(capsys,'compare-null-wav',a,b,manifest,'--output',wav,'--bits',24)
    assert report['difference_direction']=='after-minus-before'
    assert decode_wav_bytes(wav.read_bytes()).frames==24
    call(capsys,'compare-null-wav',a,b,manifest,'--output',a,'--overwrite',code=2)
