"""Ephemeral session concurrency, local API boundaries and verified PCM previews."""
from dataclasses import replace
from hashlib import sha256
from threading import Barrier, Thread

import numpy as np
import pytest
from fastapi.testclient import TestClient

from sonumio.audio_core.sample_instrument_bundle import create_instrument_bundle,verify_instrument_bundle
from sonumio.audio_core.sample_instrument_io import InstrumentProject,encode_score
from sonumio.audio_core.sample_instrument_studio_store import (InstrumentStudioStore,StudioLimits,SessionNotFound,SessionCapacity,SessionConflict)
from sonumio.audio_core.sample_instrument_studio_api import (create_studio_app,PREFIX,CLIENT_HEADER,TOKEN_HEADER,REVISION_HEADER)
from sonumio.audio_core.sample_instrument_edit import FORMAT as EDIT_FORMAT
from sonumio.audio_core.sample_sequence_project import _json
from sonumio.audio_core.waveio import decode_wav_bytes
from test_audio_core_sample_instrument_bundle import project_fixture


def source_archive(**kw):
    p,s=project_fixture(**kw);return p,create_instrument_bundle(p,s)


def test_store_expiration_count_bytes_and_explicit_close():
    now=[0.];store=InstrumentStudioStore(StudioLimits(sessions=1,idle_seconds=10),clock=lambda:now[0])
    p,data=source_archive();token,s=store.create(data)
    assert len(token)==64 and store.usage==(1,s.bytes_retained)
    with pytest.raises(SessionCapacity):store.create(data)
    now[0]=9;assert store.get(token)==s
    now[0]=18;assert store.get(token,touch=False)==s
    now[0]=19;assert store.usage==(0,0)
    with pytest.raises(SessionNotFound):store.get(token)
    token,s=store.create(data);store.delete(token,expected_sha256=s.archive_sha256)
    assert store.usage==(0,0)


def test_store_rejects_oversize_upload_and_decoded_session():
    _,data=source_archive();store=InstrumentStudioStore(StudioLimits(upload_bytes=1024,session_bytes=1024,store_bytes=2048))
    with pytest.raises(SessionCapacity):store.create(data)
    assert store.usage==(0,0)
    store=InstrumentStudioStore(StudioLimits(upload_bytes=4096,session_bytes=4096,store_bytes=4096))
    p,data=source_archive(values=np.zeros(700))
    with pytest.raises(SessionCapacity):store.create(data)
    assert store.usage==(0,0)


def test_store_revision_is_immutable_and_conflict_checked():
    p,data=source_archive();store=InstrumentStudioStore();token,old=store.create(data)
    changed=InstrumentProject(p.bank,replace(p.score,notes=(replace(p.score.notes[0],velocity=40),)),p.options)
    new=store.replace_project(token,changed,expected_sha256=old.archive_sha256)
    assert old.bundle.project==p and old.archive==data and new.revision==1
    assert verify_instrument_bundle(new.archive).project==changed
    with pytest.raises(SessionConflict):store.replace_project(token,p,expected_sha256=old.archive_sha256)
    with pytest.raises(SessionConflict):store.delete(token,expected_sha256=old.archive_sha256)
    assert store.replace_project(token,changed,expected_sha256=new.archive_sha256)==new
    assert store.usage==(1,new.bytes_retained)


def test_store_concurrent_edits_cannot_both_win():
    p,data=source_archive();store=InstrumentStudioStore();token,old=store.create(data);barrier=Barrier(2);results=[]
    def worker(velocity):
        changed=InstrumentProject(p.bank,replace(p.score,notes=(replace(p.score.notes[0],velocity=velocity),)),p.options)
        barrier.wait()
        try:results.append(store.replace_project(token,changed,expected_sha256=old.archive_sha256))
        except SessionConflict:results.append(None)
    threads=[Thread(target=worker,args=(v,)) for v in (31,83)]
    for t in threads:t.start()
    for t in threads:t.join(timeout=5)
    assert len(results)==2 and sum(r is not None for r in results)==1
    assert store.get(token).revision==1


@pytest.fixture
def client():
    store=InstrumentStudioStore();app=create_studio_app(store)
    with TestClient(app,base_url='http://127.0.0.1:8001',headers={CLIENT_HEADER:'v1'}) as c:
        yield c,store


def opened(c,**kw):
    p,data=source_archive(**kw);r=c.post(PREFIX+'/session',content=data,headers={'content-type':'application/zip',REVISION_HEADER:sha256(data).hexdigest()})
    assert r.status_code==201,r.text
    info=r.json();headers={TOKEN_HEADER:info['session_token'],REVISION_HEADER:info['archive_sha256']}
    return p,data,info,headers


@pytest.mark.parametrize('headers',[{'host':'evil.example'},{'origin':'https://evil.example'},{'sec-fetch-site':'cross-site'},{CLIENT_HEADER:'v2'},{'origin':'null'}])
def test_local_request_guard(client,headers):
    c,store=client;r=c.get(PREFIX+'/capabilities',headers=headers);assert r.status_code==403
    assert store.usage==(0,0)


def test_same_origin_and_capabilities(client):
    c,_=client;r=c.get(PREFIX+'/capabilities',headers={'origin':'http://127.0.0.1:8001','sec-fetch-site':'same-origin'})
    assert r.status_code==200 and r.json()['sessions_ephemeral'] and r.headers['cache-control']=='no-store'


def test_content_type_size_and_source_digest_guards(client):
    c,store=client;p,data=source_archive()
    for content,headers,status in [(data,{'content-type':'text/plain'},415),(data,{'content-type':'application/zip','content-encoding':'gzip'},415),
        (b'',{'content-type':'application/zip'},413),(data,{'content-type':'application/zip',REVISION_HEADER:'f'*64},409),
        (b'bad',{'content-type':'application/zip'},422)]:
        r=c.post(PREFIX+'/session',content=content,headers=headers);assert r.status_code==status,r.text
    assert store.usage==(0,0)


def test_open_export_preview_waveform_and_close(client):
    c,store=client;p,data,info,h=opened(c)
    assert info['project_sha256']==p.sha256 and info['revision']==0 and info['ephemeral']
    r=c.get(PREFIX+'/session/archive',headers=h);assert r.content==data and r.headers['cache-control']=='no-store'
    preview={'start':0,'stop':12,'gain':.5,'bins':3,'part':'main'}
    r=c.post(PREFIX+'/session/preview',json=preview,headers=h);assert r.status_code==200,r.text
    assert r.headers['x-sonumio-wav-sha256']==sha256(r.content).hexdigest()
    expected=verify_instrument_bundle(data).prepare().render(retain_parts=('main',)).parts['main'].samples[:,:12]*.5
    np.testing.assert_allclose(decode_wav_bytes(r.content).samples,expected,atol=1/32768)
    r=c.post(PREFIX+'/session/waveform',json=preview,headers=h);assert r.status_code==200,r.text
    assert r.json()['waveform']['channels'][0]['peak']==pytest.approx(float(np.max(np.abs(expected))))
    r=c.post(PREFIX+'/session/source-waveform',json={'source':'src','start':0,'stop':8,'bins':4},headers=h)
    assert r.status_code==200 and len(r.json()['waveform']['bins'])==4
    r=c.post(PREFIX+'/session/coverage',json={'program':'patch'},headers=h)
    assert r.status_code==200,r.text
    assert c.delete(PREFIX+'/session',headers=h).status_code==200
    assert store.usage==(0,0) and c.get(PREFIX+'/session',headers=h).status_code==404


def test_session_edit_guard_and_failed_edit_preserve_original(client):
    c,store=client;p,data,info,h=opened(c)
    good={'format':EDIT_FORMAT,'expected_sha256':p.sha256,'operations':[{'op':'update-note','name':'note','changes':{'key':72}}]}
    r=c.post(PREFIX+'/session/edit',json=good,headers=h);assert r.status_code==200,r.text
    updated=r.json();assert updated['revision']==1 and updated['project']['score']['notes'][0]['key']==72
    assert c.post(PREFIX+'/session/edit',json=good,headers=h).status_code==409
    new={**h,REVISION_HEADER:updated['archive_sha256']}
    bad={**good,'expected_sha256':updated['project_sha256'],'operations':[{'op':'update-note','name':'note','changes':{'key':200}}]}
    assert c.post(PREFIX+'/session/edit',json=bad,headers=new).status_code==422
    assert c.get(PREFIX+'/session',headers=new).json()['revision']==1
    assert c.get(PREFIX+'/session/archive',headers=new).status_code==200


def test_score_replacement_and_stale_archive_guard(client):
    c,_=client;p,_,_,h=opened(c)
    score=replace(p.score,notes=())
    r=c.post(PREFIX+'/session/score',content=encode_score(score),headers={**h,'content-type':'application/json'})
    assert r.status_code==200,r.text
    assert r.json()['timeline']['voice_count']==0
    assert c.get(PREFIX+'/session/archive',headers=h).status_code==409


def test_preview_rejects_invalid_geometry_overrange_and_missing_capability(client):
    c,_=client;_,_,_,h=opened(c,values=[1.5]*16)
    for preview,status in [({'start':0,'stop':8},422),({'start':0,'stop':25},422),({'start':0,'stop':8,'part':'missing'},422)]:
        assert c.post(PREFIX+'/session/preview',json=preview,headers=h).status_code==status
    assert c.post(PREFIX+'/session/preview',json={'start':0,'stop':8,'gain':.5},headers=h).status_code==200
    assert c.get(PREFIX+'/session',headers={TOKEN_HEADER:'f'*64}).status_code==404
    assert c.get(PREFIX+'/session/archive',headers={TOKEN_HEADER:h[TOKEN_HEADER]}).status_code==400


def test_score_analysis_route(client):
    c,_=client;_,_,_,h=opened(c)
    r=c.post(PREFIX+'/session/analysis',json={'bins':4},headers=h)
    assert r.status_code==200,r.text
    row=r.json()['analysis']['overall']
    assert row['notes']==1 and row['voices']==1
    assert len(row['frame_bins'])==4
    assert c.post(PREFIX+'/session/analysis',json={'bins':900},headers=h).status_code==422


def test_standalone_assets_and_security_headers():
    from pathlib import Path
    from sonumio.audio_core.sample_instrument_studio import create_local_studio_app,ASSETS
    root=Path(__file__).resolve().parents[1]/'web'/'instrument-studio'
    with TestClient(create_local_studio_app(root),base_url='http://127.0.0.1:8001') as c:
        r=c.get('/');assert r.status_code==200 and 'Instrument Studio' in r.text
        assert "script-src 'self'" in r.headers['content-security-policy']
        for name in ASSETS:
            if name=='index.html':continue
            r=c.get('/assets/'+name);assert r.status_code==200 and r.content==(root/name).read_bytes()
            assert r.headers['cache-control']=='no-store'
        assert c.get('/assets/unknown.mjs').status_code==404
        assert c.get('/',headers={'host':'example.com'}).status_code==403
        assert c.get(PREFIX+'/capabilities').status_code==400
