import test from 'node:test';
import assert from 'node:assert/strict';
import {StudioClient,StudioError,sha256} from '../client.mjs';
import {example} from './fixture.mjs';
const zip=new Uint8Array([1,2,3]);
const wav=new Uint8Array([4,5,6]);
const json=(value,status=200)=>new Response(JSON.stringify(value),{status,headers:{'content-type':'application/json'}});
async function mockClient(){
    const raw=example();raw.archive_sha256=await sha256(zip);
    let last;
    let handle=async (url,opt)=>{
        if(url.endsWith('/session')&&opt.method==='POST')return json(raw,201);
        throw new Error('Unexpected request');
    };
    const c=new StudioClient(async(url,opt)=>{last={url,opt};return handle(url,opt);});
    await c.open(new Blob([zip]));
    return {c,raw,handle:fn=>handle=fn,last:()=>last};
}
test('guarded edit preserves prior state on HTTP conflict',async()=>{
    const f=await mockClient();f.handle(async(url,opt)=>{
        assert.equal(url,'/v1/instrument-studio/session/edit');assert.equal(opt.headers['X-Sonumio-Archive-Sha256'],f.raw.archive_sha256);
        assert.equal(JSON.parse(opt.body).expected_sha256,f.raw.project_sha256);
        return json({detail:'stale'},409);
    });
    await assert.rejects(f.c.edit([{op:'remove-notes',names:['note']}]),e=>e instanceof StudioError&&e.status===409);
    assert.equal(f.c.model.summary.revision,0);
});
test('downloads validate exact content and digest',async()=>{
    const f=await mockClient();f.handle(async()=>new Response(zip,{headers:{'content-type':'application/zip','x-sonumio-archive-sha256':f.raw.archive_sha256}}));
    assert.equal((await f.c.download()).size,zip.length);
    f.handle(async()=>new Response(wav,{headers:{'content-type':'application/zip','x-sonumio-archive-sha256':f.raw.archive_sha256}}));
    await assert.rejects(f.c.download(),/digest mismatch/);
});
test('preview checks geometry and body checksum',async()=>{
    const f=await mockClient(),hash=await sha256(wav);
    f.handle(async()=>new Response(wav,{headers:{'content-type':'audio/wav','x-sonumio-archive-sha256':f.raw.archive_sha256,'x-sonumio-wav-sha256':hash,'x-sonumio-frames':'8','x-sonumio-sample-rate':'8000'}}));
    assert.equal((await f.c.preview({start:0,stop:8,gain:.5})).size,wav.length);
    await assert.rejects(f.c.preview({start:0,stop:7,gain:.5}),/geometry/);
});
test('serial requests reject overlapping operation',async()=>{
    const f=await mockClient();let finish;f.handle(()=>new Promise(resolve=>{finish=resolve;}));
    const pending=f.c.refresh();await assert.rejects(f.c.refresh(),/already in progress/);
    finish(json(f.raw));await pending;assert.equal(f.c.busy,false);
});
test('wrong media type and declared oversized response are rejected',async()=>{
    const f=await mockClient();f.handle(async()=>new Response('{}',{headers:{'content-type':'text/plain'}}));await assert.rejects(f.c.refresh(),/format/);
    f.handle(async()=>new Response('{}',{headers:{'content-type':'application/json','content-length':'99999999'}}));await assert.rejects(f.c.refresh(),/byte limit/);
});
