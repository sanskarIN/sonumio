"""Opt-in, loopback-only HTTP interface for the sample instrument editor.

No external services, arbitrary paths, model execution or persistent uploads.
A single nonblocking operation admission lock bounds simultaneous ZIP/DSP
work. Raw bodies are counted before parsing; the API accepts only explicit
local-client headers and loopback Host/Origin values. This is not a public
multi-user service or a substitute for operating-system access controls.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import re
import threading
from typing import Callable

import anyio

import numpy as np
from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from .dither import QuantizationSettings
from .errors import AudioContractError, AudioIntegrityError, AudioLimitError
from .sample_instrument_authoring import inspect_program_coverage
from .sample_instrument_edit import MAX_EDIT_BYTES, apply_instrument_edits
from .sample_instrument_io import InstrumentProject, MAX_SCORE_JSON, parse_score
from .sample_instrument_recording import MAX_RECORDING_BYTES, compile_recording, parse_recording
from .sample_instrument_studio_store import (InstrumentStudioStore, StudioSnapshot, StudioLimits,
    SessionCapacity, SessionConflict, SessionNotFound, TOKEN)
from .sample_preview_waveform import WaveformAccumulator, WaveformPlan
from .sample_sequence import SequenceError, _integer, _number, _label
from .sample_sequence_io import _object
from .sample_sequence_preview import FrameRegion
from .sample_sequence_project import _decode, _json, _sha
from .waveio import encode_wav_bytes
from .contracts import make_buffer

PREFIX='/v1/instrument-studio'
CLIENT_HEADER='x-sonumio-instrument-client'
TOKEN_HEADER='x-sonumio-instrument-session'
REVISION_HEADER='x-sonumio-archive-sha256'
MAX_PREVIEW_SECONDS=10
MAX_PREVIEW_WORK=30_000_000
MAX_PREVIEW_BINS=1024
MAX_PREVIEW_FRAMES=192000*MAX_PREVIEW_SECONDS
HOST_PATTERN=re.compile(r'^(?:127\.0\.0\.1|localhost|\[::1\])(?::([0-9]{1,5}))?$')


def _loopback_authority(value:str)->bool:
    match=HOST_PATTERN.fullmatch(value)
    return bool(match and (match.group(1) is None or 1<=int(match.group(1))<=65535))


def _header(request:Request,name:str,*,required:bool=False)->str|None:
    values=request.headers.getlist(name)
    if not values and not required: return None
    if len(values)!=1 or not values[0]: raise HTTPException(400,f'Expected exactly one {name} header')
    return values[0]


def _guard(request:Request)->None:
    host=_header(request,'host',required=True)
    if not _loopback_authority(host): raise HTTPException(403,'Instrument studio accepts loopback Host only')
    origin=_header(request,'origin')
    if origin is not None and origin!=f'http://{host}' and origin!=f'https://{host}':
        raise HTTPException(403,'Instrument studio requires same-origin requests')
    if _header(request,CLIENT_HEADER,required=True)!='v1':
        raise HTTPException(403,'Explicit local instrument client header required')
    site=_header(request,'sec-fetch-site')
    if site is not None and site not in ('same-origin','none'):
        raise HTTPException(403,'Cross-site instrument requests are not accepted')


def _token(request:Request)->str:
    value=_header(request,TOKEN_HEADER,required=True)
    if TOKEN.fullmatch(value) is None: raise HTTPException(404,'Instrument session missing or expired')
    return value


def _revision(request:Request,*,required=True)->str|None:
    value=_header(request,REVISION_HEADER,required=required)
    if value is not None:
        try: _sha(value)
        except SequenceError as exc: raise HTTPException(400,'Expected lowercase archive SHA256') from exc
    return value


async def _body(request:Request,maximum:int,media_type:str)->bytes:
    content_type=_header(request,'content-type',required=True).split(';',1)[0].strip().lower()
    if content_type!=media_type: raise HTTPException(415,f'Expected {media_type}')
    if _header(request,'content-encoding') not in (None,'identity'):
        raise HTTPException(415,'Encoded request bodies are not accepted')
    length=_header(request,'content-length')
    if length is not None:
        if not length.isascii() or not length.isdecimal() or len(length)>10:
            raise HTTPException(400,'Invalid Content-Length')
        if not 1<=int(length)<=maximum: raise HTTPException(413,'Instrument request exceeds byte limit or is empty')
    chunks=bytearray()
    async for chunk in request.stream():
        if len(chunks)+len(chunk)>maximum: raise HTTPException(413,'Instrument request exceeds byte limit')
        chunks.extend(chunk)
    if not chunks or (length is not None and len(chunks)!=int(length)):
        raise HTTPException(400,'Empty or incomplete instrument request body')
    return bytes(chunks)


def _response(content,*,status=200,media_type=None,headers=None):
    common={'Cache-Control':'no-store','X-Content-Type-Options':'nosniff',**(headers or {})}
    if media_type is None: return JSONResponse(content=content,status_code=status,headers=common)
    return Response(content=content,status_code=status,media_type=media_type,headers=common)


def _summary(snapshot:StudioSnapshot)->dict:
    p=snapshot.bundle.project;compiled=snapshot.bundle.prepare().compiled
    return {'protocol':'sonumio-instrument-studio-session-v1','revision':snapshot.revision,
        'archive_sha256':snapshot.archive_sha256,'project_sha256':p.sha256,'bank_sha256':p.bank_sha256,
        'score_sha256':p.score_sha256,'archive_bytes':len(snapshot.archive),'project':p.as_object(),
        'timeline':compiled.summary(),'ephemeral':True,'model_inference':False}


def _run_error(exc:Exception):
    if isinstance(exc,SessionNotFound): return HTTPException(404,'Instrument session missing or expired')
    if isinstance(exc,(SessionConflict,AudioIntegrityError)): return HTTPException(409,str(exc))
    if isinstance(exc,SessionCapacity): return HTTPException(429,str(exc))
    if isinstance(exc,AudioLimitError): return HTTPException(413,str(exc))
    if isinstance(exc,(SequenceError,AudioContractError)): return HTTPException(422,str(exc))
    return None


@dataclass(frozen=True,slots=True)
class PreviewRequest:
    start:int
    stop:int
    part:str|None=None
    gain:float=1.
    bins:int=256

    def __post_init__(self):
        region=FrameRegion(self.start,self.stop)
        if region.frames>MAX_PREVIEW_FRAMES: raise AudioLimitError('preview region exceeds maximum frame count')
        if self.part is not None: _label(self.part,'preview part')
        _number(self.gain,'preview gain',0,1)
        _integer(self.bins,'preview bins',1,MAX_PREVIEW_BINS)

    @property
    def region(self): return FrameRegion(self.start,self.stop)


def _preview_request(data:bytes)->PreviewRequest:
    obj=_object(_decode(data),{'start','stop'},{'part','gain','bins'},'studio preview request')
    return PreviewRequest(**obj)


def _preflight_preview(snapshot:StudioSnapshot,request:PreviewRequest):
    prepared=snapshot.bundle.prepare();region=request.region
    if region.frames>prepared.compiled.sample_rate*MAX_PREVIEW_SECONDS:
        raise AudioLimitError('preview exceeds ten-second local studio limit')
    parts=() if request.part is None else (request.part,)
    work=prepared.estimate_work(region,retain_parts=parts)
    if work>MAX_PREVIEW_WORK: raise AudioLimitError('preview exceeds studio render work cap')
    return prepared,parts


def _render_preview(snapshot:StudioSnapshot,request:PreviewRequest):
    prepared,parts=_preflight_preview(snapshot,request)
    result=prepared.render(request.region,retain_parts=parts)
    audio=result.audio if request.part is None else result.parts[request.part]
    samples=audio.samples.astype(np.float64)*request.gain
    if float(np.max(np.abs(samples)))>1:
        raise AudioContractError('preview would clip; lower preview gain explicitly')
    return encode_wav_bytes(make_buffer(samples.astype(np.float32),audio.sample_rate),settings=QuantizationSettings(bits=16)),audio.sample_rate


def _waveform(snapshot:StudioSnapshot,request:PreviewRequest)->dict:
    prepared,parts=_preflight_preview(snapshot,request)
    meter=WaveformAccumulator(prepared.compiled.sample_rate,prepared.compiled.channels,
        WaveformPlan(request.region,min(request.bins,request.region.frames)))
    for block in prepared.iter_blocks(request.region,retain_parts=parts):
        packet=block.master if request.part is None else block.parts[request.part]
        audio=packet.as_buffer()
        if request.gain!=1.: audio=make_buffer((audio.samples.astype(np.float64)*request.gain).astype(np.float32),audio.sample_rate)
        meter.push(packet.start_frame,audio)
    return meter.finish().as_dict()


def _source_waveform(snapshot:StudioSnapshot,data:bytes)->dict:
    row=_object(_decode(data),{'source','start','stop','bins'},set(),'studio source waveform')
    _label(row['source'],'source name')
    if row['source'] not in snapshot.bundle.sources: raise SequenceError('unknown instrument source')
    source=snapshot.bundle.sources[row['source']];region=FrameRegion(row['start'],row['stop'])
    if region.stop>source.frames or region.frames>source.sample_rate*MAX_PREVIEW_SECONDS:
        raise AudioLimitError('source waveform outside bounded preview region')
    _integer(row['bins'],'source waveform bins',1,MAX_PREVIEW_BINS)
    meter=WaveformAccumulator(source.sample_rate,source.channels,WaveformPlan(region,min(row['bins'],region.frames)))
    for start in range(region.start,region.stop,4096):
        meter.push(start,source.sliced(start,min(start+4096,region.stop)))
    return {'source':row['source'],'waveform':meter.finish().as_dict()}


def create_instrument_router(store:InstrumentStudioStore|None=None)->APIRouter:
    store=InstrumentStudioStore() if store is None else store
    if type(store) is not InstrumentStudioStore: raise SequenceError('expected local instrument studio store')
    router=APIRouter(prefix=PREFIX);admission=threading.Lock()

    async def execute(request:Request,callback:Callable,*,maximum:int|None=None,media_type='application/json'):
        _guard(request)
        if not admission.acquire(blocking=False): raise HTTPException(429,'Instrument studio is busy; retry explicitly')
        try:
            if maximum is None:
                data=None
            else:
                try:
                    with anyio.fail_after(15):
                        data=await _body(request,maximum,media_type)
                except TimeoutError as exc:
                    raise HTTPException(408,"Instrument request body timed out") from exc
            # run_in_threadpool waits for completion even if client disconnects;
            # do not release admission while the worker still owns DSP state.
            return await run_in_threadpool(callback,data)
        except Exception as exc:
            mapped=_run_error(exc)
            if mapped is not None: raise mapped from exc
            raise
        finally:
            admission.release()

    @router.get('/capabilities')
    async def capabilities(request:Request):
        _guard(request)
        return _response({'protocol':'sonumio-instrument-studio-v1','limits':asdict(store.limits),
            'preview_seconds':MAX_PREVIEW_SECONDS,'preview_work':MAX_PREVIEW_WORK,'preview_bins':MAX_PREVIEW_BINS,
            'sessions_ephemeral':True,'hardware_playback':False,'model_inference':False})

    @router.post('/session',status_code=201)
    async def open_session(request:Request):
        def callback(data):
            token,snapshot=store.create(data,expected_sha256=_revision(request,required=False))
            try: return _response({'session_token':token,**_summary(snapshot)},status=201)
            except BaseException:
                store.delete(token);raise
        return await execute(request,callback,maximum=store.limits.upload_bytes,media_type='application/zip')

    @router.get('/session')
    async def session(request:Request):
        return await execute(request,lambda _: _response(_summary(store.get(_token(request),expected_sha256=_revision(request,required=False)))))

    @router.delete('/session')
    async def close_session(request:Request):
        def callback(_):
            store.delete(_token(request),expected_sha256=_revision(request,required=False))
            return _response({'closed':True})
        return await execute(request,callback)

    @router.get('/session/archive')
    async def archive(request:Request):
        def callback(_):
            snapshot=store.get(_token(request),expected_sha256=_revision(request))
            return _response(snapshot.archive,media_type='application/zip',headers={'Content-Disposition':'attachment; filename="instrument.zip"',
                'X-Sonumio-Archive-Sha256':snapshot.archive_sha256})
        return await execute(request,callback)

    @router.post('/session/edit')
    async def edit(request:Request):
        def callback(data):
            token=_token(request);expected=_revision(request);snapshot=store.get(token,expected_sha256=expected)
            result=apply_instrument_edits(snapshot.bundle.project,data)
            new=store.replace_project(token,result.project,expected_sha256=expected)
            return _response({**_summary(new),'edit':result.as_dict()})
        return await execute(request,callback,maximum=MAX_EDIT_BYTES)

    @router.post('/session/score')
    async def score(request:Request):
        def callback(data):
            token=_token(request);expected=_revision(request);snapshot=store.get(token,expected_sha256=expected)
            p=snapshot.bundle.project;score=parse_score(data)
            project=InstrumentProject(p.bank,score,p.options)
            return _response(_summary(store.replace_project(token,project,expected_sha256=expected)))
        return await execute(request,callback,maximum=MAX_SCORE_JSON)

    @router.post('/session/recording')
    async def recording(request:Request):
        def callback(data):
            token=_token(request);expected=_revision(request);snapshot=store.get(token,expected_sha256=expected)
            p=snapshot.bundle.project;plan=parse_recording(data)
            if plan.bank_sha256!=p.bank_sha256: raise AudioIntegrityError('recording bank digest mismatch')
            if plan.sample_rate!=p.options.sample_rate: raise SequenceError('recording sample rate mismatch')
            result=compile_recording(plan);project=InstrumentProject(p.bank,result.score,p.options)
            return _response({**_summary(store.replace_project(token,project,expected_sha256=expected)),'recording':result.summary()})
        return await execute(request,callback,maximum=MAX_RECORDING_BYTES)

    @router.post('/session/preview')
    async def preview(request:Request):
        def callback(data):
            snapshot=store.get(_token(request),expected_sha256=_revision(request));options=_preview_request(data)
            wav,rate=_render_preview(snapshot,options)
            return _response(wav,media_type='audio/wav',headers={'X-Sonumio-Archive-Sha256':snapshot.archive_sha256,
                'X-Sonumio-Wav-Sha256':sha256(wav).hexdigest(),'X-Sonumio-Frames':str(options.region.frames),'X-Sonumio-Sample-Rate':str(rate)})
        return await execute(request,callback,maximum=4096)

    @router.post('/session/waveform')
    async def waveform(request:Request):
        def callback(data):
            snapshot=store.get(_token(request),expected_sha256=_revision(request))
            return _response({'archive_sha256':snapshot.archive_sha256,'waveform':_waveform(snapshot,_preview_request(data))})
        return await execute(request,callback,maximum=4096)

    @router.post('/session/source-waveform')
    async def source_waveform(request:Request):
        def callback(data):
            snapshot=store.get(_token(request),expected_sha256=_revision(request))
            return _response({'archive_sha256':snapshot.archive_sha256,**_source_waveform(snapshot,data)})
        return await execute(request,callback,maximum=4096)

    @router.post('/session/coverage')
    async def coverage(request:Request):
        def callback(data):
            snapshot=store.get(_token(request),expected_sha256=_revision(request))
            row=_object(_decode(data),{'program'},{'trigger','key_low','key_high','velocity_low','velocity_high'},'studio coverage')
            _label(row['program'],'program');programs={p.name:p for p in snapshot.bundle.project.bank.programs}
            if row['program'] not in programs: raise SequenceError('unknown instrument program')
            result=inspect_program_coverage(programs[row.pop('program')],**row)
            return _response({'archive_sha256':snapshot.archive_sha256,'coverage':result.as_dict(include_spans=False)})
        return await execute(request,callback,maximum=4096)

    @router.post('/session/analysis')
    async def analysis(request:Request):
        def callback(data):
            from .sample_instrument_analysis import inspect_instrument_score
            snapshot=store.get(_token(request),expected_sha256=_revision(request))
            row=_object(_decode(data),set(),{'bins'},'studio analysis request')
            return _response({'archive_sha256':snapshot.archive_sha256,
                'analysis':inspect_instrument_score(snapshot.bundle.project,**row)})
        return await execute(request,callback,maximum=4096)

    return router


def create_studio_app(store:InstrumentStudioStore|None=None)->FastAPI:
    app=FastAPI(title='Sonumio local instrument studio',docs_url=None,redoc_url=None,openapi_url=None)
    app.include_router(create_instrument_router(store))
    return app
