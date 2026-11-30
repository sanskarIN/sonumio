"""Opt-in same-origin clip editing API; never bind to a public interface."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import threading

import anyio
import numpy as np
from fastapi import APIRouter, FastAPI, HTTPException, Request
from starlette.concurrency import run_in_threadpool

from .contracts import make_buffer
from .dither import QuantizationSettings
from .errors import AudioContractError, AudioIntegrityError, AudioLimitError, AudioFormatError
from .sample_asset_identity import _decode, _sha
from .sample_clip_assets import add_asset
from .sample_clip_inspection import inspect_timeline, inspect_waveforms
from .sample_clip_io import encode_session, create_clip_bundle
from .sample_clip_model import ClipRegion, ClipSession, ClipTrack
from .sample_clip_render import ClipRenderOptions, inspect_clip_render
from .sample_clip_studio_store import ClipStudioStore
from .sample_clip_transaction import MAX_TRANSACTION_BYTES, apply_clip_edits
from .sample_instrument_studio_api import _body, _header, _loopback_authority, _response
from .sample_instrument_studio_store import SessionCapacity, SessionConflict, SessionNotFound, TOKEN
from .sample_preview_waveform import WaveformAccumulator, WaveformPlan
from .sample_sequence import SequenceError, _integer, _label, _number
from .sample_sequence_io import _object
from .sample_sequence_preview import FrameRegion
from .waveio import decode_wav_bytes, encode_wav_bytes

PREFIX = "/v1/clip-studio"
CLIENT_HEADER = "x-sonumio-clip-client"
TOKEN_HEADER = "x-sonumio-clip-session"
DIGEST_HEADER = "x-sonumio-archive-sha256"
REVISION_HEADER = "x-sonumio-revision"
MAX_PREVIEW_SECONDS = 10
MAX_PREVIEW_WORK = 30_000_000
MAX_BINS = 1024


def _guard(request):
    host = _header(request, "host", required=True)
    if not _loopback_authority(host):
        raise HTTPException(403, "Clip studio accepts loopback hosts only")
    if _header(request, "origin") not in (None, "http://" + host):
        raise HTTPException(403, "Same-origin requests required")
    if _header(request, "sec-fetch-site") not in (None, "same-origin", "none"):
        raise HTTPException(403, "Cross-site requests are not accepted")
    if _header(request, CLIENT_HEADER) != "v1":
        raise HTTPException(403, "Explicit clip client header required")


def _token(request):
    token = _header(request, TOKEN_HEADER, required=True)
    if TOKEN.fullmatch(token) is None:
        raise HTTPException(404, "Clip session missing or expired")
    return token


def _digest(request, name=DIGEST_HEADER, *, required=True):
    value = _header(request, name, required=required)
    if value is not None:
        try:
            _sha(value)
        except SequenceError as exc:
            raise HTTPException(400, "Invalid SHA256 header") from exc
    return value


def _revision(request):
    value = _header(request, REVISION_HEADER, required=True)
    if not value.isascii() or not value.isdecimal() or len(value) > 16:
        raise HTTPException(400, "Invalid revision header")
    result = int(value)
    if result > 2**53-1 or str(result) != value:
        raise HTTPException(400, "Invalid revision header")
    return result


def _expect(request):
    return {"expected_sha256": _digest(request), "expected_revision": _revision(request)}


def _summary(snapshot):
    return {**snapshot.bundle.summary(), "protocol": "sonumio-clip-studio-session-v1",
            "revision": snapshot.revision,
            "session": _decode(encode_session(snapshot.bundle.session)),
            "ephemeral": True}


def _error(exc):
    if isinstance(exc, SessionNotFound):
        return HTTPException(404, "Clip session missing or expired")
    if isinstance(exc, (SessionConflict, AudioIntegrityError)):
        return HTTPException(409, str(exc))
    if isinstance(exc, SessionCapacity):
        return HTTPException(429, str(exc))
    if isinstance(exc, AudioLimitError):
        return HTTPException(413, str(exc))
    if isinstance(exc, (SequenceError, AudioContractError, AudioFormatError)):
        return HTTPException(422, str(exc))
    return None


@dataclass(frozen=True, slots=True)
class PreviewRequest:
    start: int
    stop: int
    track: str | None = None
    gain: float = 1.
    bins: int = 256

    def __post_init__(self):
        ClipRegion(self.start, self.stop)
        if self.track is not None:
            _label(self.track, "preview track")
        _number(self.gain, "preview gain", 0, 1)
        _integer(self.bins, "preview bins", 1, MAX_BINS)

    @property
    def region(self):
        return ClipRegion(self.start, self.stop)


def _preview_request(data):
    return PreviewRequest(**_object(_decode(data), {"start", "stop"},
                                    {"track", "gain", "bins"}, "clip preview"))


def _options(snapshot, request):
    if request.region.frames > snapshot.bundle.session.sample_rate * MAX_PREVIEW_SECONDS:
        raise AudioLimitError("preview exceeds ten-second limit")
    tracks = () if request.track is None else (request.track,)
    options = ClipRenderOptions(request.region, retain_tracks=tracks, solo_tracks=tracks)
    estimate = inspect_clip_render(snapshot.bundle.session, options)
    if estimate.work_units > MAX_PREVIEW_WORK:
        raise AudioLimitError("preview exceeds studio work limit")
    return options


def _preview(snapshot, request):
    result = snapshot.bundle.prepare(_options(snapshot, request)).render()
    audio = result.audio if request.track is None else result.tracks[request.track]
    samples = audio.samples.astype(np.float64) * request.gain
    if np.max(np.abs(samples)) > 1:
        raise AudioContractError("preview would clip; lower preview gain explicitly")
    return encode_wav_bytes(make_buffer(samples.astype(np.float32), audio.sample_rate),
                            settings=QuantizationSettings(bits=16))


def _waveform(snapshot, request):
    prepared = snapshot.bundle.prepare(_options(snapshot, request))
    session = snapshot.bundle.session
    meter = WaveformAccumulator(session.sample_rate, session.channels,
        WaveformPlan(FrameRegion(request.start, request.stop),
                     min(request.bins, request.region.frames)))
    for block in prepared.blocks():
        audio = block.audio if request.track is None else block.tracks[request.track]
        if request.gain != 1.:
            audio = make_buffer((audio.samples.astype(np.float64) * request.gain).astype(np.float32),
                                audio.sample_rate)
        meter.push(block.region.start, audio)
    return meter.finish().as_dict()


def _source_waveform(snapshot, data):
    row = _object(_decode(data), {"source", "start", "stop", "bins"}, set(), "source waveform")
    _label(row["source"], "source")
    source = snapshot.bundle.sources.get(row["source"])
    if source is None:
        raise SequenceError("unknown clip source")
    region = FrameRegion(row["start"], row["stop"])
    if region.stop > source.frames or region.frames > source.sample_rate * MAX_PREVIEW_SECONDS:
        raise AudioLimitError("source preview outside bounded region")
    _integer(row["bins"], "source bins", 1, MAX_BINS)
    meter = WaveformAccumulator(source.sample_rate, source.channels,
                               WaveformPlan(region, min(row["bins"], region.frames)))
    for start in range(region.start, region.stop, 4096):
        meter.push(start, source.sliced(start, min(start + 4096, region.stop)))
    return meter.finish().as_dict()


def create_clip_router(store=None):
    store = ClipStudioStore() if store is None else store
    if type(store) is not ClipStudioStore:
        raise SequenceError("expected clip studio store")
    router = APIRouter(prefix=PREFIX)
    admission = threading.Lock()

    async def execute(request, callback, *, maximum=None, media_type="application/json"):
        _guard(request)
        if not admission.acquire(blocking=False):
            raise HTTPException(429, "Clip studio busy; retry explicitly")
        try:
            data = None
            if maximum is not None:
                try:
                    with anyio.fail_after(15):
                        data = await _body(request, maximum, media_type)
                except TimeoutError as exc:
                    raise HTTPException(408, "Clip request body timed out") from exc
            return await run_in_threadpool(callback, data)
        except Exception as exc:
            mapped = _error(exc)
            if mapped is not None:
                raise mapped from exc
            raise
        finally:
            admission.release()

    @router.get("/capabilities")
    async def capabilities(request: Request):
        _guard(request)
        return _response({"protocol": "sonumio-clip-studio-v1", "limits": asdict(store.limits),
                          "preview_seconds": MAX_PREVIEW_SECONDS, "preview_bins": MAX_BINS,
                          "ephemeral": True, "persistent_uploads": False})

    def open_archive(data, expected=None):
        token, snapshot = store.create(data, expected_sha256=expected)
        try:
            return _response({"session_token": token, **_summary(snapshot)}, status=201)
        except BaseException:
            store.delete(token)
            raise

    @router.post("/session", status_code=201)
    async def open_session(request: Request):
        return await execute(request, lambda data: open_archive(data, _digest(request, required=False)),
                             maximum=store.limits.upload_bytes, media_type="application/zip")

    @router.post("/session/new", status_code=201)
    async def new_session(request: Request):
        def callback(data):
            row = _object(_decode(data), {"sample_rate", "frames", "channels"}, set(), "new clip session")
            session = ClipSession(**row, assets=(), tracks=(ClipTrack("track-1"),), clips=())
            return open_archive(create_clip_bundle(session, {}))
        return await execute(request, callback, maximum=4096)

    @router.get("/session")
    async def current(request: Request):
        return await execute(request, lambda _: _response(_summary(store.get(_token(request)))))

    @router.delete("/session")
    async def close(request: Request):
        def callback(_):
            store.delete(_token(request), **_expect(request))
            return _response({"closed": True})
        return await execute(request, callback)

    @router.get("/session/archive")
    async def archive(request: Request):
        def callback(_):
            snapshot = store.get(_token(request), **_expect(request))
            return _response(snapshot.archive, media_type="application/zip",
                headers={"Content-Disposition": 'attachment; filename="clip-session.zip"',
                         DIGEST_HEADER: snapshot.archive_sha256})
        return await execute(request, callback)

    @router.post("/session/edit")
    async def edit(request: Request):
        def callback(data):
            token, expect = _token(request), _expect(request)
            snapshot = store.get(token, **expect)
            result = apply_clip_edits(snapshot.bundle.session, data)
            updated = store.replace(token, result.session, snapshot.bundle.sources, **expect)
            return _response({**_summary(updated), "edit": result.as_dict()})
        return await execute(request, callback, maximum=MAX_TRANSACTION_BYTES)

    @router.post("/session/source")
    async def source(request: Request):
        def callback(data):
            token, expect = _token(request), _expect(request)
            snapshot = store.get(token, **expect)
            name = _header(request, "x-sonumio-source-name", required=True)
            _label(name, "source name")
            if sha256(data).hexdigest() != _digest(request, "x-sonumio-source-sha256"):
                raise AudioIntegrityError("WAV upload digest mismatch")
            audio = decode_wav_bytes(data)
            edited = add_asset(snapshot.bundle.session, snapshot.bundle.sources, name, audio)
            updated = store.replace(token, edited.session, edited.sources, **expect)
            return _response(_summary(updated))
        return await execute(request, callback, maximum=store.limits.upload_bytes, media_type="audio/wav")

    @router.post("/session/restore")
    async def restore(request: Request):
        def callback(data):
            snapshot = store.restore(_token(request), data, **_expect(request),
                                     expected_restore_sha256=_digest(request, "x-sonumio-restore-sha256"))
            return _response(_summary(snapshot))
        return await execute(request, callback, maximum=store.limits.upload_bytes, media_type="application/zip")

    @router.post("/session/preview")
    async def preview(request: Request):
        def callback(data):
            snapshot = store.get(_token(request), **_expect(request))
            options = _preview_request(data)
            wav = _preview(snapshot, options)
            return _response(wav, media_type="audio/wav",
                             headers={DIGEST_HEADER: snapshot.archive_sha256,
                                      "x-sonumio-wav-sha256": sha256(wav).hexdigest(),
                                      "x-sonumio-frames": str(options.region.frames),
                                      "x-sonumio-sample-rate": str(snapshot.bundle.session.sample_rate)})
        return await execute(request, callback, maximum=4096)

    @router.post("/session/waveform")
    async def waveform(request: Request):
        def callback(data):
            snapshot = store.get(_token(request), **_expect(request))
            return _response({"archive_sha256": snapshot.archive_sha256,
                              "waveform": _waveform(snapshot, _preview_request(data))})
        return await execute(request, callback, maximum=4096)

    @router.post("/session/source-waveform")
    async def source_waveform(request: Request):
        def callback(data):
            snapshot = store.get(_token(request), **_expect(request))
            return _response({"archive_sha256": snapshot.archive_sha256,
                              "waveform": _source_waveform(snapshot, data)})
        return await execute(request, callback, maximum=4096)

    @router.post("/session/timeline")
    async def timeline(request: Request):
        def callback(data):
            snapshot = store.get(_token(request), **_expect(request))
            row = _object(_decode(data), {"start", "stop"}, set(), "clip timeline")
            return _response({"archive_sha256": snapshot.archive_sha256,
                              "timeline": inspect_timeline(snapshot.bundle.session, ClipRegion(**row))})
        return await execute(request, callback, maximum=4096)

    return router


def create_studio_app(store=None):
    app = FastAPI(title="Sonumio local clip studio", docs_url=None, redoc_url=None, openapi_url=None)
    app.include_router(create_clip_router(store))
    return app
