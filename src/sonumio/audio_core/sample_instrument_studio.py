"""Standalone same-origin loopback studio; no public deployment support.

Run from a checkout with the explicit web asset directory. Static files are
loaded once from a developer-selected directory, never from request paths.
"""
from __future__ import annotations
import argparse
from pathlib import Path

from fastapi import HTTPException, Request
from fastapi.responses import Response

from .sample_instrument_studio_api import create_studio_app, _header, _loopback_authority
from .sample_instrument_studio_store import InstrumentStudioStore
from .sample_sequence import SequenceError
from .sample_sequence_bundle import _read_local_bytes

ASSETS = {'index.html':'text/html', 'studio.css':'text/css', 'contract.mjs':'text/javascript',
          'client.mjs':'text/javascript', 'editor.mjs':'text/javascript', 'main.mjs':'text/javascript',
          'plots.mjs':'text/javascript'}
MAX_ASSET_BYTES = 256 * 1024
SECURITY_HEADERS = {
    'Cache-Control':'no-store', 'X-Content-Type-Options':'nosniff',
    'Referrer-Policy':'no-referrer', 'X-Frame-Options':'DENY',
    'Content-Security-Policy': "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; media-src blob: 'self'; img-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
}


def create_local_studio_app(web_dir: str | Path, store: InstrumentStudioStore | None = None):
    root=Path(web_dir)
    if not root.is_dir() or root.is_symlink():
        raise SequenceError('studio requires an explicit ordinary asset directory')
    assets={name: _read_local_bytes(root/name, MAX_ASSET_BYTES) for name in ASSETS}
    for content in assets.values():
        try: content.decode('utf-8')
        except UnicodeError as exc: raise SequenceError('studio asset must be UTF-8') from exc
    app=create_studio_app(store)

    @app.middleware('http')
    async def secure(request: Request, call_next):
        hosts=request.headers.getlist('host')
        if len(hosts)!=1 or not _loopback_authority(hosts[0]):
            return Response('Loopback Host required', status_code=403, headers=SECURITY_HEADERS)
        response=await call_next(request)
        for key,value in SECURITY_HEADERS.items(): response.headers[key]=value
        return response

    @app.get('/')
    async def index():
        return Response(assets['index.html'],media_type=ASSETS['index.html'])

    @app.get('/assets/{name}')
    async def asset(name:str):
        if name not in ASSETS or name=='index.html':
            raise HTTPException(404,'Unknown studio asset')
        return Response(assets[name],media_type=ASSETS[name])

    return app


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--web-dir',type=Path,required=True)
    parser.add_argument('--port',type=int,default=8001)
    args=parser.parse_args(argv)
    if not 1024<=args.port<=65535: parser.error('port must be in 1024..65535')
    import uvicorn
    uvicorn.run(create_local_studio_app(args.web_dir),host='127.0.0.1',port=args.port,
                proxy_headers=False,access_log=False,limit_concurrency=16)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
