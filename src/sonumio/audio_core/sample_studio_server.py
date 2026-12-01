"""Serve the source-tree instrument studio and its local API on one origin.

The browser application has no build-time dependency on Node. Only the
explicit, immutable asset set is served, with no directory traversal or
fallback to arbitrary local paths. The caller must choose a trusted source
checkout. This server is for a single local user, not public deployment.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
import re
import stat
import sys
from types import MappingProxyType
from typing import Mapping

from starlette.types import ASGIApp, Receive, Scope, Send
from starlette.responses import Response, PlainTextResponse

ASSETS = MappingProxyType({
    "/": ("index.html", "text/html; charset=utf-8"),
    "/assets/studio.css": ("studio.css", "text/css; charset=utf-8"),
    "/assets/main.mjs": ("main.mjs", "text/javascript; charset=utf-8"),
    "/assets/client.mjs": ("client.mjs", "text/javascript; charset=utf-8"),
    "/assets/contract.mjs": ("contract.mjs", "text/javascript; charset=utf-8"),
    "/assets/editor.mjs": ("editor.mjs", "text/javascript; charset=utf-8"),
    "/assets/plots.mjs": ("plots.mjs", "text/javascript; charset=utf-8"),
})
MAX_ASSET_BYTES = 512 * 1024
MAX_TOTAL_BYTES = 2 * 1024 * 1024
API_PREFIX = "/v1/instrument-studio"
LOOPBACK_HOST = re.compile(rb"(?:127\.0\.0\.1|localhost|\[::1\])(?::([0-9]{1,5}))?\Z")
CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; "
       "connect-src 'self'; media-src 'self' blob:; img-src 'self' data:; "
       "base-uri 'none'; form-action 'none'; frame-ancestors 'none'; object-src 'none'")
SECURITY_HEADERS = MappingProxyType({
    "Content-Security-Policy": CSP,
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    "Cache-Control": "no-store",
})


class StudioServerError(ValueError):
    """Local startup or static asset validation failed."""


@dataclass(frozen=True, slots=True)
class StaticAsset:
    body: bytes
    media_type: str
    etag: str


def _read_regular(path: Path, limit: int) -> bytes:
    """Read one bounded regular file, rejecting final-component symlinks.

    The checkout directory and its parents are trusted local inputs. This is
    not a sandbox for a concurrently modified hostile directory tree.
    """
    if path.is_symlink():
        raise StudioServerError(f"Studio asset is a symlink: {path.name}")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    flags |= getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
        with os.fdopen(fd, "rb") as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode) or not 0 < before.st_size <= limit:
                raise StudioServerError(f"Invalid studio asset size or type: {path.name}")
            data = stream.read(limit + 1)
            after = os.fstat(stream.fileno())
    except OSError as exc:
        raise StudioServerError(f"Cannot read studio asset: {path.name}") from exc
    if (len(data) != before.st_size or len(data) > limit
            or (before.st_size, before.st_mtime_ns, before.st_ctime_ns)
            != (after.st_size, after.st_mtime_ns, after.st_ctime_ns)):
        raise StudioServerError(f"Studio asset changed during startup: {path.name}")
    try:
        decoded = data.decode("utf-8")
    except UnicodeError as exc:
        raise StudioServerError(f"Studio asset is not UTF-8: {path.name}") from exc
    if "\0" in decoded:
        raise StudioServerError(f"Studio asset contains NUL: {path.name}")
    return data


def load_studio_assets(directory: str | Path, *, routes=ASSETS) -> Mapping[str, StaticAsset]:
    root = Path(directory)
    if not root.is_dir() or root.is_symlink():
        raise StudioServerError("Expected ordinary instrument-studio source directory")
    snapshot = {}
    total = 0
    for route, (filename, media) in routes.items():
        data = _read_regular(root / filename, MAX_ASSET_BYTES)
        total += len(data)
        if total > MAX_TOTAL_BYTES:
            raise StudioServerError("Instrument studio assets exceed aggregate byte budget")
        snapshot[route] = StaticAsset(data, media, '"' + sha256(data).hexdigest() + '"')
    return MappingProxyType(snapshot)


def _values(scope: Scope, name: bytes) -> tuple[bytes, ...]:
    return tuple(value for key, value in scope.get("headers", []) if key.lower() == name)


def _allowed_host(scope: Scope) -> bool:
    hosts = _values(scope, b"host")
    if len(hosts) != 1:
        return False
    match = LOOPBACK_HOST.fullmatch(hosts[0])
    if match is None or (match.group(1) is not None and not 1 <= int(match.group(1)) <= 65535):
        return False
    origins = _values(scope, b"origin")
    if origins and origins != (b"http://" + hosts[0],):
        return False
    sites = _values(scope, b"sec-fetch-site")
    if sites and sites not in ((b"same-origin",), (b"none",)):
        return False
    return True


def _raw_path_matches(scope: Scope) -> bool:
    """Reject percent-encoded aliases, ambiguous slashes and control paths."""
    path = scope.get("path", "")
    if not isinstance(path, str) or not path.isascii() or not path.startswith("/"):
        return False
    raw = scope.get("raw_path")
    if raw is not None and raw != path.encode("ascii"):
        return False
    if any(ord(c) < 32 or ord(c) == 127 for c in path) or "\\" in path:
        return False
    return all(part not in (".", "..", "") for part in path[1:].split("/")) if path != "/" else True


class LocalStudioApplication:
    """Route exact static paths and the instrument API with loopback guards.

    No static files are read during requests. The API remains responsible for
    its capability token, per-request body limits, and bounded session state.
    """
    def __init__(self, api: ASGIApp, assets: Mapping[str, StaticAsset], *,
                 api_prefix: str = API_PREFIX, asset_routes=ASSETS):
        if not callable(api) or set(assets) != set(asset_routes):
            raise StudioServerError("Incomplete local studio application")
        if any(type(asset) is not StaticAsset for asset in assets.values()):
            raise StudioServerError("Invalid static asset snapshot")
        if not re.fullmatch(r"/v1/[a-z-]+", api_prefix):
            raise StudioServerError("Invalid local API prefix")
        self.api_prefix = api_prefix
        self.api = api
        self.assets = MappingProxyType(dict(assets))

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        kind = scope["type"]
        if kind == "lifespan":
            await self.api(scope, receive, send)
            return
        if kind == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        if kind != "http":
            raise StudioServerError("Unsupported ASGI scope")
        if not _allowed_host(scope):
            await PlainTextResponse("Local same-origin requests only", 403, headers=SECURITY_HEADERS)(scope, receive, send)
            return
        if not _raw_path_matches(scope):
            await PlainTextResponse("Not found", 404, headers=SECURITY_HEADERS)(scope, receive, send)
            return
        path = scope["path"]
        if path.startswith(self.api_prefix + "/"):
            async def guarded_send(message):
                if message["type"] == "http.response.start":
                    existing = [(k, v) for k, v in message.get("headers", [])
                                if k.decode("latin-1").lower() not in {x.lower() for x in SECURITY_HEADERS}]
                    existing.extend((k.lower().encode("ascii"), v.encode("ascii")) for k, v in SECURITY_HEADERS.items())
                    message = {**message, "headers": existing}
                await send(message)
            await self.api(scope, receive, guarded_send)
            return
        if path not in self.assets:
            await PlainTextResponse("Not found", 404, headers=SECURITY_HEADERS)(scope, receive, send)
            return
        if scope["method"] not in ("GET", "HEAD"):
            await PlainTextResponse("Method not allowed", 405, headers={**SECURITY_HEADERS, "Allow": "GET, HEAD"})(scope, receive, send)
            return
        asset = self.assets[path]
        headers = {**SECURITY_HEADERS, "Content-Type": asset.media_type, "ETag": asset.etag}
        # No caching of session data; static representation is immutable for
        # this server process. A strict exact validator is sufficient here.
        if _values(scope, b"if-none-match") == (asset.etag.encode("ascii"),):
            await Response(status_code=304, headers=headers)(scope, receive, send)
            return
        headers["Content-Length"] = str(len(asset.body))
        await Response(asset.body if scope["method"] == "GET" else b"", headers=headers)(scope, receive, send)


def create_local_studio(directory: str | Path, *, api: ASGIApp | None = None) -> LocalStudioApplication:
    assets = load_studio_assets(directory)
    if api is None:
        from .sample_instrument_studio_api import create_studio_app
        api = create_studio_app()
    return LocalStudioApplication(api, assets)


def default_studio_directory() -> Path:
    """Locate assets in a source checkout, never search user directories."""
    source_root = Path(__file__).resolve().parents[3]
    return source_root / "web" / "instrument-studio"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sonumio-instrument-studio", description=__doc__)
    parser.add_argument("--studio-dir", type=Path, default=None, help="Trusted source checkout's web/instrument-studio directory")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--ipv6", action="store_true", help="Bind ::1 instead of 127.0.0.1")
    parser.add_argument("--check", action="store_true", help="Validate static source assets without starting the server")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("port must be in 1..65535")
    root = args.studio_dir if args.studio_dir is not None else default_studio_directory()
    try:
        if args.check:
            assets = load_studio_assets(root)
            print(f"Validated {len(assets)} local studio assets")
            return 0
        app = create_local_studio(root)
    except (StudioServerError, ImportError) as exc:
        print(f"Studio startup failed: {exc}", file=sys.stderr)
        return 2
    import uvicorn
    host = "::1" if args.ipv6 else "127.0.0.1"
    address = "[::1]" if args.ipv6 else host
    print(f"Sonumio local instrument studio: http://{address}:{args.port}/")
    # Do not honor proxy-provided addresses or enable reload/multi-worker
    # behavior: sessions and admission limits are intentionally in-process.
    uvicorn.run(app, host=host, port=args.port, proxy_headers=False, workers=1,
                limit_concurrency=16, timeout_keep_alive=5, access_log=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
