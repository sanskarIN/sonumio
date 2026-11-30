from pathlib import Path
from hashlib import sha256

import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from sonumio.audio_core.sample_studio_server import (
    ASSETS, API_PREFIX, SECURITY_HEADERS, StudioServerError,
    create_local_studio, load_studio_assets, main,
)


@pytest.fixture
def root(tmp_path):
    for _, (name, _) in ASSETS.items():
        (tmp_path / name).write_text(f"fixture: {name}\n", encoding="utf-8")
    return tmp_path


@pytest.fixture
def application(root):
    async def endpoint(request):
        return JSONResponse({"api": True}, headers={"Cache-Control": "public"})
    api = Starlette(routes=[Route(API_PREFIX + "/capabilities", endpoint)])
    return create_local_studio(root, api=api)


@pytest.fixture
def client(application):
    with TestClient(application, base_url="http://127.0.0.1:8765") as instance:
        yield instance


@pytest.mark.parametrize("route", tuple(ASSETS))
def test_exact_static_bytes_and_content_type(client, root, route):
    filename, media = ASSETS[route]
    expected = (root / filename).read_bytes()
    response = client.get(route)
    assert response.status_code == 200
    assert response.content == expected
    assert response.headers["content-type"] == media
    assert response.headers["content-length"] == str(len(expected))
    assert response.headers["etag"] == '"' + sha256(expected).hexdigest() + '"'
    for name, value in SECURITY_HEADERS.items():
        assert response.headers[name] == value


@pytest.mark.parametrize("route", tuple(ASSETS))
def test_head_and_conditional_get(client, route):
    original = client.get(route)
    head = client.head(route)
    assert head.status_code == 200 and head.content == b""
    assert head.headers["content-length"] == original.headers["content-length"]
    unchanged = client.get(route, headers={"If-None-Match": original.headers["etag"]})
    assert unchanged.status_code == 304 and unchanged.content == b""
    assert client.get(route, headers={"If-None-Match": '"other"'}).status_code == 200


@pytest.mark.parametrize("host", ["evil.test", "localhost.evil.test", "127.0.0.1:0", "127.0.0.1:65536", "127.0.0.1@evil.test", "0.0.0.0", "[::]", "localhost:"])
@pytest.mark.parametrize("route", ["/", API_PREFIX + "/capabilities"])
def test_nonloopback_hosts_rejected(client, host, route):
    assert client.get(route, headers={"Host": host}).status_code == 403


@pytest.mark.parametrize("host", ["127.0.0.1", "127.0.0.1:8765", "localhost", "localhost:8765", "[::1]", "[::1]:8765"])
def test_loopback_hosts_allowed(client, host):
    assert client.get("/", headers={"Host": host, "Origin": "http://" + host}).status_code == 200


@pytest.mark.parametrize("headers", [
    {"Origin": "https://127.0.0.1:8765"},
    {"Origin": "http://localhost:8765"},
    {"Origin": "null"},
    {"Origin": "https://example.test"},
    {"Sec-Fetch-Site": "cross-site"},
    {"Sec-Fetch-Site": "same-site"},
])
def test_cross_origin_headers_rejected(client, headers):
    assert client.get("/", headers=headers).status_code == 403


def test_duplicate_host_rejected(client):
    assert client.get("/", headers=[("Host", "127.0.0.1"), ("Host", "127.0.0.1")]).status_code == 403


@pytest.mark.parametrize("path", ["/README.md", "/assets/private.txt", "/assets/%6dain.mjs", "/assets//main.mjs", "/assets/%2e%2e/index.html", "/v1/models", "/docs", "/assets", "/assets/main.mjs/", "/assets/%5Cmain.mjs"])
def test_no_arbitrary_static_or_other_api_paths(client, path):
    assert client.get(path).status_code == 404


@pytest.mark.parametrize("method", ["POST", "PUT", "DELETE", "PATCH", "OPTIONS"])
def test_static_methods_rejected(client, method):
    response = client.request(method, "/")
    assert response.status_code == 405
    assert response.headers["allow"] == "GET, HEAD"


def test_api_delegates_and_overrides_cache_header(client):
    response = client.get(API_PREFIX + "/capabilities")
    assert response.json() == {"api": True}
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["content-security-policy"] == SECURITY_HEADERS["Content-Security-Policy"]


def test_assets_snapshotted_at_startup(client, root):
    before = client.get("/").content
    (root / "index.html").write_text("changed", encoding="utf-8")
    assert client.get("/").content == before


def test_missing_asset(root):
    (root / "editor.mjs").unlink()
    with pytest.raises(StudioServerError, match="Cannot read"):
        load_studio_assets(root)


@pytest.mark.parametrize("data", [b"", b"\xff", b"\0", b"a" * (512 * 1024 + 1)])
def test_invalid_asset(root, data):
    (root / "editor.mjs").write_bytes(data)
    with pytest.raises(StudioServerError):
        load_studio_assets(root)


def test_asset_symlink_rejected(root, tmp_path):
    path = root / "editor.mjs"
    path.unlink()
    target = tmp_path / "separate.txt"
    target.write_text("external", encoding="utf-8")
    try:
        path.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable")
    with pytest.raises(StudioServerError, match="symlink"):
        load_studio_assets(root)


def test_check_mode_does_not_import_api(root, capsys):
    assert main(["--studio-dir", str(root), "--check"]) == 0
    assert "Validated 7" in capsys.readouterr().out


def test_actual_source_assets():
    root = Path(__file__).resolve().parents[1] / "web" / "instrument-studio"
    assets = load_studio_assets(root)
    assert b"Sonumio Instrument Studio" in assets["/"].body
    assert b"StudioClient" in assets["/assets/main.mjs"].body
