"""Exercise revision guards, local admission, and actual clip PCM previews."""
from dataclasses import replace
from hashlib import sha256
from threading import Event, Thread

import numpy as np
import pytest
from fastapi.testclient import TestClient

from sonumio.audio_core.contracts import make_buffer
from sonumio.audio_core.sample_asset_identity import SourceIdentity
from sonumio.audio_core.sample_clip_io import create_clip_bundle, session_sha256
from sonumio.audio_core.sample_clip_model import AudioClip, ClipSession, ClipTrack
from sonumio.audio_core.sample_clip_studio_api import create_studio_app, PREFIX
from sonumio.audio_core.sample_clip_studio_store import ClipStudioStore
from sonumio.audio_core.sample_clip_transaction import encode_edit_plan
from sonumio.audio_core.sample_instrument_studio_store import (
    StudioLimits, SessionCapacity, SessionConflict, SessionNotFound,
)
from sonumio.audio_core.waveio import decode_wav_bytes, encode_wav_bytes


def fixture():
    audio = make_buffer(np.linspace(-.2, .2, 80, dtype=np.float32)[None, :], 8000)
    identity = SourceIdentity.from_audio("sample", audio)
    session = ClipSession(8000, 160, 1, (identity,), (ClipTrack("track"),),
                          (AudioClip("clip", "track", "sample", 20, 0, 80),))
    sources = {"sample": audio}
    return session, sources, create_clip_bundle(session, sources)


def limits(**changes):
    return replace(StudioLimits(), **changes)


def test_store_revision_restoration_rejects_aba():
    session, sources, archive = fixture()
    store = ClipStudioStore()
    token, initial = store.create(archive)
    changed = store.replace(token, replace(session, master_gain=.5), sources,
                            expected_sha256=initial.archive_sha256, expected_revision=0)
    assert changed.revision == 1
    restored = store.restore(token, archive, expected_sha256=changed.archive_sha256,
                             expected_revision=1, expected_restore_sha256=initial.archive_sha256)
    assert restored.archive == archive
    assert restored.revision == 2
    with pytest.raises(SessionConflict):
        store.replace(token, session, sources, expected_sha256=initial.archive_sha256,
                      expected_revision=0)


def test_store_noop_keeps_revision_and_memory():
    session, sources, archive = fixture()
    store = ClipStudioStore()
    token, original = store.create(archive)
    result = store.replace(token, session, sources,
                           expected_sha256=original.archive_sha256, expected_revision=0)
    assert result is original
    assert store.usage == (1, original.bytes_retained)
    store.clear()
    assert store.usage == (0, 0)


def test_store_idle_limit_and_touch():
    now = [0.]
    store = ClipStudioStore(limits(idle_seconds=5), clock=lambda: now[0])
    _, _, archive = fixture()
    token, snapshot = store.create(archive)
    now[0] = 4
    assert store.get(token).revision == 0
    now[0] = 8
    store.get(token, touch=False)
    now[0] = 9
    with pytest.raises(SessionNotFound):
        store.get(token)
    assert store.usage == (0, 0)


def test_store_count_and_byte_limits():
    _, _, archive = fixture()
    store = ClipStudioStore(limits(sessions=1))
    token, snapshot = store.create(archive)
    with pytest.raises(SessionCapacity):
        store.create(archive)
    assert store.usage == (1, snapshot.bytes_retained)
    store.delete(token, expected_sha256=snapshot.archive_sha256, expected_revision=0)
    token, _ = store.create(archive)
    assert store.get(token).revision == 0
    with pytest.raises(SessionCapacity):
        ClipStudioStore(limits(upload_bytes=1024)).create(archive)


@pytest.mark.parametrize("token", ["", "../sample", "A"*64, "0"*63, None])
def test_unknown_capability_is_not_path(token):
    store = ClipStudioStore()
    with pytest.raises(SessionNotFound):
        store.get(token)


def test_store_failed_replace_does_not_publish():
    session, sources, archive = fixture()
    store = ClipStudioStore()
    token, snapshot = store.create(archive)
    with pytest.raises(SessionConflict):
        store.replace(token, session, sources, expected_sha256="0"*64, expected_revision=0)
    assert store.get(token) is snapshot


def test_store_compare_and_swap_concurrent_updates():
    session, sources, archive = fixture()
    store = ClipStudioStore()
    token, first = store.create(archive)
    go = Event()
    results = []

    def update(gain):
        go.wait()
        try:
            results.append(store.replace(token, replace(session, master_gain=gain), sources,
                                         expected_sha256=first.archive_sha256, expected_revision=0))
        except SessionConflict as exc:
            results.append(exc)

    threads = [Thread(target=update, args=(gain,)) for gain in (.25, .75)]
    for thread in threads:
        thread.start()
    go.set()
    for thread in threads:
        thread.join(timeout=5)
        assert not thread.is_alive()
    assert len(results) == 2
    assert sum(isinstance(result, SessionConflict) for result in results) == 1
    assert store.get(token).revision == 1


@pytest.fixture
def client():
    return TestClient(create_studio_app(), base_url="http://127.0.0.1",
                      headers={"x-sonumio-clip-client": "v1"})


def headers(snapshot):
    return {"x-sonumio-clip-session": snapshot["session_token"],
            "x-sonumio-archive-sha256": snapshot["archive_sha256"],
            "x-sonumio-revision": str(snapshot["revision"])}


def opened(client):
    _, _, archive = fixture()
    response = client.post(PREFIX+"/session", content=archive,
                           headers={"content-type": "application/zip",
                                    "x-sonumio-archive-sha256": sha256(archive).hexdigest()})
    assert response.status_code == 201, response.text
    return response.json(), archive


@pytest.mark.parametrize("extra", [
    {"host": "external.example"},
    {"origin": "https://external.example"},
    {"origin": "http://localhost"},
    {"sec-fetch-site": "cross-site"},
    {"x-sonumio-clip-client": "bad"},
])
def test_local_guard(client, extra):
    assert client.get(PREFIX+"/capabilities", headers=extra).status_code == 403


def test_client_header_required():
    client = TestClient(create_studio_app(), base_url="http://localhost")
    assert client.get(PREFIX+"/capabilities").status_code == 403


def test_capabilities_and_archive_roundtrip(client):
    assert client.get(PREFIX+"/capabilities").json()["ephemeral"] is True
    snapshot, archive = opened(client)
    response = client.get(PREFIX+"/session/archive", headers=headers(snapshot))
    assert response.status_code == 200
    assert response.content == archive
    assert response.headers["x-sonumio-archive-sha256"] == sha256(archive).hexdigest()
    assert response.headers["cache-control"] == "no-store"
    closed = client.delete(PREFIX+"/session", headers=headers(snapshot))
    assert closed.json() == {"closed": True}
    assert client.get(PREFIX+"/session", headers=headers(snapshot)).status_code == 404


@pytest.mark.parametrize("revision", ["-1", "01", "1.0", "9007199254740992"])
def test_revision_header_canonical(client, revision):
    snapshot, _ = opened(client)
    request_headers = headers(snapshot)
    request_headers["x-sonumio-revision"] = revision
    assert client.get(PREFIX+"/session/archive", headers=request_headers).status_code == 400


def test_edit_transaction_rejects_stale(client):
    snapshot, _ = opened(client)
    plan = {"format": "sonumio-frame-clip-edits-v1",
            "expected_session_sha256": snapshot["session_sha256"],
            "operations": [{"op": "move-clip", "name": "clip", "start": 5}]}
    response = client.post(PREFIX+"/session/edit", headers=headers(snapshot), json=plan)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["revision"] == 1
    assert result["session"]["clips"][0]["start"] == 5
    assert client.post(PREFIX+"/session/edit", headers=headers(snapshot), json=plan).status_code == 409


def test_invalid_transaction_atomic(client):
    snapshot, _ = opened(client)
    plan = {"format": "sonumio-frame-clip-edits-v1",
            "expected_session_sha256": snapshot["session_sha256"],
            "operations": [{"op": "move-clip", "name": "clip", "start": 5},
                           {"op": "delete-clip", "name": "missing"}]}
    response = client.post(PREFIX+"/session/edit", headers=headers(snapshot), json=plan)
    assert response.status_code == 422
    current = client.get(PREFIX+"/session", headers=headers(snapshot)).json()
    assert current["archive_sha256"] == snapshot["archive_sha256"]
    assert current["revision"] == 0


def test_preview_is_actual_pcm(client):
    snapshot, _ = opened(client)
    response = client.post(PREFIX+"/session/preview", headers=headers(snapshot),
                           json={"start": 15, "stop": 45, "gain": .5})
    assert response.status_code == 200, response.text
    assert sha256(response.content).hexdigest() == response.headers["x-sonumio-wav-sha256"]
    actual = decode_wav_bytes(response.content)
    _, sources, _ = fixture()
    expected = np.concatenate((np.zeros(5), sources["sample"].samples[0, :25]*.5))
    np.testing.assert_allclose(actual.samples[0], expected, atol=1/32768)
    assert actual.frames == 30


@pytest.mark.parametrize("track", [None, "track"])
def test_waveform_matches_region(client, track):
    snapshot, _ = opened(client)
    response = client.post(PREFIX+"/session/waveform", headers=headers(snapshot),
                           json={"start": 0, "stop": 160, "track": track, "bins": 8})
    assert response.status_code == 200, response.text
    report = response.json()["waveform"]
    assert report["bin_count"] == 8
    assert report["region"] == {"start": 0, "stop": 160}
    assert report["complete"]


def test_source_waveform_and_timeline(client):
    snapshot, _ = opened(client)
    response = client.post(PREFIX+"/session/source-waveform", headers=headers(snapshot),
                           json={"source": "sample", "start": 0, "stop": 80, "bins": 4})
    assert response.status_code == 200, response.text
    assert response.json()["waveform"]["bin_count"] == 4
    timeline = client.post(PREFIX+"/session/timeline", headers=headers(snapshot),
                           json={"start": 0, "stop": 160}).json()["timeline"]
    assert timeline["authored"]["coverage_frames"] == 80


def test_upload_wav_and_place_clip(client):
    response = client.post(PREFIX+"/session/new", json={"sample_rate": 8000, "frames": 160, "channels": 1})
    assert response.status_code == 201
    snapshot = response.json()
    _, sources, _ = fixture()
    wav = encode_wav_bytes(sources["sample"])
    request_headers = {**headers(snapshot), "content-type": "audio/wav",
                       "x-sonumio-source-name": "imported",
                       "x-sonumio-source-sha256": sha256(wav).hexdigest()}
    response = client.post(PREFIX+"/session/source", headers=request_headers, content=wav)
    assert response.status_code == 200, response.text
    updated = {"session_token": snapshot["session_token"], **response.json()}
    assert updated["session"]["assets"][0]["name"] == "imported"
    assert updated["session"]["clips"] == []
    edit = {"format": "sonumio-frame-clip-edits-v1",
            "expected_session_sha256": updated["session_sha256"],
            "operations": [{"op": "add-clip", "clip": {"name": "imported-clip",
                "track": "track-1", "source": "imported", "start": 0,
                "source_start": 0, "source_stop": 80}}]}
    response = client.post(PREFIX+"/session/edit", headers=headers(updated), json=edit)
    assert response.status_code == 200, response.text
    assert response.json()["revision"] == 2


def test_invalid_upload_digest_rejected(client):
    snapshot, _ = opened(client)
    _, sources, _ = fixture()
    response = client.post(PREFIX+"/session/source", content=encode_wav_bytes(sources["sample"]),
                           headers={**headers(snapshot), "content-type": "audio/wav",
                                    "x-sonumio-source-name": "other",
                                    "x-sonumio-source-sha256": "0"*64})
    assert response.status_code == 409


def test_restore_endpoint_increments_revision(client):
    snapshot, archive = opened(client)
    response = client.post(PREFIX+"/session/edit", headers=headers(snapshot),
                           json={"format": "sonumio-frame-clip-edits-v1",
                                 "expected_session_sha256": snapshot["session_sha256"],
                                 "operations": [{"op": "master-gain", "gain": .5}]})
    updated = {"session_token": snapshot["session_token"], **response.json()}
    response = client.post(PREFIX+"/session/restore", content=archive,
                           headers={**headers(updated), "content-type": "application/zip",
                                    "x-sonumio-restore-sha256": snapshot["archive_sha256"]})
    assert response.status_code == 200, response.text
    assert response.json()["archive_sha256"] == snapshot["archive_sha256"]
    assert response.json()["revision"] == 2


def test_media_type_and_duplicate_json_rejected(client):
    snapshot, _ = opened(client)
    assert client.post(PREFIX+"/session/preview", headers=headers(snapshot),
                       content=b"bad").status_code in (400, 415)
    response = client.post(PREFIX+"/session/preview", headers={**headers(snapshot),
                           "content-type": "application/json"}, content=b'{"start":0,"start":1,"stop":5}')
    assert response.status_code == 422


def test_preview_bounds_and_bad_track(client):
    snapshot, _ = opened(client)
    assert client.post(PREFIX+"/session/preview", headers=headers(snapshot),
                       json={"start": 0, "stop": 161}).status_code == 422
    assert client.post(PREFIX+"/session/preview", headers=headers(snapshot),
                       json={"start": 0, "stop": 5, "track": "missing"}).status_code == 422
