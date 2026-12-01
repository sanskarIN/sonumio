"""Strict portable clip-session JSON and source-bound ZIP interchange."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
import zipfile

from .contracts import AudioBuffer
from .errors import AudioFormatError, AudioIntegrityError, AudioLimitError
from .sample_asset_identity import SourceIdentity, _decode, _json, _sha, pcm_bytes
from .sample_archive_transport import (_asset_path, _member, _checked_zip_members,
    _validate_container, _read_member, _read_local_bytes, _atomic_publish)
from .sample_sequence import SequenceError
from .sample_sequence_io import _array, _object
from .sample_clip_model import (AudioClip, ClipGainCurve, ClipGainPoint, ClipSession,
    ClipTrack, MAX_CLIP_ASSETS, MAX_CLIP_AUTOMATION, MAX_CLIPS, MAX_CLIP_TRACKS, MAX_CLIP_SOURCE_BYTES)
from .sample_clip_render import ClipRenderOptions, PreparedClipSession

FORMAT = "sonumio-frame-clip-session-v1"
MANIFEST = "clip-session.json"
MAX_MANIFEST = 6 * 1024 * 1024
MAX_BUNDLE = MAX_CLIP_SOURCE_BYTES + MAX_MANIFEST + 65536


def parse_curve(raw: object) -> ClipGainCurve | None:
    if raw is None:
        return None
    obj = _object(raw, {"points"}, set(), "clip gain curve")
    return ClipGainCurve(tuple(ClipGainPoint(**_object(row, {"frame", "value"}, set(), "clip gain point"))
                               for row in _array(obj["points"], MAX_CLIP_AUTOMATION, "clip gain points")))


def parse_track(raw: object) -> ClipTrack:
    obj = dict(_object(raw, {"name"}, {"gain", "pan", "mute", "curve"}, "clip track"))
    obj["curve"] = parse_curve(obj.get("curve"))
    return ClipTrack(**obj)


def parse_clip(raw: object) -> AudioClip:
    obj = dict(_object(raw, {"name", "track", "source", "start", "source_start", "source_stop"},
        {"gain", "pan", "reverse", "fade_in", "fade_out", "fade_shape", "curve", "envelope_offset", "envelope_frames"}, "audio clip"))
    obj["curve"] = parse_curve(obj.get("curve"))
    return AudioClip(**obj)


def encode_session(session: ClipSession) -> bytes:
    if type(session) is not ClipSession:
        raise SequenceError("expected clip session")
    data = _json({"format": FORMAT, **asdict(session)})
    if len(data) > MAX_MANIFEST:
        raise AudioLimitError("clip session metadata exceeds byte limit")
    return data


def parse_session(data: bytes) -> ClipSession:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_MANIFEST:
        raise AudioLimitError("invalid clip session manifest byte count")
    obj = _object(_decode(data), {"format", "sample_rate", "frames", "channels", "assets", "tracks", "clips"},
                  {"master_gain"}, "clip session")
    if obj["format"] != FORMAT:
        raise SequenceError("unsupported clip session format")
    sources = tuple(SourceIdentity(**_object(row, {"name", "sample_rate", "frames", "channels", "sha256"},
                            set(), "clip source identity")) for row in _array(obj["assets"], MAX_CLIP_ASSETS, "clip assets"))
    tracks = tuple(parse_track(row) for row in _array(obj["tracks"], MAX_CLIP_TRACKS, "clip tracks"))
    clips = tuple(parse_clip(row) for row in _array(obj["clips"], MAX_CLIPS, "audio clips"))
    return ClipSession(obj["sample_rate"], obj["frames"], obj["channels"], sources, tracks, clips, obj.get("master_gain", 1.))


def session_sha256(session: ClipSession) -> str:
    return sha256(encode_session(session)).hexdigest()


@dataclass(frozen=True, slots=True)
class VerifiedClipBundle:
    session: ClipSession
    sources: Mapping[str, AudioBuffer]
    archive_sha256: str
    archive_bytes: int

    def prepare(self, options: ClipRenderOptions | None = None) -> PreparedClipSession:
        return PreparedClipSession(self.session, self.sources, options or ClipRenderOptions(self.session.region))

    def summary(self):
        return {"protocol": "sonumio-frame-clip-bundle-v1", "archive_sha256": self.archive_sha256,
                "session_sha256": session_sha256(self.session), "archive_bytes": self.archive_bytes,
                "sample_rate": self.session.sample_rate, "frames": self.session.frames,
                "channels": self.session.channels, "assets": len(self.session.assets),
                "tracks": len(self.session.tracks), "clips": len(self.session.clips),
                "source_pcm_verified": True, "rights_verified": False, "model_inference": False}


def create_clip_bundle(session: ClipSession, sources: Mapping[str, AudioBuffer]) -> bytes:
    if type(session) is not ClipSession:
        raise SequenceError("expected clip session")
    snapshot = session.bind(sources)
    data = encode_session(session)
    stream = BytesIO()
    with zipfile.ZipFile(stream, "w", allowZip64=False) as archive:
        archive.writestr(_member(MANIFEST), data)
        for index, asset in enumerate(session.assets):
            archive.writestr(_member(_asset_path(index)), pcm_bytes(snapshot[asset.name]))
    if stream.tell() > MAX_BUNDLE:
        raise AudioLimitError("clip archive exceeds byte limit")
    return stream.getvalue()


def verify_clip_bundle(data: bytes, *, expected_sha256: str | None = None) -> VerifiedClipBundle:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_BUNDLE:
        raise AudioLimitError("invalid clip archive byte count")
    digest = sha256(data).hexdigest()
    if expected_sha256 is not None:
        _sha(expected_sha256)
        if digest != expected_sha256:
            raise AudioIntegrityError("clip archive digest mismatch")
    try:
        with zipfile.ZipFile(BytesIO(data), "r", allowZip64=False) as archive:
            entries = _checked_zip_members(archive, kind="clip archive", index_name=MANIFEST,
                min_members=1, max_members=MAX_CLIP_ASSETS+1, max_index_bytes=MAX_MANIFEST,
                max_payload_bytes=MAX_CLIP_SOURCE_BYTES+MAX_MANIFEST)
            _validate_container(data, archive)
            manifest = _read_member(archive, entries[MANIFEST], entries[MANIFEST].file_size)
            session = parse_session(manifest)
            if encode_session(session) != manifest:
                raise AudioFormatError("clip manifest is not canonical")
            expected = {MANIFEST, *(_asset_path(i) for i in range(len(session.assets)))}
            if set(entries) != expected:
                raise AudioFormatError("unexpected or missing clip archive member")
            for index, asset in enumerate(session.assets):
                if entries[_asset_path(index)].file_size != asset.spec.byte_count:
                    raise AudioIntegrityError("clip source geometry mismatch")
            sources = {}
            for index, asset in enumerate(session.assets):
                payload = _read_member(archive, entries[_asset_path(index)], asset.spec.byte_count)
                sources[asset.name] = asset.decode(payload)
                del payload
    except (zipfile.BadZipFile, zipfile.LargeZipFile, EOFError, NotImplementedError, RuntimeError) as exc:
        raise AudioFormatError("invalid clip archive") from exc
    return VerifiedClipBundle(session, MappingProxyType(sources), digest, len(data))


def read_clip_bundle(path: str | Path, *, expected_sha256: str | None = None) -> VerifiedClipBundle:
    return verify_clip_bundle(_read_local_bytes(path, MAX_BUNDLE), expected_sha256=expected_sha256)


def publish_clip_bundle(path: str | Path, session: ClipSession, sources: Mapping[str, AudioBuffer], *,
                        overwrite: bool = False, expected_sha256: str | None = None) -> VerifiedClipBundle:
    data = create_clip_bundle(session, sources)
    result = verify_clip_bundle(data, expected_sha256=expected_sha256)
    _atomic_publish(Path(path), data, suffix=".zip", overwrite=overwrite)
    return result
