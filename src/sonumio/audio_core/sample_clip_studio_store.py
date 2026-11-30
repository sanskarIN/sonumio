"""Bounded, in-memory capability store for the local clip editor.

A session token identifies no disk path. Revisions are immutable verified
archives. Both an archive digest and a monotonic revision counter must match
before an edit can be published, including when an edit restores old bytes.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
import secrets
import threading
import time
from typing import Callable, Mapping

from .contracts import AudioBuffer
from .sample_asset_identity import _sha
from .sample_clip_io import (VerifiedClipBundle, create_clip_bundle, encode_session,
                             verify_clip_bundle)
from .sample_clip_model import ClipSession
from .sample_instrument_studio_store import (
    StudioLimits, SessionCapacity, SessionConflict, SessionNotFound, TOKEN,
)
from .sample_sequence import SequenceError, _integer


@dataclass(frozen=True, slots=True)
class ClipSnapshot:
    bundle: VerifiedClipBundle
    archive: bytes
    revision: int

    @property
    def archive_sha256(self):
        return self.bundle.archive_sha256

    @property
    def bytes_retained(self):
        return (len(self.archive) + 2 * len(encode_session(self.bundle.session))
                + sum(asset.spec.byte_count for asset in self.bundle.session.assets))


@dataclass(frozen=True, slots=True)
class _Entry:
    snapshot: ClipSnapshot
    touched: float
    size: int


class ClipStudioStore:
    """Never evict a live session implicitly to admit a new session."""

    def __init__(self, limits: StudioLimits = StudioLimits(), *,
                 clock: Callable[[], float] = time.monotonic):
        if type(limits) is not StudioLimits or not callable(clock):
            raise SequenceError("invalid clip studio configuration")
        self.limits = limits
        self._clock = clock
        self._lock = threading.RLock()
        self._entries: dict[str, _Entry] = {}
        self._bytes = 0

    def _expire(self, now):
        expired = tuple(token for token, entry in self._entries.items()
                        if now - entry.touched >= self.limits.idle_seconds)
        for token in expired:
            self._bytes -= self._entries.pop(token).size

    def _entry(self, token):
        if type(token) is not str or TOKEN.fullmatch(token) is None:
            raise SessionNotFound("clip session missing or expired")
        if token not in self._entries:
            raise SessionNotFound("clip session missing or expired")
        return self._entries[token]

    @staticmethod
    def _check(snapshot, digest, revision):
        if digest is not None:
            _sha(digest)
            if snapshot.archive_sha256 != digest:
                raise SessionConflict("clip archive revision changed")
        if revision is not None:
            _integer(revision, "studio revision", 0, 2**53 - 1)
            if snapshot.revision != revision:
                raise SessionConflict("clip session revision changed")

    @property
    def usage(self):
        with self._lock:
            self._expire(self._clock())
            return len(self._entries), self._bytes

    def _decode(self, archive, revision, expected_sha256=None):
        if type(archive) is not bytes or not 1 <= len(archive) <= self.limits.upload_bytes:
            raise SessionCapacity("clip archive exceeds upload limit")
        snapshot = ClipSnapshot(verify_clip_bundle(archive, expected_sha256=expected_sha256),
                                archive, revision)
        size = snapshot.bytes_retained
        if size > self.limits.session_bytes:
            raise SessionCapacity("clip session exceeds retained-byte limit")
        return snapshot, size

    def create(self, archive, *, expected_sha256=None):
        with self._lock:
            self._expire(self._clock())
            if len(self._entries) >= self.limits.sessions:
                raise SessionCapacity("clip session count limit reached")
        snapshot, size = self._decode(archive, 0, expected_sha256)
        with self._lock:
            now = self._clock()
            self._expire(now)
            if (len(self._entries) >= self.limits.sessions
                    or self._bytes + size > self.limits.store_bytes):
                raise SessionCapacity("clip session store full")
            token = secrets.token_hex(32)
            while token in self._entries:
                token = secrets.token_hex(32)
            self._entries[token] = _Entry(snapshot, now, size)
            self._bytes += size
            return token, snapshot

    def get(self, token, *, expected_sha256=None, expected_revision=None, touch=True):
        if type(touch) is not bool:
            raise SequenceError("invalid clip touch policy")
        with self._lock:
            now = self._clock()
            self._expire(now)
            entry = self._entry(token)
            self._check(entry.snapshot, expected_sha256, expected_revision)
            if touch:
                self._entries[token] = replace(entry, touched=now)
            return entry.snapshot

    def replace(self, token: str, session: ClipSession, sources: Mapping[str, AudioBuffer],
                *, expected_sha256: str, expected_revision: int) -> ClipSnapshot:
        if type(session) is not ClipSession:
            raise SequenceError("expected clip session")
        _sha(expected_sha256)
        _integer(expected_revision, "studio revision", 0, 2**53 - 2)
        old = self.get(token, expected_sha256=expected_sha256,
                       expected_revision=expected_revision)
        archive = create_clip_bundle(session, sources)
        if archive == old.archive:
            return self.get(token, expected_sha256=expected_sha256,
                            expected_revision=expected_revision)
        snapshot, size = self._decode(archive, old.revision + 1)
        with self._lock:
            now = self._clock()
            self._expire(now)
            entry = self._entry(token)
            self._check(entry.snapshot, expected_sha256, expected_revision)
            total = self._bytes - entry.size + size
            if total > self.limits.store_bytes:
                raise SessionCapacity("clip session store full after edit")
            self._entries[token] = _Entry(snapshot, now, size)
            self._bytes = total
            return snapshot

    def restore(self, token, archive, *, expected_sha256, expected_revision,
                expected_restore_sha256):
        """Restore exact previously exported bytes without resetting revision."""
        _sha(expected_restore_sha256)
        if type(archive) is not bytes or sha256(archive).hexdigest() != expected_restore_sha256:
            raise SessionConflict("restore archive digest mismatch")
        self.get(token, expected_sha256=expected_sha256,
                 expected_revision=expected_revision)
        checked, _ = self._decode(archive, 0, expected_restore_sha256)
        return self.replace(token, checked.bundle.session, checked.bundle.sources,
                            expected_sha256=expected_sha256,
                            expected_revision=expected_revision)

    def delete(self, token, *, expected_sha256=None, expected_revision=None):
        with self._lock:
            self._expire(self._clock())
            entry = self._entry(token)
            self._check(entry.snapshot, expected_sha256, expected_revision)
            self._bytes -= self._entries.pop(token).size

    def clear(self):
        with self._lock:
            self._entries.clear()
            self._bytes = 0
