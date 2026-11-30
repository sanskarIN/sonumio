"""Ephemeral local instrument studio sessions with bounded immutable revisions.

Session capabilities are random bearer tokens, never paths. The store has
no filesystem or network access. A monotonic idle timeout and explicit
byte/count limits apply to retained ZIP/decoded PCM data. All edits use a
compare-and-swap archive digest; stale requests cannot overwrite revisions.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import re
import secrets
import threading
import time
from typing import Callable

from .errors import AudioIntegrityError, AudioLimitError
from .sample_instrument_bundle import VerifiedInstrumentBundle, create_instrument_bundle, verify_instrument_bundle
from .sample_instrument_io import InstrumentProject
from .sample_sequence import SequenceError, _integer
from .sample_sequence_project import _sha

MAX_STUDIO_UPLOAD_BYTES = 16 * 1024 * 1024
MAX_STUDIO_SESSION_BYTES = 32 * 1024 * 1024
MAX_STUDIO_STORE_BYTES = 64 * 1024 * 1024
TOKEN = re.compile(r'^[a-f0-9]{64}$')


class SessionNotFound(SequenceError):
    """Missing, expired or invalid local session capability."""


class SessionConflict(AudioIntegrityError):
    """The caller's expected archive revision is stale."""


class SessionCapacity(AudioLimitError):
    """The local ephemeral session store has reached a configured limit."""


@dataclass(frozen=True, slots=True)
class StudioLimits:
    upload_bytes: int = MAX_STUDIO_UPLOAD_BYTES
    session_bytes: int = MAX_STUDIO_SESSION_BYTES
    store_bytes: int = MAX_STUDIO_STORE_BYTES
    sessions: int = 4
    idle_seconds: int = 900

    def __post_init__(self):
        _integer(self.upload_bytes,'studio upload bytes',1024,MAX_STUDIO_UPLOAD_BYTES)
        _integer(self.session_bytes,'studio session bytes',self.upload_bytes,MAX_STUDIO_SESSION_BYTES)
        _integer(self.store_bytes,'studio retained bytes',self.session_bytes,MAX_STUDIO_STORE_BYTES)
        _integer(self.sessions,'studio session count',1,8)
        _integer(self.idle_seconds,'studio idle expiration',1,3600)


@dataclass(frozen=True, slots=True)
class StudioSnapshot:
    bundle: VerifiedInstrumentBundle
    archive: bytes
    revision: int

    @property
    def archive_sha256(self) -> str:
        return self.bundle.archive_sha256

    @property
    def bytes_retained(self) -> int:
        # Count serialized archive, decoded PCM, and a conservative
        # metadata allowance. The global operation admission lock keeps
        # transient rendering and ZIP memory outside retained-session sums.
        return len(self.archive) + sum(a.spec.byte_count for a in self.bundle.project.bank.assets) + 2 * len(self.bundle.project.encode())


@dataclass(frozen=True, slots=True)
class _Entry:
    snapshot: StudioSnapshot
    touched: float
    size: int


class InstrumentStudioStore:
    """Thread-safe capability store. No automatic eviction of live sessions."""
    def __init__(self, limits: StudioLimits = StudioLimits(), *, clock: Callable[[],float] = time.monotonic):
        if type(limits) is not StudioLimits or not callable(clock):
            raise SequenceError('expected studio limits and monotonic clock')
        self.limits=limits;self._clock=clock
        self._entries:dict[str,_Entry]={};self._bytes=0;self._lock=threading.RLock()

    def _expire(self,now:float)->None:
        expired=[token for token,e in self._entries.items() if now-e.touched>=self.limits.idle_seconds]
        for token in expired:
            self._bytes-=self._entries.pop(token).size

    def _get(self,token:str)->_Entry:
        if type(token) is not str or TOKEN.fullmatch(token) is None or token not in self._entries:
            raise SessionNotFound('instrument session missing or expired')
        return self._entries[token]

    @property
    def usage(self)->tuple[int,int]:
        with self._lock:
            self._expire(self._clock())
            return len(self._entries),self._bytes

    def create(self,archive:bytes,*,expected_sha256:str|None=None)->tuple[str,StudioSnapshot]:
        if type(archive) is not bytes or not 1<=len(archive)<=self.limits.upload_bytes:
            raise SessionCapacity('instrument archive exceeds studio upload cap')
        # Quick admission before expensive ZIP decoding; repeat inside the
        # publication lock to avoid races with another session creator.
        with self._lock:
            self._expire(self._clock())
            if len(self._entries)>=self.limits.sessions:
                raise SessionCapacity('instrument session count limit reached')
        bundle=verify_instrument_bundle(archive,expected_sha256=expected_sha256)
        snapshot=StudioSnapshot(bundle,archive,0);size=snapshot.bytes_retained
        if size>self.limits.session_bytes: raise SessionCapacity('decoded session exceeds retained-byte cap')
        with self._lock:
            now=self._clock();self._expire(now)
            if len(self._entries)>=self.limits.sessions or self._bytes+size>self.limits.store_bytes:
                raise SessionCapacity('instrument session store full')
            token=secrets.token_hex(32)
            while token in self._entries: token=secrets.token_hex(32)
            self._entries[token]=_Entry(snapshot,now,size);self._bytes+=size
        return token,snapshot

    def get(self,token:str,*,expected_sha256:str|None=None,touch:bool=True)->StudioSnapshot:
        if expected_sha256 is not None: _sha(expected_sha256)
        if type(touch) is not bool: raise SequenceError('invalid session touch policy')
        with self._lock:
            now=self._clock();self._expire(now);entry=self._get(token)
            if expected_sha256 is not None and entry.snapshot.archive_sha256!=expected_sha256:
                raise SessionConflict('instrument session revision changed')
            if touch: self._entries[token]=replace(entry,touched=now)
            return entry.snapshot

    def replace_project(self,token:str,project:InstrumentProject,*,expected_sha256:str)->StudioSnapshot:
        if type(project) is not InstrumentProject: raise SequenceError('expected instrument project')
        current=self.get(token,expected_sha256=expected_sha256)
        if project.bank.assets!=current.bundle.project.bank.assets:
            raise SequenceError('studio metadata edits cannot replace source identities')
        if project==current.bundle.project:
            return self.get(token,expected_sha256=expected_sha256)
        archive=create_instrument_bundle(project,current.bundle.sources)
        if len(archive)>self.limits.upload_bytes: raise SessionCapacity('edited archive exceeds studio byte cap')
        # The exact new bytes are checked before the store changes. A fresh
        # verify gives a detached immutable snapshot and checksum receipt.
        bundle=verify_instrument_bundle(archive);new=StudioSnapshot(bundle,archive,current.revision+1)
        size=new.bytes_retained
        with self._lock:
            now=self._clock();self._expire(now);entry=self._get(token)
            if entry.snapshot.archive_sha256!=expected_sha256 or entry.snapshot.revision!=current.revision:
                raise SessionConflict('instrument session revision changed during edit')
            total=self._bytes-entry.size+size
            if size>self.limits.session_bytes or total>self.limits.store_bytes:
                raise SessionCapacity('edited session exceeds retained-byte cap')
            self._entries[token]=_Entry(new,now,size);self._bytes=total
        return new

    def delete(self,token:str,*,expected_sha256:str|None=None)->None:
        if expected_sha256 is not None: _sha(expected_sha256)
        with self._lock:
            self._expire(self._clock());entry=self._get(token)
            if expected_sha256 is not None and entry.snapshot.archive_sha256!=expected_sha256:
                raise SessionConflict('instrument session revision changed before deletion')
            self._bytes-=self._entries.pop(token).size

    def clear(self)->None:
        with self._lock:
            self._entries.clear();self._bytes=0
