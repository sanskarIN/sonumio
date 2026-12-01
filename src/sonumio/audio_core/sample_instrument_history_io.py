"""Canonical ZIP transport for complete instrument revision graphs.

The archive keeps a separate canonical project manifest for every revision
and stores each distinct PCM identity only once. The shared ZIP gate rejects
unsupported compression, special files, unexpected members and unbounded
payloads; no archive member is extracted to the filesystem.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import zipfile

from .errors import AudioFormatError, AudioIntegrityError, AudioLimitError
from .sample_instrument_history import (InstrumentBranch, InstrumentHistory, InstrumentRevision,
    MAX_HISTORY_ASSETS, MAX_HISTORY_MANIFEST_BYTES, MAX_HISTORY_PCM_BYTES, MAX_INSTRUMENT_BRANCHES,
    MAX_INSTRUMENT_REVISIONS, history_identities, validate_history_graph)
from .sample_instrument_io import MAX_INSTRUMENT_JSON, parse_instrument_project
from .sample_sequence import SequenceError
from .sample_sequence_bundle import (_atomic_publish, _checked_zip_members, _member,
    _read_local_bytes, _read_member, _validate_container)
from .sample_sequence_io import _array, _object
from .sample_sequence_project import _decode, _json, _sha, pcm_bytes

FORMAT = 'sonumio-instrument-history-v1'
INDEX = 'instrument-history.json'
MAX_INDEX_BYTES = 512 * 1024
MAX_HISTORY_BYTES = MAX_HISTORY_PCM_BYTES + MAX_HISTORY_MANIFEST_BYTES + MAX_INDEX_BYTES + 256 * 1024
MAX_MEMBERS = 1 + MAX_INSTRUMENT_REVISIONS + MAX_HISTORY_ASSETS


def _project_path(index: int) -> str:
    return f'revisions/{index:03d}.json'


def _asset_path(digest: str) -> str:
    _sha(digest)
    return f'pcm/{digest}.f32le'


def _index(history: InstrumentHistory) -> dict:
    return {'format': FORMAT, 'active': history.active,
            'branches': [{'name': b.name, 'revision': b.revision} for b in history.branches],
            'revisions': [{'id': r.id, 'parents': r.parents, 'project_sha256': r.project.sha256,
                           'note': r.note, 'path': _project_path(i)} for i, r in enumerate(history.revisions)]}


def create_instrument_history_archive(history: InstrumentHistory) -> bytes:
    if type(history) is not InstrumentHistory:
        raise SequenceError('expected InstrumentHistory')
    history = InstrumentHistory(history.revisions, history.assets, history.branches, history.active)
    index = _json(_index(history))
    if len(index) > MAX_INDEX_BYTES:
        raise AudioLimitError('instrument history index exceeds byte budget')
    stream = BytesIO()
    with zipfile.ZipFile(stream, 'w', compression=zipfile.ZIP_STORED, allowZip64=False) as archive:
        archive.writestr(_member(INDEX), index)
        for i, revision in enumerate(history.revisions):
            archive.writestr(_member(_project_path(i)), revision.project.encode())
        for digest in sorted(history.assets):
            archive.writestr(_member(_asset_path(digest)), pcm_bytes(history.assets[digest]))
    if stream.tell() > MAX_HISTORY_BYTES:
        raise AudioLimitError('instrument history archive exceeds byte budget')
    return stream.getvalue()


@dataclass(frozen=True, slots=True)
class VerifiedInstrumentHistory:
    history: InstrumentHistory
    archive_sha256: str
    archive_bytes: int

    def summary(self, *, include_revisions: bool = False) -> dict:
        return {**self.history.summary(include_revisions=include_revisions),
                'archive_sha256': self.archive_sha256, 'archive_bytes': self.archive_bytes,
                'all_manifests_verified': True, 'all_pcm_verified': True}


def _parse_index(payload: bytes):
    raw = _object(_decode(payload), {'format', 'active', 'branches', 'revisions'}, set(), 'instrument history index')
    if raw['format'] != FORMAT:
        raise SequenceError('unsupported instrument history format')
    branches = tuple(InstrumentBranch(**_object(row, {'name', 'revision'}, set(), 'history branch'))
                     for row in _array(raw['branches'], MAX_INSTRUMENT_BRANCHES, 'history branches'))
    rows = _array(raw['revisions'], MAX_INSTRUMENT_REVISIONS, 'history revisions')
    if not rows:
        raise SequenceError('instrument history requires a root revision')
    entries = []
    for i, row in enumerate(rows):
        entry = _object(row, {'id', 'parents', 'project_sha256', 'note', 'path'}, set(), 'history revision')
        if entry['path'] != _project_path(i):
            raise AudioFormatError('instrument history project path mismatch')
        _sha(entry['id']); _sha(entry['project_sha256'])
        parents = tuple(_array(entry['parents'], 2, 'revision parents'))
        for parent in parents:
            _sha(parent)
        entries.append({**entry, 'parents': parents})
    return raw['active'], branches, entries


def verify_instrument_history_archive(data: bytes, *, expected_sha256: str | None = None) -> VerifiedInstrumentHistory:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_HISTORY_BYTES:
        raise AudioLimitError('instrument history archive exceeds byte budget or is empty')
    archive_digest = sha256(data).hexdigest()
    if expected_sha256 is not None:
        _sha(expected_sha256)
        if archive_digest != expected_sha256:
            raise AudioIntegrityError('instrument history archive digest mismatch')
    try:
        with zipfile.ZipFile(BytesIO(data), 'r', allowZip64=False) as archive:
            members = _checked_zip_members(archive, kind='instrument history', index_name=INDEX,
                min_members=3, max_members=MAX_MEMBERS, max_index_bytes=MAX_INDEX_BYTES,
                max_payload_bytes=MAX_HISTORY_BYTES, max_member_bytes=MAX_HISTORY_PCM_BYTES)
            _validate_container(data, archive)
            index = _read_member(archive, members[INDEX], members[INDEX].file_size)
            active, branches, entries = _parse_index(index)
            sizes = []
            for entry in entries:
                member = members.get(entry['path'])
                if member is None:
                    raise AudioFormatError('missing instrument history project manifest')
                if member.file_size > MAX_INSTRUMENT_JSON:
                    raise AudioLimitError('instrument history project exceeds individual budget')
                sizes.append(member.file_size)
            if sum(sizes) > MAX_HISTORY_MANIFEST_BYTES:
                raise AudioLimitError('instrument history projects exceed aggregate budget')
            revisions = []
            for entry, size in zip(entries, sizes):
                payload = _read_member(archive, members[entry['path']], size)
                if sha256(payload).hexdigest() != entry['project_sha256']:
                    raise AudioIntegrityError('instrument history project digest mismatch')
                project = parse_instrument_project(payload)
                if project.encode() != payload:
                    raise AudioFormatError('noncanonical instrument history project')
                revisions.append(InstrumentRevision(entry['id'], entry['parents'], project, entry['note']))
            revisions = tuple(revisions)
            validate_history_graph(revisions, branches, active)
            identities = history_identities(revisions)
            paths = {digest: _asset_path(digest) for digest in identities}
            if set(members) != {INDEX, *(e['path'] for e in entries), *paths.values()}:
                raise AudioFormatError('instrument history has missing or unknown members')
            for digest, identity in identities.items():
                if members[paths[digest]].file_size != identity.spec.byte_count:
                    raise AudioIntegrityError('instrument history PCM geometry mismatch')
            assets = {}
            for digest, identity in sorted(identities.items()):
                payload = _read_member(archive, members[paths[digest]], identity.spec.byte_count)
                assets[digest] = identity.decode(payload)
                del payload
    except (zipfile.BadZipFile, zipfile.LargeZipFile, NotImplementedError, EOFError, RuntimeError) as exc:
        raise AudioFormatError('invalid instrument history archive') from exc
    history = InstrumentHistory(revisions, assets, branches, active)
    if _json(_index(history)) != index:
        raise AudioFormatError('noncanonical instrument history index')
    return VerifiedInstrumentHistory(history, archive_digest, len(data))


def read_instrument_history(path: str | Path, *, expected_sha256: str | None = None) -> VerifiedInstrumentHistory:
    return verify_instrument_history_archive(_read_local_bytes(path, MAX_HISTORY_BYTES), expected_sha256=expected_sha256)


def publish_instrument_history(path: str | Path, history: InstrumentHistory, *, expected_sha256: str | None = None,
                               overwrite: bool = False) -> VerifiedInstrumentHistory:
    data = create_instrument_history_archive(history)
    result = verify_instrument_history_archive(data, expected_sha256=expected_sha256)
    _atomic_publish(Path(path), data, suffix='.zip', overwrite=overwrite)
    return result
