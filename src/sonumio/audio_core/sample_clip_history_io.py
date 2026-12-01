"""Canonical ZIP archive for clip revision graphs and deduplicated PCM."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import zipfile

from .errors import AudioFormatError, AudioIntegrityError, AudioLimitError
from .sample_asset_identity import _decode, _json, _sha, pcm_bytes
from .sample_archive_transport import (
    _atomic_publish,_checked_zip_members,_member,_read_local_bytes,_read_member,_validate_container,
)
from .sample_clip_history import (
    ClipBranch,ClipHistory,ClipRevision,MAX_BRANCHES,MAX_REVISIONS,
    MAX_UNIQUE_ASSETS,MAX_HISTORY_PCM,MAX_HISTORY_MANIFESTS,validate_graph,unique_identities,
)
from .sample_clip_io import encode_session,parse_session,MAX_MANIFEST
from .sample_sequence import SequenceError
from .sample_sequence_io import _array,_object

FORMAT="sonumio-frame-clip-history-archive-v1"
INDEX="clip-history.json"
MAX_INDEX=512*1024
MAX_BYTES=MAX_HISTORY_PCM+MAX_HISTORY_MANIFESTS+MAX_INDEX+256*1024
MAX_MEMBERS=1+MAX_REVISIONS+MAX_UNIQUE_ASSETS


def _manifest_path(index):
    return f"revisions/{index:03d}.json"


def _asset_path(digest):
    _sha(digest)
    return f"pcm/{digest}.f32le"


def _index(history):
    return {"format":FORMAT,"active":history.active,
            "branches":[{"name":b.name,"head":b.head} for b in history.branches],
            "revisions":[{"id":r.id,"parents":r.parents,"note":r.note,
                          "path":_manifest_path(i),
                          "manifest_sha256":sha256(encode_session(r.session)).hexdigest()}
                         for i,r in enumerate(history.revisions)]}


def create_history_archive(history):
    if type(history) is not ClipHistory:
        raise SequenceError("expected clip history")
    history=ClipHistory(history.revisions,history.branches,history.active,history.pcm)
    index=_json(_index(history))
    if len(index)>MAX_INDEX:
        raise AudioLimitError("clip history index exceeds budget")
    output=BytesIO()
    with zipfile.ZipFile(output,"w",allowZip64=False) as archive:
        archive.writestr(_member(INDEX),index)
        for i,revision in enumerate(history.revisions):
            archive.writestr(_member(_manifest_path(i)),encode_session(revision.session))
        for digest,audio in sorted(history.pcm.items()):
            archive.writestr(_member(_asset_path(digest)),pcm_bytes(audio))
    if output.tell()>MAX_BYTES:
        raise AudioLimitError("clip history archive exceeds budget")
    return output.getvalue()


@dataclass(frozen=True, slots=True)
class VerifiedClipHistory:
    history: ClipHistory
    archive_sha256: str
    archive_bytes: int

    def summary(self):
        return {**self.history.summary(),"archive_sha256":self.archive_sha256,
                "archive_bytes":self.archive_bytes,"all_manifests_verified":True}


def _parse_index(payload):
    obj=_object(_decode(payload),{"format","active","branches","revisions"},set(),"clip history index")
    if obj["format"]!=FORMAT:
        raise SequenceError("unsupported clip history format")
    branches=tuple(ClipBranch(**_object(row,{"name","head"},set(),"clip branch"))
                   for row in _array(obj["branches"],MAX_BRANCHES,"clip branches"))
    entries=[]
    for i,row in enumerate(_array(obj["revisions"],MAX_REVISIONS,"clip revisions")):
        row=_object(row,{"id","parents","note","path","manifest_sha256"},set(),"clip revision")
        if row["path"]!=_manifest_path(i):
            raise AudioFormatError("unexpected clip revision manifest path")
        _sha(row["id"]); _sha(row["manifest_sha256"])
        parents=tuple(_array(row["parents"],2,"revision parents"))
        for parent in parents:
            _sha(parent)
        entries.append({**row,"parents":parents})
    if not entries:
        raise SequenceError("clip history requires at least one revision")
    return obj["active"],branches,entries


def verify_history_archive(data,*,expected_sha256=None):
    if type(data) is not bytes or not 1<=len(data)<=MAX_BYTES:
        raise AudioLimitError("invalid clip history archive size")
    digest=sha256(data).hexdigest()
    if expected_sha256 is not None:
        _sha(expected_sha256)
        if expected_sha256!=digest:
            raise AudioIntegrityError("clip history archive digest mismatch")
    try:
        with zipfile.ZipFile(BytesIO(data),"r",allowZip64=False) as archive:
            members=_checked_zip_members(archive,kind="clip history",index_name=INDEX,
                min_members=2,max_members=MAX_MEMBERS,max_index_bytes=MAX_INDEX,
                max_payload_bytes=MAX_BYTES,max_member_bytes=MAX_HISTORY_PCM)
            _validate_container(data,archive)
            index=_read_member(archive,members[INDEX],members[INDEX].file_size)
            active,branches,entries=_parse_index(index)
            sizes=[]
            for row in entries:
                member=members.get(row["path"])
                if member is None:
                    raise AudioFormatError("missing clip history manifest")
                if member.file_size>MAX_MANIFEST:
                    raise AudioLimitError("clip history manifest exceeds budget")
                sizes.append(member.file_size)
            if sum(sizes)>MAX_HISTORY_MANIFESTS:
                raise AudioLimitError("clip history manifests exceed aggregate budget")
            revisions=[]
            for row,size in zip(entries,sizes):
                raw=_read_member(archive,members[row["path"]],size)
                if sha256(raw).hexdigest()!=row["manifest_sha256"]:
                    raise AudioIntegrityError("clip history manifest digest mismatch")
                session=parse_session(raw)
                if encode_session(session)!=raw:
                    raise AudioFormatError("noncanonical clip history manifest")
                revisions.append(ClipRevision(row["id"],session,row["parents"],row["note"]))
            revisions=tuple(revisions)
            validate_graph(revisions,branches,active)
            identities=unique_identities(revisions)
            paths={d:_asset_path(d) for d in identities}
            if set(members)!={INDEX,*(r["path"] for r in entries),*paths.values()}:
                raise AudioFormatError("missing or unknown clip history member")
            for d,identity in identities.items():
                if members[paths[d]].file_size!=identity.spec.byte_count:
                    raise AudioIntegrityError("clip history source geometry mismatch")
            pcm={d:identity.decode(_read_member(archive,members[paths[d]],identity.spec.byte_count))
                 for d,identity in identities.items()}
    except (zipfile.BadZipFile,zipfile.LargeZipFile,EOFError,NotImplementedError,RuntimeError) as exc:
        raise AudioFormatError("invalid clip history archive") from exc
    history=ClipHistory(revisions,branches,active,pcm)
    if _json(_index(history))!=index:
        raise AudioFormatError("noncanonical clip history index")
    return VerifiedClipHistory(history,digest,len(data))


def read_history_archive(path,*,expected_sha256=None):
    return verify_history_archive(_read_local_bytes(path,MAX_BYTES),expected_sha256=expected_sha256)


def publish_history_archive(path,history,*,overwrite=False,expected_sha256=None):
    data=create_history_archive(history)
    result=verify_history_archive(data,expected_sha256=expected_sha256)
    _atomic_publish(Path(path),data,suffix=".zip",overwrite=overwrite)
    return result
