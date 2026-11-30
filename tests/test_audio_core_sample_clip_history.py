from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import zipfile

import numpy as np
import pytest

from sonumio.audio_core.contracts import make_buffer
from sonumio.audio_core.errors import AudioIntegrityError,AudioFormatError
from sonumio.audio_core.sample_archive_transport import _member
from sonumio.audio_core.sample_asset_identity import SourceIdentity
from sonumio.audio_core.sample_clip_history import (
    checkout_branch,commit_revision,create_branch,delete_branch,init_history,
    merge_branch,prune_history,redo_revision,revert_revision,undo_revision,
)
from sonumio.audio_core.sample_clip_history_io import (
    create_history_archive,publish_history_archive,read_history_archive,verify_history_archive,
)
from sonumio.audio_core.sample_clip_merge import merge_clip_sessions
from sonumio.audio_core.sample_clip_model import AudioClip,ClipSession,ClipTrack
from sonumio.audio_core.sample_sequence import SequenceError


def fixture():
    audio=make_buffer(np.linspace(-.3,.3,40,dtype=np.float32)[None,:],8000)
    session=ClipSession(8000,100,1,(SourceIdentity.from_audio("sample",audio),),
        (ClipTrack("a"),ClipTrack("b")),
        (AudioClip("clip","a","sample",10,0,30),))
    return session,{"sample":audio}


def edit(session,**kwargs):
    return replace(session,clips=(replace(session.clips[0],**kwargs),))


def test_merge_independent_clip_fields():
    base,sources=fixture()
    result=merge_clip_sessions(base,edit(base,gain=.7),edit(base,start=20),
                              sources,sources,sources)
    assert result.clean
    assert result.edit.session.clips[0].gain==.7
    assert result.edit.session.clips[0].start==20


def test_merge_conflicting_same_field():
    base,sources=fixture()
    result=merge_clip_sessions(base,edit(base,gain=.7),edit(base,gain=.9),
                              sources,sources,sources)
    assert not result.clean
    assert result.conflicts[0].path=="clips.clip.gain"


def test_merge_delete_against_edit():
    base,sources=fixture()
    result=merge_clip_sessions(base,replace(base,clips=()),edit(base,start=20),
                              sources,sources,sources)
    assert not result.clean
    assert "removal" in result.conflicts[0].reason


def test_merge_detects_combined_invalid_geometry():
    base,sources=fixture()
    result=merge_clip_sessions(base,replace(base,frames=50),edit(base,start=60),
                              sources,sources,sources)
    assert not result.clean
    assert result.conflicts[0].path=="session"


def test_history_undo_redo_and_deduplication():
    session,sources=fixture()
    root=init_history(session,sources)
    one=commit_revision(root,edit(session,gain=.4),sources,expected_head=root.head,note="gain")
    two=commit_revision(one,edit(session,start=40),sources,expected_head=one.head)
    assert two.summary()["unique_assets"]==1
    assert two.summary()["referenced_pcm_bytes"]==3*sources["sample"].spec.byte_count
    undone=undo_revision(two,expected_head=two.head)
    assert undone.head==one.head
    redone=redo_revision(undone,two.head,expected_head=one.head)
    assert redone.head==two.head
    assert root.revision().session==session


def test_history_stale_and_invalid_undo():
    session,sources=fixture()
    root=init_history(session,sources)
    with pytest.raises(AudioIntegrityError):
        commit_revision(root,session,sources,expected_head="0"*64)
    with pytest.raises(SequenceError,match="root"):
        undo_revision(root,expected_head=root.head)


def diverged():
    session,sources=fixture()
    root=init_history(session,sources)
    history=create_branch(root,"alternate",expected_head=root.head)
    history=commit_revision(history,edit(session,gain=.5),sources,expected_head=history.head)
    history=checkout_branch(history,"alternate",expected_head=history.head)
    history=commit_revision(history,edit(session,start=20),sources,expected_head=history.head)
    history=checkout_branch(history,"main",expected_head=history.head)
    return history,session,sources


def test_branch_merge_two_parents():
    history,session,sources=diverged()
    left,right=history.head,history.branch("alternate").head
    merged=merge_branch(history,"alternate",expected_head=left)
    assert merged.status=="merged"
    assert merged.history.revision().parents==(left,right)
    assert merged.history.revision().session.clips[0].gain==.5
    assert merged.history.revision().session.clips[0].start==20
    assert merged.history.common_bases(left,right)==(history.revisions[0].id,)


def test_fast_forward_and_already_contained():
    session,sources=fixture()
    h=init_history(session,sources)
    h=create_branch(h,"feature",expected_head=h.head,checkout=True)
    h=commit_revision(h,edit(session,gain=.3),sources,expected_head=h.head)
    advanced=h.head
    h=checkout_branch(h,"main",expected_head=h.head)
    h=merge_branch(h,"feature",expected_head=h.head)
    assert h.status=="fast-forward"
    assert h.history.head==advanced
    assert merge_branch(h.history,"feature",expected_head=advanced).status=="already-contained"


def test_conflict_preserves_history():
    session,sources=fixture()
    h=init_history(session,sources)
    h=create_branch(h,"other",expected_head=h.head)
    h=commit_revision(h,edit(session,gain=.3),sources,expected_head=h.head)
    h=checkout_branch(h,"other",expected_head=h.head)
    h=commit_revision(h,edit(session,gain=.7),sources,expected_head=h.head)
    result=merge_branch(h,"main",expected_head=h.head)
    assert result.status=="conflict"
    assert result.history is h


def test_prune_unreachable_and_revert():
    session,sources=fixture()
    h=init_history(session,sources)
    root=h.head
    h=commit_revision(h,edit(session,gain=.3),sources,expected_head=h.head)
    previous=h.head
    h=revert_revision(h,root,expected_head=h.head)
    assert h.revision().session==session
    assert h.revision().parents==(previous,)
    h=undo_revision(h,expected_head=h.head)
    h=prune_history(h,expected_head=h.head)
    assert len(h.revisions)==2


def test_delete_active_branch_rejected():
    history,_,_=diverged()
    with pytest.raises(SequenceError):
        delete_branch(history,"main",expected_head=history.head)


def test_archive_roundtrip_and_publish(tmp_path):
    history,_,_=diverged()
    merged=merge_branch(history,"alternate",expected_head=history.head).history
    data=create_history_archive(merged)
    digest=sha256(data).hexdigest()
    decoded=verify_history_archive(data,expected_sha256=digest)
    assert decoded.history.head==merged.head
    assert create_history_archive(decoded.history)==data
    path=tmp_path/"history.zip"
    published=publish_history_archive(path,merged,expected_sha256=digest)
    assert published.archive_sha256==read_history_archive(path).archive_sha256
    with pytest.raises(AudioIntegrityError):
        publish_history_archive(path,merged,expected_sha256="0"*64,overwrite=True)
    assert path.read_bytes()==data


def test_archive_tampered_asset_rejected():
    history,_,_=diverged()
    original=create_history_archive(history)
    result=BytesIO()
    with zipfile.ZipFile(BytesIO(original)) as reader,zipfile.ZipFile(result,"w") as writer:
        for name in reader.namelist():
            data=reader.read(name)
            if name.startswith("pcm/"):
                data=bytes([data[0]^1])+data[1:]
            writer.writestr(_member(name),data)
    with pytest.raises(AudioIntegrityError):
        verify_history_archive(result.getvalue())


def test_empty_asset_history_roundtrip():
    session=ClipSession(8000,10,1,(),(ClipTrack("a"),),())
    history=init_history(session,{})
    verified=verify_history_archive(create_history_archive(history))
    assert verified.history.head==history.head
    assert not verified.history.pcm
