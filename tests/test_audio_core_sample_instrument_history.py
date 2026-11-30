from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
import zipfile

import numpy as np
import pytest

from sonumio.audio_core.errors import AudioContractError, AudioFormatError, AudioIntegrityError
from sonumio.audio_core.sample_instrument_history import (InstrumentHistory, InstrumentRevision,
    checkout_instrument_branch, commit_instrument_revision, create_instrument_branch,
    delete_instrument_branch, init_instrument_history, merge_instrument_branch,
    prune_instrument_history, redo_instrument_revision, revert_instrument_revision,
    undo_instrument_revision)
from sonumio.audio_core.sample_instrument_history_io import (INDEX, create_instrument_history_archive,
    publish_instrument_history, read_instrument_history, verify_instrument_history_archive)
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_bundle import _member
from sonumio.audio_core.sample_sequence_project import SourceIdentity, _json
from test_audio_core_sample_instrument import audio
from test_audio_core_sample_instrument_merge import setup, modify, change_note


def commit(h,b,note=''):
    return commit_instrument_revision(h,b,expected_head=h.head,note=note)


def checkout(h,name):
    return checkout_instrument_branch(h,name,expected_head=h.head)


def branch(h,name,checkout=False):
    return create_instrument_branch(h,name,expected_head=h.head,checkout=checkout)


def merge(h,name,**options):
    return merge_instrument_branch(h,name,expected_head=h.head,expected_incoming=h.branch(name).revision,**options)


def divergent(conflict=False):
    b=setup();h=init_instrument_history(b);root=h.head
    h=branch(h,'right')
    h=commit(h,change_note(b,key=61),'left edit');left=h.head
    h=checkout(h,'right');h=commit(h,change_note(b,key=62) if conflict else change_note(b,velocity=80),'right edit');right=h.head
    h=checkout(h,'main')
    return h,root,left,right


def test_branch_merge_has_both_parents_and_shared_asset():
    h,root,left,right=divergent()
    assert h.common_bases(left,right)==(root,)
    result=merge(h,'right',note='combine edits')
    assert result.status=='merged'
    new=result.history
    assert new.revision().parents==(left,right)
    assert new.revision().project.score.notes[0].key==61
    assert new.revision().project.score.notes[0].velocity==80
    assert new.ancestors()==frozenset((root,left,right,new.head))
    assert new.summary()['unique_assets']==1
    assert new.summary()['merge_count']==1
    assert new.summary()['deduplicated_pcm_bytes']==3*new.sources()['src'].spec.byte_count
    assert h.head==left
    assert new.branch('right').revision==right
    assert merge(new,'right').status=='already-integrated'


def test_conflicted_merge_does_not_mutate_history():
    h,root,left,right=divergent(True)
    result=merge(h,'right')
    assert result.status=='conflict' and result.history is h
    path=result.merge.conflicts[0].path
    accepted=merge(h,'right',resolutions={path:'right'})
    assert accepted.history.revision().project.score.notes[0].key==62
    assert accepted.history.revision().parents==(left,right)


def test_fast_forward_and_first_parent_undo_redo():
    b=setup();h=init_instrument_history(b);root=h.head
    h=branch(h,'new',True);h=commit(h,change_note(b,key=61));new=h.head
    h=checkout(h,'main');result=merge(h,'new')
    assert result.status=='fast-forward' and result.history.head==new
    h=undo_instrument_revision(result.history,expected_head=new)
    assert h.head==root and h.branch('new').revision==new
    assert redo_instrument_revision(h,expected_head=root).head==new
    with pytest.raises(SequenceError):
        undo_instrument_revision(h,expected_head=root)


def test_multiple_redo_children_require_explicit_selection():
    h,root,left,right=divergent()
    h=undo_instrument_revision(h,expected_head=left)
    with pytest.raises(SequenceError,match='redo requires'):
        redo_instrument_revision(h,expected_head=root)
    assert redo_instrument_revision(h,expected_head=root,child=right).head==right


def test_revert_appends_and_does_not_rewrite_revision():
    h,root,left,right=divergent()
    new=revert_instrument_revision(h,root,expected_head=left,note='revert')
    assert new.revision().parents==(left,)
    assert new.revision().project.sha256==new.revision(root).project.sha256
    assert new.head not in (root,left,right)
    assert len(new.revisions)==len(h.revisions)+1


def test_delete_branch_then_explicit_prune_releases_assets():
    b=setup();h=init_instrument_history(b);root=h.head
    h=branch(h,'alternate',True)
    source=audio(np.ones(16)*.5)
    changed=modify(b,bank=replace(b.project.bank,assets=(SourceIdentity.from_audio('src',source),)),sources={'src':source})
    h=commit(h,changed);tip=h.head;h=checkout(h,'main')
    with pytest.raises(AudioIntegrityError):
        delete_instrument_branch(h,'alternate',expected_head=root,expected_branch_head=root)
    h=delete_instrument_branch(h,'alternate',expected_head=root,expected_branch_head=tip)
    assert h.summary()['unreachable_revisions']==[tip] and len(h.assets)==2
    with pytest.raises(AudioIntegrityError):
        prune_instrument_history(h,expected_head=root,expected_unreachable=())
    result=prune_instrument_history(h,expected_head=root,expected_unreachable=(tip,))
    assert len(result.revisions)==1 and len(result.assets)==1
    assert result.head==root


def test_criss_cross_bases_are_explicit():
    h,root,left,right=divergent()
    # Create merges independently from the same two premerge heads.
    h=branch(h,'left-saved')
    h=merge(h,'right').history;merged_left=h.head
    h=checkout(h,'right');h=merge(h,'left-saved').history;merged_right=h.head
    assert h.common_bases(merged_left,merged_right)==(left,right)
    with pytest.raises(SequenceError,match='multiple maximal'):
        merge(h,'main')
    with pytest.raises(SequenceError,match='not a maximal'):
        merge(h,'main',base=root)
    assert merge(h,'main',base=left).status=='merged'


def test_stale_head_rejected_for_mutating_operations():
    b=setup();h=init_instrument_history(b);root=h.head
    h=commit(h,change_note(b,key=61))
    with pytest.raises(AudioIntegrityError):
        create_instrument_branch(h,'old',expected_head=root)
    with pytest.raises(AudioIntegrityError):
        commit_instrument_revision(h,b,expected_head=root)
    with pytest.raises(AudioIntegrityError):
        undo_instrument_revision(h,expected_head=root)
    with pytest.raises(SequenceError,match='would not change'):
        commit(h,h.bundle())


def test_archive_round_trip_is_exact_and_pcm_is_deduplicated(tmp_path):
    h,_,_,_=divergent();h=merge(h,'right').history
    data=create_instrument_history_archive(h)
    verified=verify_instrument_history_archive(data,expected_sha256=sha256(data).hexdigest())
    assert verified.history.summary(include_revisions=True)==h.summary(include_revisions=True)
    assert create_instrument_history_archive(verified.history)==data
    assert verified.archive_sha256==sha256(data).hexdigest()
    with zipfile.ZipFile(BytesIO(data)) as z:
        assert len([n for n in z.namelist() if n.startswith('pcm/')])==1
    np.testing.assert_array_equal(verified.history.bundle().prepare().render().audio.samples,
                                  h.bundle().prepare().render().audio.samples)
    path=tmp_path/'history.zip';published=publish_instrument_history(path,h)
    assert read_instrument_history(path).archive_sha256==published.archive_sha256
    with pytest.raises(FileExistsError):
        publish_instrument_history(path,h)
    with pytest.raises(AudioIntegrityError):
        publish_instrument_history(path,h,overwrite=True,expected_sha256='0'*64)
    assert path.read_bytes()==data


def tamper(data,change):
    with zipfile.ZipFile(BytesIO(data)) as z:
        members={name:z.read(name) for name in z.namelist()}
    change(members)
    stream=BytesIO()
    with zipfile.ZipFile(stream,'w') as z:
        for name,value in members.items():
            z.writestr(_member(name),value)
    return stream.getvalue()


def index_change(members,change):
    index=json.loads(members[INDEX]);change(index);members[INDEX]=_json(index)


@pytest.mark.parametrize('change',[
    lambda m: m.update({'extra.bin':b'x'}),
    lambda m: m.pop('revisions/000.json'),
    lambda m: m.update({'revisions/000.json':m['revisions/000.json']+b' '}),
    lambda m: index_change(m,lambda x:x.update(active='missing')),
    lambda m: index_change(m,lambda x:x['revisions'][0].update(note='tampered')),
    lambda m: index_change(m,lambda x:x['revisions'][0].update(path='../evil')),
    lambda m: index_change(m,lambda x:x['branches'].append(x['branches'][0])),
    lambda m: index_change(m,lambda x:x['revisions'][1].update(parents=['0'*64])),
    lambda m: m.update({next(k for k in m if k.startswith('pcm/')):b'x'*64}),
])
def test_archive_rejects_tampering(change):
    h,_,_,_=divergent();data=create_instrument_history_archive(h)
    with pytest.raises((SequenceError,AudioContractError)):
        verify_instrument_history_archive(tamper(data,change))


def test_revision_graph_constructor_rejects_unknown_parents_and_duplicate_ids():
    h,root,left,right=divergent()
    invalid=InstrumentRevision.create(h.revision().project,('0'*64,))
    with pytest.raises(SequenceError,match='topologically'):
        InstrumentHistory((*h.revisions,invalid),h.assets,h.branches,h.active)
    with pytest.raises(SequenceError,match='duplicate'):
        InstrumentHistory((*h.revisions,h.revisions[0]),h.assets,h.branches,h.active)
