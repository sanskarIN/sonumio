from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
import zipfile

import numpy as np
import pytest

from sonumio.audio_core.contracts import make_buffer
from sonumio.audio_core.errors import AudioFormatError, AudioIntegrityError, AudioLimitError
from sonumio.audio_core.sample_project_history import (
    ProjectHistory, Revision, checkout_revision, commit_revision, init_history, redo_revision,
    revert_revision, revision_id, undo_revision,
)
from sonumio.audio_core.sample_project_history_io import (
    create_history_archive, publish_history_archive, read_history_archive, verify_history_archive,
)
from sonumio.audio_core.sample_project_cli import main
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_bundle import _member, create_bundle, verify_bundle, read_bundle
from sonumio.audio_core.sample_sequence_project import SourceIdentity
from test_audio_core_sample_sequence_project import project_fixture


def fixture():
    project, sources = project_fixture()
    bundle = verify_bundle(create_bundle(project, sources))
    history = init_history(bundle, "first revision")
    edited = verify_bundle(create_bundle(replace(project, gain=.5), sources))
    updated = commit_revision(history, edited, "reduce gain", expected_head=history.head)
    return history, updated, bundle, edited


def rewrite(data, update):
    with zipfile.ZipFile(BytesIO(data)) as reader:
        members = [(item.filename, reader.read(item)) for item in reader.infolist()]
    output = BytesIO()
    with zipfile.ZipFile(output, "w") as writer:
        for path, payload in update(members):
            writer.writestr(_member(path), payload)
    return output.getvalue()


def mutate_index(data, update):
    def change(members):
        for path, payload in members:
            if path == "history.json":
                raw = json.loads(payload)
                update(raw)
                payload = json.dumps(raw, sort_keys=True, separators=(",", ":")).encode("ascii")
            yield path, payload
    return rewrite(data, change)


def test_content_addressed_graph_and_deduplication():
    root, history, bundle, edited = fixture()
    assert len(history.revisions) == 2 and len(root.revisions) == 1
    assert history.revision().parent == root.head
    assert history.revision().id == revision_id(root.head, history.revision().manifest_sha256, "reduce gain")
    assert history.bundle().archive_sha256 == edited.archive_sha256
    assert history.bundle(root.head).archive_sha256 == bundle.archive_sha256
    assert len(history.assets) == 2
    summary = history.summary(include_revisions=True)
    assert summary["unique_pcm_bytes"] == 24
    assert summary["referenced_pcm_bytes"] == 48
    assert summary["deduplicated_pcm_bytes"] == 24
    assert summary["head_ancestry"] == [root.head, history.head]
    assert len(summary["revisions"]) == 2
    with pytest.raises(TypeError):
        history.assets["bad"] = bundle.sources["one"]
    data = create_history_archive(history)
    assert create_history_archive(history) == data
    verified = verify_history_archive(data, expected_sha256=sha256(data).hexdigest())
    assert verified.history.head == history.head
    assert verified.history.revisions == history.revisions
    assert verified.summary()["all_unique_pcm_assets_verified"]
    with zipfile.ZipFile(BytesIO(data)) as archive:
        assert len(archive.namelist()) == 5  # index, two manifests, two unique assets


def test_branch_undo_redo_checkout_revert_and_stale_guard():
    root, history, bundle, edited = fixture()
    undone = undo_revision(history, expected_head=history.head)
    assert undone.head == root.head and len(undone.revisions) == 2
    assert redo_revision(undone).head == history.head
    assert commit_revision(undone, edited, "reduce gain").head == history.head  # idempotent
    branch = verify_bundle(create_bundle(replace(bundle.project, gain=.25), bundle.sources))
    branched = commit_revision(undone, branch, "alternate")
    assert len(branched.revisions) == 3
    assert set(branched.summary()["tips"]) == {history.head, branched.head}
    fork = undo_revision(branched)
    with pytest.raises(SequenceError, match="multiple redo"):
        redo_revision(fork)
    assert redo_revision(fork, history.head).head == history.head
    assert redo_revision(fork, branched.head).head == branched.head
    with pytest.raises(SequenceError, match="direct child"):
        redo_revision(fork, root.head)
    with pytest.raises(AudioIntegrityError, match="head differs"):
        checkout_revision(branched, root.head, expected_head=history.head)
    reverted = revert_revision(branched, root.head, "restore original")
    assert len(reverted.revisions) == 4 and reverted.revision().parent == branched.head
    assert reverted.bundle().archive_sha256 == bundle.archive_sha256
    assert len(reverted.assets) == 2
    with pytest.raises(SequenceError, match="no child"):
        redo_revision(reverted)
    with pytest.raises(SequenceError, match="root"):
        undo_revision(fork)
    with pytest.raises(SequenceError, match="would not change"):
        commit_revision(history, edited, "no change")


def test_source_rename_deduplicates_and_replacement_adds_asset():
    root, _, bundle, _ = fixture()
    renamed = replace(bundle.project, sources=(replace(bundle.project.sources[0], name="rename"), bundle.project.sources[1]),
                      tracks=(replace(bundle.project.tracks[0], source="rename"), bundle.project.tracks[1]))
    new_sources = {"rename": bundle.sources["one"], "two": bundle.sources["two"]}
    renamed_bundle = verify_bundle(create_bundle(renamed, new_sources))
    history = commit_revision(root, renamed_bundle, "rename")
    assert len(history.assets) == 2
    new_audio = make_buffer(np.array([.1,.2,.3], dtype=np.float32), 8000)
    replaced = replace(renamed, sources=(SourceIdentity.from_audio("rename", new_audio), renamed.sources[1]))
    changed = commit_revision(history, verify_bundle(create_bundle(replaced, {**new_sources, "rename":new_audio})), "replace")
    assert len(changed.assets) == 3
    loaded = verify_history_archive(create_history_archive(changed)).history
    np.testing.assert_array_equal(loaded.sources()["rename"].samples, new_audio.samples)
    np.testing.assert_array_equal(loaded.sources(root.head)["one"].samples, bundle.sources["one"].samples)
    assert loaded.bundle(history.head).archive_sha256 == renamed_bundle.archive_sha256


def test_graph_validation_and_asset_registry():
    root, history, _, _ = fixture()
    with pytest.raises(SequenceError, match="topologically"):
        ProjectHistory(history.revisions[::-1], history.assets, history.head)
    with pytest.raises(SequenceError, match="duplicate"):
        ProjectHistory((*history.revisions, history.revisions[1]), history.assets, history.head)
    with pytest.raises(SequenceError, match="head"):
        ProjectHistory(history.revisions, history.assets, "0"*64)
    with pytest.raises(SequenceError, match="exactly match"):
        ProjectHistory(history.revisions, {}, history.head)
    digest = next(iter(history.assets))
    with pytest.raises(AudioIntegrityError, match="identity mismatch"):
        ProjectHistory(history.revisions, {**history.assets, digest:make_buffer(np.ones(3,dtype=np.float32),8000)}, history.head)
    with pytest.raises(AudioIntegrityError, match="identifier"):
        replace(history.revisions[1], note="forged")
    with pytest.raises(SequenceError, match="note"):
        Revision.create(root.revision().project, None, "line\nbreak")


@pytest.mark.parametrize("mutate", [lambda obj: obj.update(format="bad"), lambda obj: obj.update(head="0"*64),
    lambda obj: obj["revisions"][1].update(parent="0"*64), lambda obj: obj["revisions"][0].update(note="forged"),
    lambda obj: obj["revisions"][0].update(path="../bad"), lambda obj: obj["revisions"][0].update(manifest_sha256="0"*64),
    lambda obj: obj["revisions"][1].update(id=obj["revisions"][0]["id"])])
def test_index_tampering_rejected(mutate):
    _, history, _, _ = fixture()
    data = create_history_archive(history)
    with pytest.raises((SequenceError, AudioFormatError, AudioIntegrityError)):
        verify_history_archive(mutate_index(data, mutate))


def test_archive_payload_tampering_and_unknown_files():
    _, history, _, _ = fixture()
    data = create_history_archive(history)
    with pytest.raises(AudioIntegrityError, match="archive digest"):
        verify_history_archive(data, expected_sha256="0"*64)
    with pytest.raises(AudioFormatError):
        verify_history_archive(data + b"trailing")
    with pytest.raises(AudioFormatError, match="unknown"):
        verify_history_archive(rewrite(data, lambda members: members + [("../bad", b"x")]))
    with pytest.raises(AudioIntegrityError, match="PCM digest"):
        verify_history_archive(rewrite(data, lambda members: [(n,p[:-1]+bytes([p[-1]^1]) if n.startswith("pcm/") else p) for n,p in members]))
    with pytest.raises(AudioIntegrityError, match="manifest digest"):
        verify_history_archive(rewrite(data, lambda members: [(n,p+b" " if n.startswith("manifests/") else p) for n,p in members]))


def test_history_budget_before_publication(monkeypatch):
    root, history, _, edited = fixture()
    from sonumio.audio_core import sample_project_history as module
    monkeypatch.setattr(module, "MAX_REVISIONS", 1)
    with pytest.raises(SequenceError, match="bounded revision"):
        commit_revision(root, edited, "next")
    monkeypatch.setattr(module, "MAX_REVISIONS", 128)
    monkeypatch.setattr(module, "MAX_HISTORY_PCM_BYTES", 20)
    with pytest.raises(AudioLimitError, match="deduplicated"):
        ProjectHistory(history.revisions, history.assets, history.head)


def test_atomic_publication(tmp_path):
    _, history, _, _ = fixture()
    path = tmp_path / "history.zip"
    with pytest.raises(AudioIntegrityError):
        publish_history_archive(path, history, expected_sha256="0"*64)
    assert not path.exists()
    checked = publish_history_archive(path, history)
    assert read_history_archive(path).archive_sha256 == checked.archive_sha256
    with pytest.raises(FileExistsError):
        publish_history_archive(path, history)
    assert not list(tmp_path.glob(".sonumio-project-*"))


def test_cli_history_workflow(tmp_path, capsys):
    root, history, bundle, edited = fixture()
    a,b = tmp_path/"a.zip", tmp_path/"b.zip"
    a.write_bytes(create_bundle(bundle.project,bundle.sources))
    b.write_bytes(create_bundle(edited.project,edited.sources))
    h1,h2,h3,out = [tmp_path/name for name in ("h1.zip","h2.zip","h3.zip","out.zip")]
    assert main(["history-init",str(a),"--note","first revision","--output",str(h1)]) == 0
    assert json.loads(capsys.readouterr().out)["head"] == root.head
    assert main(["history-commit",str(h1),str(b),"--note","reduce gain","--expected-head","0"*64,"--output",str(h2)]) == 2
    assert not h2.exists()
    capsys.readouterr()
    assert main(["history-commit",str(h1),str(b),"--note","reduce gain","--expected-head",root.head,"--output",str(h2)]) == 0
    assert json.loads(capsys.readouterr().out)["head"] == history.head
    assert main(["history-log",str(h2)]) == 0
    assert len(json.loads(capsys.readouterr().out)["revisions"]) == 2
    assert main(["history-switch",str(h2),"--undo","--output",str(h3)]) == 0
    assert json.loads(capsys.readouterr().out)["head"] == root.head
    assert main(["history-export",str(h3),"--output",str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["revision"] == root.head
    assert read_bundle(out).archive_sha256 == bundle.archive_sha256
    assert main(["history-switch",str(h2),"--undo","--output",str(h2),"--overwrite"]) == 2
    assert "alias" in capsys.readouterr().err
