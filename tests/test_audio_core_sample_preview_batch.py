from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
import zipfile

import pytest

from sonumio.audio_core.errors import AudioContractError, AudioFormatError, AudioIntegrityError, AudioLimitError
from sonumio.audio_core.sample_preview_batch import (
    BatchPlan, PreviewJob, create_batch_archive, encode_batch_plan, estimate_batch, parse_batch_plan,
    publish_batch_archive, read_batch_archive, select_batch_job, verify_batch_archive,
)
from sonumio.audio_core.sample_preview_export import ExportSettings, create_preview_archive, verify_preview_archive
from sonumio.audio_core.sample_project_cli import main
from sonumio.audio_core.sample_project_edit import project_digest
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_bundle import _member, create_bundle, verify_bundle
from sonumio.audio_core.sample_sequence_preview import FrameRegion, GainCurve, GainPoint, PreviewOptions, TrackControl
from test_audio_core_sample_sequence_project import project_fixture


def fixture():
    project, sources = project_fixture()
    bundle = verify_bundle(create_bundle(project, sources))
    jobs = (PreviewJob("intro", PreviewOptions(FrameRegion(0, 10), retain_stems=True), ExportSettings(bits=16)),
            PreviewJob("second", PreviewOptions(FrameRegion(3998, 4006), (TrackControl("second", solo=True),)),
                       ExportSettings(bits=24, dither_seed=15)))
    return bundle, BatchPlan(bundle.archive_sha256, project_digest(project), jobs)


def rewrite(data, update):
    with zipfile.ZipFile(BytesIO(data)) as reader:
        members = [(item.filename, reader.read(item)) for item in reader.infolist()]
    output = BytesIO()
    with zipfile.ZipFile(output, "w") as writer:
        for path, payload in update(members):
            writer.writestr(_member(path), payload)
    return output.getvalue()


def edit_manifest(data, update):
    def change(members):
        for path, payload in members:
            if path == "batch.json":
                raw = json.loads(payload)
                update(raw)
                payload = json.dumps(raw, sort_keys=True, separators=(",", ":")).encode("ascii")
            yield path, payload
    return rewrite(data, change)


def test_batch_roundtrip_estimate_and_replay():
    bundle, plan = fixture()
    assert parse_batch_plan(encode_batch_plan(plan)) == plan
    estimate = estimate_batch(bundle, plan)
    assert estimate.job_count == 2 and estimate.rendered_samples == 38
    assert estimate.full_project_frames == 8000
    data = create_batch_archive(bundle, plan)
    assert create_batch_archive(bundle, plan) == data
    checked = verify_batch_archive(data, expected_sha256=sha256(data).hexdigest())
    assert not checked.replay_verified
    assert checked.manifest.plan == plan
    assert [r.name for r in checked.manifest.records] == ["intro", "second"]
    assert checked.summary()["all_wav_checksums_verified"]
    assert estimate.estimated_archive_bytes >= len(data)
    assert verify_batch_archive(data, replay_bundle=bundle).replay_verified
    for job in plan.jobs:
        selected = select_batch_job(data, job.name)
        assert selected == create_preview_archive(bundle, job.options, job.settings)
        assert verify_preview_archive(selected, replay_bundle=bundle).replay_verified
    with pytest.raises(SequenceError, match="unknown"):
        select_batch_job(data, "missing")


def test_expected_job_digest_and_atomic_failure(tmp_path):
    bundle, plan = fixture()
    target = tmp_path / "batch.zip"
    expected = sha256(create_preview_archive(bundle, plan.jobs[0].options, plan.jobs[0].settings)).hexdigest()
    guarded = replace(plan, jobs=(replace(plan.jobs[0], expected_sha256=expected), plan.jobs[1]))
    assert verify_batch_archive(create_batch_archive(bundle, guarded)).manifest.records[0].sha256 == expected
    wrong = replace(plan, jobs=(plan.jobs[0], replace(plan.jobs[1], expected_sha256="0"*64)))
    with pytest.raises(AudioIntegrityError):
        publish_batch_archive(target, bundle, wrong)
    assert not target.exists() and not list(tmp_path.glob(".sonumio-project-*"))
    loud = replace(plan.jobs[1], options=PreviewOptions(FrameRegion(0,3), (TrackControl("first", gain=2),)))
    with pytest.raises(AudioContractError, match="normalized PCM"):
        publish_batch_archive(target, bundle, replace(plan, jobs=(plan.jobs[0], loud)))
    assert not target.exists()
    result = publish_batch_archive(target, bundle, plan)
    assert read_batch_archive(target, replay_bundle=bundle).replay_verified
    with pytest.raises(FileExistsError):
        publish_batch_archive(target, bundle, plan)
    assert sha256(target.read_bytes()).hexdigest() == result.archive_sha256


@pytest.mark.parametrize("options", [PreviewOptions(FrameRegion(0,8001)),
    PreviewOptions(FrameRegion(0,3), (TrackControl("missing"),)),
    PreviewOptions(FrameRegion(0,3), master_curve=GainCurve((GainPoint(8000,1),)))])
def test_invalid_job_rejected_before_any_render(options, monkeypatch):
    bundle, plan = fixture()
    from sonumio.audio_core import sample_preview_batch as module
    monkeypatch.setattr(module, "create_preview_archive", lambda *a: pytest.fail("rendered before validating all jobs"))
    with pytest.raises(SequenceError):
        create_batch_archive(bundle, replace(plan, jobs=(plan.jobs[0], replace(plan.jobs[1], options=options))))


def test_aggregate_budgets_and_source_identity(monkeypatch):
    bundle, plan = fixture()
    with pytest.raises(AudioIntegrityError, match="source project"):
        estimate_batch(bundle, replace(plan, bundle_sha256="0"*64))
    from sonumio.audio_core import sample_preview_batch as module
    monkeypatch.setattr(module, "MAX_BATCH_RENDER_SAMPLES", 20)
    with pytest.raises(AudioLimitError, match="aggregate output"):
        estimate_batch(bundle, plan)
    monkeypatch.setattr(module, "MAX_BATCH_RENDER_SAMPLES", 16_000_000)
    monkeypatch.setattr(module, "MAX_BATCH_BYTES", 1000)
    with pytest.raises(AudioLimitError, match="aggregate archive"):
        estimate_batch(bundle, plan)


@pytest.mark.parametrize("update", [lambda obj:obj.update(format="bad"), lambda obj:obj.update(bundle_sha256="bad"),
    lambda obj:obj.update(jobs=[]), lambda obj:obj["jobs"][1].update(name="intro"),
    lambda obj:obj["jobs"][0]["settings"].update(bits=12), lambda obj:obj["jobs"][0].update(extra=True)])
def test_strict_batch_plan_schema(update):
    _, plan = fixture()
    obj = json.loads(encode_batch_plan(plan))
    update(obj)
    with pytest.raises((SequenceError, AudioContractError)):
        parse_batch_plan(json.dumps(obj).encode())


@pytest.mark.parametrize("update", [lambda obj:obj.update(format="bad"), lambda obj:obj["records"][0].update(path="../bad"),
    lambda obj:obj["records"][0].update(frames=1), lambda obj:obj["records"][0].update(wav_members=1),
    lambda obj:obj["records"].pop(), lambda obj:obj["records"][0].update(sha256="0"*64)])
def test_batch_manifest_tampering(update):
    bundle, plan = fixture()
    data = create_batch_archive(bundle, plan)
    with pytest.raises((SequenceError, AudioIntegrityError)):
        verify_batch_archive(edit_manifest(data, update))


def test_nested_mismatch_and_unknown_members():
    bundle, plan = fixture()
    data = create_batch_archive(bundle, plan)
    changed = edit_manifest(data, lambda raw:raw["plan"]["jobs"][0]["settings"].update(headroom_db=-6))
    with pytest.raises(AudioIntegrityError, match="recipe"):
        verify_batch_archive(changed)
    with pytest.raises(AudioFormatError, match="unknown"):
        verify_batch_archive(rewrite(data, lambda m:m+[("bad",b"bad")]))
    with pytest.raises(AudioFormatError):
        verify_batch_archive(data + b"trailer")
    with pytest.raises(AudioIntegrityError, match="archive digest"):
        verify_batch_archive(data, expected_sha256="0"*64)
    with pytest.raises(AudioIntegrityError, match="archive digest"):
        verify_batch_archive(rewrite(data, lambda m:[(n,p[:-1]+bytes([p[-1]^1]) if n.endswith("000.zip") else p) for n,p in m]))


def test_batch_cli_estimate_publish_verify_and_select(tmp_path,capsys):
    bundle, plan = fixture()
    project = tmp_path / "project.zip"
    project.write_bytes(create_bundle(bundle.project,bundle.sources))
    recipe = tmp_path / "plan.json"
    recipe.write_bytes(encode_batch_plan(plan))
    batch, selected = tmp_path / "batch.zip", tmp_path / "selected.zip"
    args = ["batch-preview",str(project),str(recipe)]
    assert main(args+["--estimate-only"]) == 0
    assert not json.loads(capsys.readouterr().out)["rendered"]
    assert main(args+["--output",str(batch)]) == 0
    assert json.loads(capsys.readouterr().out)["job_count"] == 2
    assert main(["verify-batch",str(batch),"--project",str(project)]) == 0
    assert json.loads(capsys.readouterr().out)["all_jobs_replay_verified"]
    assert main(["select-batch",str(batch),"--job","second","--output",str(selected)]) == 0
    assert json.loads(capsys.readouterr().out)["job"] == "second"
    assert selected.read_bytes() == select_batch_job(batch.read_bytes(),"second")
