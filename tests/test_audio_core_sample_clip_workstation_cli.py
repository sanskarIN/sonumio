from dataclasses import asdict
from hashlib import sha256
import json

import numpy as np

from sonumio.audio_core.contracts import make_buffer
from sonumio.audio_core.sample_asset_identity import SourceIdentity
from sonumio.audio_core.sample_clip_cli import main
from sonumio.audio_core.sample_clip_io import publish_clip_bundle,read_clip_bundle
from sonumio.audio_core.sample_clip_model import AudioClip,ClipRegion,ClipSession,ClipTrack
from sonumio.audio_core.sample_clip_delivery import DeliveryPlan
from sonumio.audio_core.sample_clip_batch import BatchPlan,DeliveryJob
from sonumio.audio_core.sample_clip_history_io import read_history_archive


def fixture(tmp_path):
    audio=make_buffer(np.linspace(-.4,.4,80,dtype=np.float32)[None,:],8000)
    session=ClipSession(8000,100,1,(SourceIdentity.from_audio("src",audio),),
        (ClipTrack("a"),ClipTrack("b")),
        (AudioClip("clip","a","src",10,10,60),))
    path=tmp_path/"session.zip"
    bundle=publish_clip_bundle(path,session,{"src":audio})
    return path,bundle


def run(capsys,*args,code=0):
    assert main([str(x) for x in args])==code
    out=capsys.readouterr()
    return json.loads(out.out) if code==0 else out.err


def test_asset_compact_and_usage(tmp_path,capsys):
    path,bundle=fixture(tmp_path)
    report=run(capsys,"asset-usage",path)
    assert report["assets"][0]["used_frames"]==50
    output=tmp_path/"compact.zip"
    result=run(capsys,"asset-compact",path,"--expected-sha256",bundle.archive_sha256,
               "--output",output)
    compact=read_clip_bundle(output)
    assert compact.session.assets[0].frames==50
    assert result["archive_sha256"]==compact.archive_sha256
    np.testing.assert_array_equal(bundle.prepare().render().audio.samples,
                                  compact.prepare().render().audio.samples)


def test_copy_clear_paste_workflow(tmp_path,capsys):
    path,bundle=fixture(tmp_path)
    clipboard=tmp_path/"clipboard.zip"
    result=run(capsys,"copy-region",path,"--expected-sha256",bundle.archive_sha256,
        "--start",20,"--stop",40,"--track","a","--output",clipboard)
    cleared=tmp_path/"cleared.zip"
    result2=run(capsys,"clear-region",path,"--expected-sha256",bundle.archive_sha256,
        "--start",20,"--stop",40,"--track","a","--output",cleared)
    final=tmp_path/"restored.zip"
    run(capsys,"paste-region",cleared,clipboard,20,"--clipboard-sha256",result["output_sha256"],
        "--expected-sha256",result2["archive_sha256"],"--output",final)
    np.testing.assert_array_equal(read_clip_bundle(final).prepare().render().audio.samples,
                                  bundle.prepare().render().audio.samples)


def test_delivery_replay_and_extract(tmp_path,capsys):
    path,bundle=fixture(tmp_path)
    delivery=tmp_path/"delivery.zip"
    result=run(capsys,"deliver",path,"--expected-sha256",bundle.archive_sha256,"--encoding","wav",
               "--bits",16,"--track","a","--output",delivery)
    check=run(capsys,"delivery-verify",delivery,"--replay",path,"--replay-sha256",bundle.archive_sha256)
    assert check["replay_verified"]
    out=tmp_path/"stem.wav"
    record=run(capsys,"delivery-extract",delivery,"--expected-sha256",result["archive_sha256"],
               "--select-track","a","--output",out)
    assert sha256(out.read_bytes()).hexdigest()==record["sha256"]


def test_batch_and_selection(tmp_path,capsys):
    path,bundle=fixture(tmp_path)
    plan=BatchPlan(bundle.archive_sha256,(DeliveryJob("one",DeliveryPlan(bundle.archive_sha256,ClipRegion(0,50))),))
    plan_path=tmp_path/"batch.json"
    plan_path.write_text(json.dumps(asdict(plan)))
    report=run(capsys,"batch-estimate",path,plan_path,"--expected-sha256",bundle.archive_sha256)
    assert report["work_units"]>0
    batch=tmp_path/"batch.zip"
    result=run(capsys,"batch-render",path,plan_path,"--expected-sha256",bundle.archive_sha256,"--output",batch)
    selected=tmp_path/"one.zip"
    run(capsys,"batch-select",batch,"one","--expected-sha256",result["archive_sha256"],"--output",selected)
    assert run(capsys,"delivery-verify",selected)["frames"]==50


def test_history_commands(tmp_path,capsys):
    path,bundle=fixture(tmp_path)
    root=tmp_path/"root.zip"
    initial=run(capsys,"history-init",path,"--expected-sha256",bundle.archive_sha256,"--output",root)
    branch=tmp_path/"branch.zip"
    branched=run(capsys,"history-branch",root,"experiment","--checkout","--expected-sha256",initial["archive_sha256"],
                 "--expected-head",initial["head"],"--output",branch)
    assert branched["active"]=="experiment"
    history=read_history_archive(branch).history
    assert history.head==initial["head"]
    exported=tmp_path/"exported.zip"
    run(capsys,"history-export",branch,"--expected-sha256",branched["archive_sha256"],"--output",exported)
    assert read_clip_bundle(exported).session==bundle.session


def test_compare_and_null_cli(tmp_path,capsys):
    path,bundle=fixture(tmp_path)
    args=(path,path,"--expected-sha256",bundle.archive_sha256,"--after-sha256",bundle.archive_sha256,
          "--before-start",10,"--before-stop",60,"--after-start",10,"--after-stop",60)
    comparison=run(capsys,"compare",*args)
    assert comparison["master"]["samples_equal"]
    target=tmp_path/"null.f32le"
    run(capsys,"null",*args,"--output",target)
    np.testing.assert_array_equal(np.frombuffer(target.read_bytes(),dtype="<f4"),0)


def test_reject_output_alias(tmp_path,capsys):
    path,bundle=fixture(tmp_path)
    error=run(capsys,"asset-compact",path,"--expected-sha256",bundle.archive_sha256,"--output",path,code=2)
    assert "differ" in error
    assert read_clip_bundle(path).archive_sha256==bundle.archive_sha256
