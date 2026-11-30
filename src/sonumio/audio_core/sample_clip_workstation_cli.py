"""Installed command workflows for the frame-domain clip workstation.

Every mutating command writes a distinct, explicitly selected local output.
Input digests are checked before edits; output digests before publication.
No command implicitly accesses network resources or modifies source PCM.
"""
from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from .errors import AudioIntegrityError
from .sample_archive_transport import _atomic_publish,_read_local_bytes
from .sample_asset_identity import _decode,_sha
from .sample_clip_assets import (
    add_asset,asset_usage,compact_assets,crop_asset,deduplicate_assets,remove_asset,
    rename_asset,replace_asset,
)
from .sample_clip_batch import MAX_BATCH,estimate_batch,parse_batch_plan,publish_batch,read_batch,select_job
from .sample_clip_clipboard import clear_region,copy_region,decode_clipboard,encode_clipboard,paste_region
from .sample_clip_compare import ClipComparisonPlan,TrackPair,compare_audio,render_null
from .sample_clip_delivery import (
    MAX_DELIVERY_BYTES,DeliveryPlan,DeliverySettings,extract_delivery,publish_delivery,read_delivery,
)
from .sample_clip_history import (
    checkout_branch,commit_revision,create_branch,delete_branch,init_history,
    merge_branch,prune_history,redo_revision,revert_revision,undo_revision,
)
from .sample_clip_history_io import publish_history_archive,read_history_archive
from .sample_clip_inspection import inspect_timeline,inspect_waveforms
from .sample_clip_io import MAX_BUNDLE,read_clip_bundle,publish_clip_bundle
from .sample_clip_model import ClipRegion
from .sample_clip_quality import MAX_POLICY_BYTES,inspect_clip_quality,parse_quality_policy
from .sample_clip_render import ClipRenderOptions
from .sample_sequence import SequenceError,_label
from .sample_sequence_io import _array,_object
from .waveio import read_wav_file

MAX_PLAN_BYTES=512*1024


def _different(output,*inputs):
    output=Path(output)
    for value in inputs:
        if value is None:
            continue
        source=Path(value)
        if output.resolve()==source.resolve() or (output.exists() and source.exists() and output.samefile(source)):
            raise SequenceError("output must differ from every input")


def _bundle(args):
    return read_clip_bundle(args.bundle,expected_sha256=args.expected_sha256)


def _publish(args,data,suffix,extra=None):
    digest=sha256(data).hexdigest()
    if args.expected_output_sha256 is not None:
        _sha(args.expected_output_sha256)
        if digest!=args.expected_output_sha256:
            raise AudioIntegrityError("output digest mismatch")
    _atomic_publish(args.output,data,suffix=suffix,overwrite=args.overwrite)
    return {"output":str(args.output),"output_sha256":digest,"bytes_written":len(data),**(extra or {})}


def _region(args,session):
    if (args.start is None)!=(args.stop is None):
        raise SequenceError("specify both region endpoints")
    return session.region if args.start is None else ClipRegion(args.start,args.stop)


def _mapping(values):
    result={}
    for row in values:
        source,separator,destination=row.partition("=")
        if not separator:
            raise SequenceError("track mapping requires SOURCE=DESTINATION")
        _label(source,"source track");_label(destination,"destination track")
        if source in result:
            raise SequenceError("duplicate source track mapping")
        result[source]=destination
    return result or None


def _asset_usage(args):
    checked=_bundle(args)
    return asset_usage(checked.session,checked.sources)


def _asset_edit(args):
    checked=_bundle(args)
    _different(args.output,args.bundle,getattr(args,"wav",None))
    session,sources=checked.session,checked.sources
    extra={}
    op=args.command
    if op=="asset-add":
        edited=add_asset(session,sources,args.name,read_wav_file(args.wav))
    elif op=="asset-rename":
        edited=rename_asset(session,sources,args.name,args.destination,expected_sha256=args.asset_sha256)
    elif op=="asset-remove":
        edited=remove_asset(session,sources,args.name,expected_sha256=args.asset_sha256,
                            remove_clips=args.remove_clips)
    elif op=="asset-crop":
        edited=crop_asset(session,sources,args.name,args.crop_start,args.crop_stop,
                          expected_sha256=args.asset_sha256)
    elif op=="asset-replace":
        edited=replace_asset(session,sources,args.name,read_wav_file(args.wav),
            expected_sha256=args.asset_sha256,accept_changed_pcm=args.accept_changed_pcm)
    elif op=="asset-compact":
        edited=compact_assets(session,sources,padding_frames=args.padding_frames,remove_unused=args.remove_unused)
    elif op=="asset-deduplicate":
        result=deduplicate_assets(session,sources)
        edited=result.edit
        extra["aliases"]=dict(result.aliases)
    else:
        raise SequenceError("unknown asset command")
    result=publish_clip_bundle(args.output,edited.session,edited.sources,overwrite=args.overwrite,
                               expected_sha256=args.expected_output_sha256)
    return {**result.summary(),"output":str(args.output),**extra}


def _copy(args):
    checked=_bundle(args)
    _different(args.output,args.bundle)
    clipboard=copy_region(checked.session,checked.sources,_region(args,checked.session),
                          tracks=tuple(args.track) or None)
    return _publish(args,encode_clipboard(clipboard),".zip",{"clips":len(clipboard.session.clips)})


def _clear(args):
    checked=_bundle(args)
    _different(args.output,args.bundle)
    session=clear_region(checked.session,_region(args,checked.session),tracks=tuple(args.track) or None)
    return publish_clip_bundle(args.output,session,checked.sources,
        overwrite=args.overwrite,expected_sha256=args.expected_output_sha256).summary()


def _paste(args):
    checked=_bundle(args)
    _different(args.output,args.bundle,args.clipboard)
    raw=_read_local_bytes(args.clipboard,MAX_BUNDLE)
    clipboard=decode_clipboard(raw,expected_sha256=args.clipboard_sha256)
    pasted=paste_region(checked.session,checked.sources,clipboard,args.frame,
                        track_map=_mapping(args.map),replace_region=args.replace_region)
    result=publish_clip_bundle(args.output,pasted.edit.session,pasted.edit.sources,
        overwrite=args.overwrite,expected_sha256=args.expected_output_sha256)
    return {**result.summary(),"asset_map":dict(pasted.asset_map),"clip_map":dict(pasted.clip_map)}


def _timeline(args):
    checked=_bundle(args)
    return {**inspect_timeline(checked.session,_region(args,checked.session),solo_tracks=tuple(args.solo)),
            "archive_sha256":checked.archive_sha256,"source_pcm_verified":True}


def _waveforms(args):
    checked=_bundle(args)
    options=ClipRenderOptions(_region(args,checked.session),args.block_frames,tuple(args.track),tuple(args.solo))
    return inspect_waveforms(checked,options,bins=args.bins).as_dict(include_bins=not args.summary)


def _quality(args):
    checked=_bundle(args)
    policy=parse_quality_policy(_read_local_bytes(args.policy,MAX_POLICY_BYTES))
    return inspect_clip_quality(checked,policy,block_frames=args.block_frames).as_dict(include_bins=args.include_bins)


def _comparison(args):
    before=_bundle(args)
    after=read_clip_bundle(args.after,expected_sha256=args.after_sha256)
    before_region=ClipRegion(args.before_start,args.before_stop)
    after_region=ClipRegion(args.after_start,args.after_stop)
    pairs=[]
    for value in args.pair:
        fields=value.split(":")
        if len(fields)!=3:
            raise SequenceError("pair requires NAME:BEFORE:AFTER; use an empty side for silence")
        pairs.append(TrackPair(fields[0],fields[1] or None,fields[2] or None))
    plan=ClipComparisonPlan(before.archive_sha256,after.archive_sha256,before_region,after_region,tuple(pairs))
    return before,after,plan


def _compare(args):
    a,b,plan=_comparison(args)
    return compare_audio(a,b,plan,block_frames=args.block_frames,detail_limit=args.details).as_dict()


def _null(args):
    _different(args.output,args.bundle,args.after)
    a,b,plan=_comparison(args)
    audio=render_null(a,b,plan,track=args.select_track,block_frames=args.block_frames)
    data=audio.samples.astype("<f4",copy=False).tobytes(order="C")
    return _publish(args,data,".f32le",{"plan_sha256":plan.sha256,"sample_rate":audio.sample_rate,
                                       "channels":audio.channels,"frames":audio.frames})


def _deliver(args):
    checked=_bundle(args)
    _different(args.output,args.bundle)
    plan=DeliveryPlan(checked.archive_sha256,_region(args,checked.session),
        tuple(sorted(args.track)),tuple(sorted(args.solo)),
        DeliverySettings(args.encoding,args.bits,args.headroom_db,args.allow_clipping,args.dither_seed))
    result=publish_delivery(args.output,checked,plan,overwrite=args.overwrite,
                            expected_sha256=args.expected_output_sha256,block_frames=args.block_frames)
    return {**result.summary(),"output":str(args.output)}


def _replay(args):
    return None if args.replay is None else read_clip_bundle(args.replay,expected_sha256=args.replay_sha256)


def _verify_delivery(args):
    return read_delivery(args.delivery,expected_sha256=args.expected_sha256,
                         replay_bundle=_replay(args),block_frames=args.block_frames).summary()


def _extract_delivery(args):
    _different(args.output,args.delivery)
    raw=_read_local_bytes(args.delivery,MAX_DELIVERY_BYTES)
    record=extract_delivery(args.output,raw,args.select_track,expected_sha256=args.expected_sha256,
                            expected_output_sha256=args.expected_output_sha256,overwrite=args.overwrite)
    return {**asdict(record),"output":str(args.output)}


def _batch(args):
    checked=_bundle(args)
    raw=_decode(_read_local_bytes(args.plan,MAX_PLAN_BYTES))
    plan=parse_batch_plan(raw)
    if args.command=="batch-estimate":
        return estimate_batch(checked,plan,block_frames=args.block_frames)
    _different(args.output,args.bundle,args.plan)
    return publish_batch(args.output,checked,plan,expected_sha256=args.expected_output_sha256,
                         overwrite=args.overwrite,block_frames=args.block_frames).summary()


def _verify_batch(args):
    return read_batch(args.delivery,expected_sha256=args.expected_sha256,
                      replay_bundle=_replay(args),block_frames=args.block_frames).summary()


def _select_job(args):
    _different(args.output,args.delivery)
    raw=_read_local_bytes(args.delivery,MAX_BATCH)
    record,payload=select_job(raw,args.job,expected_sha256=args.expected_sha256)
    return _publish(args,payload,".zip",{"job":record.name})


def _history_init(args):
    checked=_bundle(args)
    _different(args.output,args.bundle)
    history=init_history(checked.session,checked.sources,branch=args.branch,note=args.note)
    return publish_history_archive(args.output,history,overwrite=args.overwrite,
                                   expected_sha256=args.expected_output_sha256).summary()


def _history_input(args):
    return read_history_archive(args.history,expected_sha256=args.expected_sha256)


def _history_verify(args):
    return _history_input(args).summary()


def _history_export(args):
    verified=_history_input(args)
    _different(args.output,args.history)
    snapshot=verified.history.snapshot(args.revision)
    return publish_clip_bundle(args.output,snapshot.session,snapshot.sources,
                                overwrite=args.overwrite,expected_sha256=args.expected_output_sha256).summary()


def _history_edit(args):
    verified=_history_input(args)
    history=verified.history
    _different(args.output,args.history,getattr(args,"bundle",None))
    op=args.command
    expected=args.expected_head
    if op=="history-commit":
        checked=read_clip_bundle(args.bundle,expected_sha256=args.bundle_sha256)
        history=commit_revision(history,checked.session,checked.sources,expected_head=expected,note=args.note)
    elif op=="history-branch":
        history=create_branch(history,args.branch,expected_head=expected,
                              revision=args.revision,checkout=args.checkout)
    elif op=="history-checkout":
        history=checkout_branch(history,args.branch,expected_head=expected)
    elif op=="history-delete-branch":
        history=delete_branch(history,args.branch,expected_head=expected)
    elif op=="history-undo":
        history=undo_revision(history,expected_head=expected)
    elif op=="history-redo":
        history=redo_revision(history,args.revision,expected_head=expected)
    elif op=="history-revert":
        history=revert_revision(history,args.revision,expected_head=expected,note=args.note)
    elif op=="history-prune":
        history=prune_history(history,expected_head=expected)
    elif op=="history-merge":
        result=merge_branch(history,args.branch,expected_head=expected,note=args.note,base=args.base)
        if result.conflicts:
            raise SequenceError("merge conflict: "+"; ".join(f"{c.path}: {c.reason}" for c in result.conflicts[:20]))
        history=result.history
    else:
        raise SequenceError("unknown history command")
    return publish_history_archive(args.output,history,overwrite=args.overwrite,
                                   expected_sha256=args.expected_output_sha256).summary()


def _input(parser,kind="bundle",required=False):
    parser.add_argument(kind,type=Path)
    parser.add_argument("--expected-sha256",required=required)


def _output(parser):
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--overwrite",action="store_true")
    parser.add_argument("--expected-output-sha256")


def _span(parser):
    parser.add_argument("--start",type=int);parser.add_argument("--stop",type=int)


def _block(parser):
    parser.add_argument("--block-frames",type=int,default=4096)


def _tracks(parser):
    parser.add_argument("--track",action="append",default=[])


def _solo(parser):
    parser.add_argument("--solo",action="append",default=[])


def _register(commands,name,handler,description,*,kind="bundle",write=False,guard=False):
    parser=commands.add_parser(name,help=description)
    _input(parser,kind,required=guard)
    if write:
        _output(parser)
    parser.set_defaults(handler=handler)
    return parser


def register_workstation_commands(commands):
    """Register extended subcommands without changing the original CLI syntax."""
    def command(name,handler,help,**kw):
        return _register(commands,name,handler,help,**kw)
    command("asset-usage",_asset_usage,"inspect source interval coverage")
    for op,help in (
        ("add","bind an additional WAV source"),("rename","rename an asset and references"),
        ("remove","remove an asset with explicit clip policy"),("crop","crop unreferenced source edges"),
        ("replace","replace source PCM with explicit consent"),("compact","compact referenced source hulls"),
        ("deduplicate","deduplicate exact source PCM"),
    ):
        p=command("asset-"+op,_asset_edit,help,write=True,guard=True)
        if op not in ("compact","deduplicate"):
            p.add_argument("name")
        if op not in ("add","compact","deduplicate"):
            p.add_argument("--asset-sha256",required=True)
        if op in ("add","replace"):
            p.add_argument("wav",type=Path)
        if op=="rename":
            p.add_argument("destination")
        if op=="remove":
            p.add_argument("--remove-clips",action="store_true")
        if op=="crop":
            p.add_argument("crop_start",type=int);p.add_argument("crop_stop",type=int)
        if op=="replace":
            p.add_argument("--accept-changed-pcm",action="store_true")
        if op=="compact":
            p.add_argument("--padding-frames",type=int,default=0);p.add_argument("--remove-unused",action="store_true")
    for name,handler,help in (("copy-region",_copy,"save a portable clip selection"),
                              ("clear-region",_clear,"clear selected clip intersections")):
        p=command(name,handler,help,write=True,guard=True);_span(p);_tracks(p)
    p=command("paste-region",_paste,"paste a portable selection",write=True,guard=True)
    p.add_argument("clipboard",type=Path);p.add_argument("--clipboard-sha256",required=True)
    p.add_argument("frame",type=int);p.add_argument("--map",action="append",default=[])
    p.add_argument("--replace-region",action="store_true")
    p=command("timeline",_timeline,"inspect authored and active interval coverage");_span(p);_solo(p)
    p=command("waveforms",_waveforms,"measure rendered waveform envelopes")
    _span(p);_block(p);_tracks(p);_solo(p);p.add_argument("--bins",type=int,required=True);p.add_argument("--summary",action="store_true")
    p=command("quality",_quality,"evaluate source-bound numerical quality policy")
    p.add_argument("policy",type=Path);_block(p);p.add_argument("--include-bins",action="store_true")
    for name,handler,write in (("compare",_compare,False),("null",_null,True)):
        p=command(name,handler,"compare explicitly aligned clip renders",write=write,guard=True)
        p.add_argument("after",type=Path);p.add_argument("--after-sha256",required=True)
        for field in ("before-start","before-stop","after-start","after-stop"):
            p.add_argument("--"+field,type=int,required=True)
        p.add_argument("--pair",action="append",default=[]);_block(p)
        if write:
            p.add_argument("--select-track")
        else:
            p.add_argument("--details",type=int,default=0)
    p=command("deliver",_deliver,"render reproducible PCM or WAV delivery",write=True,guard=True)
    _span(p);_block(p);_tracks(p);_solo(p)
    p.add_argument("--encoding",choices=("f32le","wav"),default="f32le")
    p.add_argument("--bits",type=int,choices=(8,16,24,32),default=24)
    p.add_argument("--headroom-db",type=float,default=0.)
    p.add_argument("--dither-seed",type=int);p.add_argument("--allow-clipping",action="store_true")
    for name,handler in (("delivery-verify",_verify_delivery),("batch-verify",_verify_batch)):
        p=command(name,handler,"verify complete rendered archive",kind="delivery")
        p.add_argument("--replay",type=Path);p.add_argument("--replay-sha256");_block(p)
    p=command("delivery-extract",_extract_delivery,"extract selected verified stream",kind="delivery",write=True,guard=True)
    p.add_argument("--select-track")
    for name,write in (("batch-estimate",False),("batch-render",True)):
        p=command(name,_batch,"preflight or render a delivery batch",write=write,guard=True)
        p.add_argument("plan",type=Path);_block(p)
    p=command("batch-select",_select_job,"extract one verified nested delivery",kind="delivery",write=True,guard=True)
    p.add_argument("job")
    from .sample_clip_audition import parse_audition_plan,estimate_audition,publish_audition
    def audition(args):
        checked=_bundle(args)
        plan=parse_audition_plan(_read_local_bytes(args.plan,MAX_PLAN_BYTES))
        if args.command=="audition-estimate":
            return estimate_audition(checked,plan,block_frames=args.block_frames).as_dict()
        _different(args.output,args.bundle,args.plan)
        return publish_audition(args.output,checked,plan,encoding=args.encoding,bits=args.bits,
            allow_clipping=args.allow_clipping,expected_sha256=args.expected_output_sha256,
            overwrite=args.overwrite,block_frames=args.block_frames)
    for name,write in (("audition-estimate",False),("audition-render",True)):
        p=command(name,audition,"estimate or render an offline audition playlist",write=write,guard=True)
        p.add_argument("plan",type=Path);_block(p)
        if write:
            p.add_argument("--encoding",choices=("wav","f32le"),default="wav")
            p.add_argument("--bits",type=int,choices=(8,16,24,32),default=24)
            p.add_argument("--allow-clipping",action="store_true")
    p=command("history-init",_history_init,"initialize content-addressed clip history",write=True,guard=True)
    p.add_argument("--branch",default="main");p.add_argument("--note",default="")
    command("history-verify",_history_verify,"verify complete revision archive",kind="history")
    p=command("history-export",_history_export,"export a revision as editable session",kind="history",write=True,guard=True)
    p.add_argument("--revision")
    for op in ("commit","branch","checkout","delete-branch","undo","redo","revert","prune","merge"):
        p=command("history-"+op,_history_edit,"guarded clip history "+op,kind="history",write=True,guard=True)
        p.add_argument("--expected-head",required=True)
        if op=="commit":
            p.add_argument("bundle",type=Path);p.add_argument("--bundle-sha256",required=True)
        if op in ("branch","checkout","delete-branch","merge"):
            p.add_argument("branch")
        if op in ("commit","revert","merge"):
            p.add_argument("--note",default="")
        if op in ("redo","revert"):
            p.add_argument("revision")
        if op=="branch":
            p.add_argument("--revision");p.add_argument("--checkout",action="store_true")
        if op=="merge":
            p.add_argument("--base")
