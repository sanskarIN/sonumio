"""Local command interface for verified, non-destructive frame clip sessions."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys

from .errors import AudioContractError, AudioIntegrityError, AudioLimitError
from .sample_archive_transport import _read_local_bytes, _atomic_publish
from .sample_asset_identity import SourceIdentity, _sha, pcm_bytes
from .sample_clip_io import (MAX_MANIFEST, parse_session, read_clip_bundle, publish_clip_bundle, encode_session)
from .sample_clip_model import ClipRegion
from .sample_clip_render import ClipRenderOptions, inspect_clip_render
from .sample_clip_transaction import MAX_TRANSACTION_BYTES, publish_clip_edits
from .sample_sequence import SequenceError, _label


def _different(destination, *inputs):
    dest = Path(destination).resolve()
    for source in inputs:
        p = Path(source)
        if dest == p.resolve():
            raise SequenceError("output must differ from its input")
        if dest.exists() and p.exists() and dest.samefile(p):
            raise SequenceError("output aliases its input")


def _options(args, session):
    if (args.start is None) != (args.stop is None):
        raise SequenceError("specify both region endpoints")
    region = session.region if args.start is None else ClipRegion(args.start, args.stop)
    return ClipRenderOptions(region, args.block_frames, tuple(args.track), tuple(args.solo))


def _load_source(path, identity):
    path = Path(path)
    if path.suffix.lower() == ".f32le":
        return identity.decode(_read_local_bytes(path, identity.spec.byte_count))
    if path.suffix.lower() == ".wav":
        from .waveio import read_wav_file
        audio = read_wav_file(path)
        identity.verify(audio)
        return audio
    raise SequenceError("source must be .f32le or .wav")


def _binding_map(values):
    bindings = {}
    for binding in values:
        name, separator, path = binding.partition("=")
        if not separator or not path:
            raise SequenceError("source binding requires NAME=PATH")
        _label(name, "source binding")
        if name in bindings:
            raise SequenceError("duplicate source binding")
        bindings[name] = Path(path)
    return bindings


def _pack(args):
    session = parse_session(_read_local_bytes(args.manifest, MAX_MANIFEST))
    bindings = _binding_map(args.source)
    if set(bindings) != {a.name for a in session.assets}:
        raise SequenceError("source bindings must exactly match the manifest")
    _different(args.output, args.manifest, *bindings.values())
    sources = {asset.name: _load_source(bindings[asset.name], asset) for asset in session.assets}
    return {**publish_clip_bundle(args.output, session, sources, overwrite=args.overwrite,
                                    expected_sha256=args.expected_output_sha256).summary(), "output": str(args.output)}


def _bundle(args):
    return read_clip_bundle(args.bundle, expected_sha256=args.expected_sha256)


def _verify(args):
    checked = _bundle(args)
    return checked.summary()


def _manifest(args):
    checked = _bundle(args)
    _different(args.output, args.bundle)
    data = encode_session(checked.session)
    return _publish_bytes(args, data, ".json", {"session_sha256":sha256(data).hexdigest()})


def _estimate(args):
    checked = _bundle(args)
    return {"archive_sha256": checked.archive_sha256,
            "budget": asdict(inspect_clip_render(checked.session, _options(args, checked.session))), "source_verified":True}


def _publish_bytes(args, data, suffix, extra):
    digest = sha256(data).hexdigest()
    if args.expected_output_sha256 is not None:
        _sha(args.expected_output_sha256)
        if digest != args.expected_output_sha256:
            raise AudioIntegrityError("output SHA256 mismatch")
    _atomic_publish(args.output, data, suffix=suffix, overwrite=args.overwrite)
    return {**extra, "output":str(args.output), "output_sha256":digest, "bytes_written":len(data)}


def _render(args):
    checked = _bundle(args)
    _different(args.output,args.bundle)
    result = checked.prepare(_options(args, checked.session)).render()
    if args.select_track is not None:
        if args.select_track not in result.tracks:
            raise SequenceError("select-track must also be retained with --track")
        audio = result.tracks[args.select_track]
    else:
        audio = result.audio
    if args.output.suffix.lower() == ".f32le":
        data = pcm_bytes(audio); suffix = ".f32le"
    elif args.output.suffix.lower() == ".wav":
        from .dither import QuantizationSettings
        from .waveio import encode_wav_bytes
        import numpy as np
        if not args.allow_clipping and np.max(np.abs(audio.samples)) > 1:
            raise AudioLimitError("render exceeds PCM range; adjust gain before WAV export")
        data = encode_wav_bytes(audio, settings=QuantizationSettings(bits=args.bits)); suffix = ".wav"
    else:
        raise SequenceError("render output must be .wav or .f32le")
    return _publish_bytes(args, data, suffix, {"archive_sha256":checked.archive_sha256,
        "render":result.summary(), "selected_track":args.select_track, "output_sample_rate":audio.sample_rate,
        "output_frames":audio.frames, "output_channels":audio.channels, "integer_clipping_allowed":args.allow_clipping})


def _edit(args):
    _different(args.output, args.bundle, args.edits)
    result, verified = publish_clip_edits(args.output, _bundle(args), _read_local_bytes(args.edits, MAX_TRANSACTION_BYTES),
        expected_archive_sha256=args.expected_sha256, expected_output_sha256=args.expected_output_sha256,
        overwrite=args.overwrite)
    return {**verified.summary(), "edit":result.as_dict(), "output":str(args.output)}


def _source(args):
    from .waveio import read_wav_file
    return {"protocol":"sonumio-frame-clip-source-v1", "source":asdict(SourceIdentity.from_audio(args.name,read_wav_file(args.wav)))}


def _input(parser, required=False):
    parser.add_argument("bundle",type=Path)
    parser.add_argument("--expected-sha256",required=required)


def _output(parser):
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--overwrite",action="store_true")
    parser.add_argument("--expected-output-sha256")


def _geometry(parser):
    parser.add_argument("--start",type=int); parser.add_argument("--stop",type=int)
    parser.add_argument("--block-frames",type=int,default=4096)
    parser.add_argument("--track",action="append",default=[]); parser.add_argument("--solo",action="append",default=[])


def main(argv=None):
    parser = argparse.ArgumentParser(prog="sonumio-clips",description=__doc__)
    commands = parser.add_subparsers(dest="command",required=True)
    source=commands.add_parser("source",help="inspect a local canonical PCM WAV");source.add_argument("name");source.add_argument("wav",type=Path);source.set_defaults(handler=_source)
    pack=commands.add_parser("pack",help="build portable clip session from explicit bindings");pack.add_argument("manifest",type=Path);pack.add_argument("--source",action="append",default=[]);_output(pack);pack.set_defaults(handler=_pack)
    verify=commands.add_parser("verify",help="verify complete session and PCM assets");_input(verify);verify.set_defaults(handler=_verify)
    manifest=commands.add_parser("manifest",help="extract canonical session JSON");_input(manifest);_output(manifest);manifest.set_defaults(handler=_manifest)
    estimate=commands.add_parser("estimate",help="preflight render geometry and memory");_input(estimate);_geometry(estimate);estimate.set_defaults(handler=_estimate)
    render=commands.add_parser("render",help="render a region to PCM or WAV");_input(render);_output(render);_geometry(render)
    render.add_argument("--select-track");render.add_argument("--bits",type=int,choices=(8,16,24,32),default=16);render.add_argument("--allow-clipping",action="store_true");render.set_defaults(handler=_render)
    edit=commands.add_parser("edit",help="apply guarded metadata transaction");_input(edit,True);_output(edit);edit.add_argument("edits",type=Path);edit.set_defaults(handler=_edit)
    from .sample_clip_workstation_cli import register_workstation_commands
    register_workstation_commands(commands)
    args=parser.parse_args(argv)
    try:
        print(json.dumps(args.handler(args),sort_keys=True,allow_nan=False))
        return 0
    except (OSError,SequenceError,AudioContractError,ImportError) as exc:
        print(f"clip session failed: {exc}",file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
