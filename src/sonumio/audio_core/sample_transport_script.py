"""Strict bounded offline audition scripts and reproducible PCM receipts."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256

import numpy as np

from .contracts import AudioBuffer, make_buffer
from .errors import AudioContractError, AudioLimitError
from .sample_sequence import SequenceError, _integer
from .sample_sequence_bundle import VerifiedSampleBundle
from .sample_sequence_io import _array, _object
from .sample_sequence_preview import FrameRegion, PreviewOptions, prepare_project_preview, signal_stats
from .sample_sequence_project import _decode, _json, _sha
from .sample_preview_transport import MAX_PACKET_FRAMES, PreviewTransport, TransportSnapshot

FORMAT = "sonumio-transport-script-v1"
MAX_SCRIPT_BYTES = 512 * 1024
MAX_OPERATIONS = 256
MAX_SCRIPT_PCM_SAMPLES = 2_000_000


@dataclass(frozen=True, slots=True)
class TransportOperation:
    op: str
    frame: int | None = None
    frames: int | None = None
    region: FrameRegion | None = None
    reposition: bool = False

    def __post_init__(self) -> None:
        if self.op not in ("play", "pause", "stop", "seek", "loop", "clear-loop", "pull"):
            raise SequenceError("unsupported transport operation")
        if type(self.reposition) is not bool:
            raise SequenceError("reposition must be boolean")
        if self.op == "seek":
            _integer(self.frame, "seek frame", 0, 120 * 192000)
        elif self.frame is not None:
            raise SequenceError("frame is only accepted by seek")
        if self.op == "pull":
            _integer(self.frames, "pull frames", 1, MAX_PACKET_FRAMES)
        elif self.frames is not None:
            raise SequenceError("frames is only accepted by pull")
        if self.op == "loop":
            if type(self.region) is not FrameRegion:
                raise SequenceError("loop operation requires a frame region")
        elif self.region is not None or self.reposition:
            raise SequenceError("region and reposition are only accepted by loop")

    def as_dict(self) -> dict:
        result = {"op": self.op}
        if self.op == "seek":
            result["frame"] = self.frame
        elif self.op == "pull":
            result["frames"] = self.frames
        elif self.op == "loop":
            result.update(region=asdict(self.region), reposition=self.reposition)
        return result


@dataclass(frozen=True, slots=True)
class TransportScript:
    bundle_sha256: str
    operations: tuple[TransportOperation, ...]

    def __post_init__(self) -> None:
        _sha(self.bundle_sha256)
        if (type(self.operations) is not tuple or not 1 <= len(self.operations) <= MAX_OPERATIONS
                or any(type(op) is not TransportOperation for op in self.operations)):
            raise SequenceError("expected bounded transport operation table")
        if sum(op.frames or 0 for op in self.operations) > MAX_SCRIPT_PCM_SAMPLES:
            raise AudioLimitError("transport script exceeds requested frame budget")

    def as_dict(self) -> dict:
        return {"format": FORMAT, "bundle_sha256": self.bundle_sha256,
                "operations": [op.as_dict() for op in self.operations]}


def parse_transport_script(data: bytes) -> TransportScript:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_SCRIPT_BYTES:
        raise SequenceError("transport script exceeds byte budget or is empty")
    obj = _object(_decode(data), {"format", "bundle_sha256", "operations"}, set(), "transport script")
    if obj["format"] != FORMAT:
        raise SequenceError("unsupported transport script format")
    ops = []
    for raw in _array(obj["operations"], MAX_OPERATIONS, "transport operations"):
        if type(raw) is not dict or type(raw.get("op")) is not str:
            raise SequenceError("expected named transport operation")
        op = raw["op"]
        if op == "seek":
            values = _object(raw, {"op", "frame"}, set(), op)
            ops.append(TransportOperation(op, frame=values["frame"]))
        elif op == "pull":
            values = _object(raw, {"op", "frames"}, set(), op)
            ops.append(TransportOperation(op, frames=values["frames"]))
        elif op == "loop":
            values = _object(raw, {"op", "region"}, {"reposition"}, op)
            region = FrameRegion(**_object(values["region"], {"start", "stop"}, set(), "loop region"))
            ops.append(TransportOperation(op, region=region, reposition=values.get("reposition", False)))
        else:
            _object(raw, {"op"}, set(), op)
            ops.append(TransportOperation(op))
    return TransportScript(obj["bundle_sha256"], tuple(ops))


def encode_transport_script(script: TransportScript) -> bytes:
    if type(script) is not TransportScript:
        raise SequenceError("expected TransportScript")
    return _json(script.as_dict())


@dataclass(frozen=True, slots=True)
class OperationReceipt:
    index: int
    operation: TransportOperation
    state: TransportSnapshot
    packet: dict | None


@dataclass(frozen=True, slots=True)
class ScriptResult:
    bundle_sha256: str
    audio: AudioBuffer | None
    receipts: tuple[OperationReceipt, ...]
    final_state: TransportSnapshot

    def as_dict(self) -> dict:
        audio = self.audio
        return {"protocol": "sonumio-transport-script-result-v1", "bundle_sha256": self.bundle_sha256,
                "final_state": asdict(self.final_state), "operations": [asdict(r) for r in self.receipts],
                "frames_emitted": self.final_state.emitted_frames,
                "pcm_sha256": sha256(audio.samples.astype("<f4", copy=False).tobytes()).hexdigest() if audio else None,
                "signal": asdict(signal_stats(audio)) if audio else None, "hardware_playback": False}


def dispatch_transport_operation(transport: PreviewTransport, operation: TransportOperation):
    """Apply a validated operation, returning PCM only for a successful pull."""
    if not isinstance(transport, PreviewTransport) or type(operation) is not TransportOperation:
        raise SequenceError("invalid transport or operation")
    if operation.op == "play":
        transport.play()
    elif operation.op == "pause":
        transport.pause()
    elif operation.op == "stop":
        transport.stop()
    elif operation.op == "seek":
        transport.seek(operation.frame)
    elif operation.op == "loop":
        transport.set_loop(operation.region, reposition=operation.reposition)
    elif operation.op == "clear-loop":
        transport.set_loop(None)
    else:
        return transport.pull(operation.frames)
    return None


def run_transport_script(bundle: VerifiedSampleBundle, options: PreviewOptions,
                         script: TransportScript) -> ScriptResult:
    from .errors import AudioIntegrityError
    if type(bundle) is not VerifiedSampleBundle or type(options) is not PreviewOptions or type(script) is not TransportScript:
        raise SequenceError("expected verified bundle, preview options and transport script")
    if bundle.archive_sha256 != script.bundle_sha256:
        raise AudioIntegrityError("transport script source bundle digest mismatch")
    requested = sum(op.frames or 0 for op in script.operations)
    streams = 1 + (len(bundle.project.tracks) if options.retain_stems else 0)
    if requested * bundle.project.channels * streams > MAX_SCRIPT_PCM_SAMPLES:
        raise AudioLimitError("transport script exceeds aggregate sample work budget")
    if requested > bundle.project.sample_rate * 120:
        raise AudioLimitError("transport script exceeds maximum offline audio duration")
    prepared = prepare_project_preview(bundle.project, bundle.sources, options)
    transport = PreviewTransport(prepared)
    receipts = []
    packets = []
    for index, operation in enumerate(script.operations):
        packet = None
        try:
            rendered = dispatch_transport_operation(transport, operation)
            if rendered is not None:
                packet = rendered.as_dict()
                packets.append(rendered.audio.samples)
        except (SequenceError, AudioContractError) as exc:
            raise type(exc)(f"transport operation {index}: {exc}") from exc
        receipts.append(OperationReceipt(index, operation, transport.snapshot, packet))
    audio = make_buffer(np.concatenate(packets, axis=1), prepared.sample_rate,
                        source_note="offline audition script") if packets else None
    return ScriptResult(bundle.archive_sha256, audio, tuple(receipts), transport.snapshot)
