"""Bounded offline mix audition with causal-state replay and immutable block cache.

Seeking never resets effect state at the target frame. Cache misses may replay
from the project origin. This is not a real-time hardware playback engine.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass
from hashlib import sha256

import numpy as np

from .contracts import AudioBuffer, make_buffer
from .errors import AudioContractError, AudioIntegrityError, AudioLimitError
from .sample_mix_io import MixRecipe
from .sample_mix_render import PreparedMix, RenderedMixBlock
from .sample_preview_transport import MAX_PACKET_PCM_BYTES, PreviewTransport, TransportSnapshot
from .sample_sequence import SequenceError, _integer
from .sample_sequence_bundle import VerifiedSampleBundle
from .sample_sequence_io import _object
from .sample_sequence_preview import FrameRegion, PreviewStem, signal_stats
from .sample_sequence_project import _decode, _json, _sha
from .sample_transport_script import (
    FORMAT as BASE_FORMAT, MAX_SCRIPT_BYTES, MAX_SCRIPT_PCM_SAMPLES, OperationReceipt,
    TransportOperation, TransportScript, dispatch_transport_operation, parse_transport_script,
)

FORMAT = "sonumio-mix-audition-v1"
MAX_CACHE_BYTES = 64 * 1024 * 1024
MAX_CACHE_BLOCKS = 1024
MAX_AUDITION_WORK = 900_000_000


@dataclass(frozen=True, slots=True)
class AuditionLimits:
    cache_bytes: int = 8 * 1024 * 1024
    cache_blocks: int = 128
    pull_work: int = 450_000_000
    session_work: int = MAX_AUDITION_WORK

    def __post_init__(self) -> None:
        _integer(self.cache_bytes, "audition cache bytes", 0, MAX_CACHE_BYTES)
        _integer(self.cache_blocks, "audition cache blocks", 1, MAX_CACHE_BLOCKS)
        _integer(self.pull_work, "audition pull work", 1, MAX_AUDITION_WORK)
        _integer(self.session_work, "audition session work", self.pull_work, MAX_AUDITION_WORK)


@dataclass(frozen=True, slots=True)
class AuditionCacheReport:
    hits: int
    misses: int
    restarts: int
    evictions: int
    cached_blocks: int
    cached_bytes: int
    processed_frames: int
    work_units: int


@dataclass(frozen=True, slots=True)
class AuditionWindow:
    audio: AudioBuffer
    stems: tuple[PreviewStem, ...]


class _MixAudition:
    def __init__(self, prepared: PreparedMix, limits: AuditionLimits) -> None:
        self.prepared = prepared
        self.limits = limits
        self.region = prepared.options.region
        self.channels = prepared.project.channels
        self.sample_rate = prepared.project.sample_rate
        self.track_names = prepared.options.retain_nodes
        self.retains_stems = bool(self.track_names)
        self.block_frames = prepared.options.block_frames
        self._cache: OrderedDict[int, RenderedMixBlock] = OrderedDict()
        self._bytes = 0
        self._iterator = None
        self._next = self.region.start
        self._processed_until = 0
        self._processed = 0
        self._work = 0
        self._pull_work = 0
        self._hits = self._misses = self._restarts = self._evictions = 0
        self._per_frame = (prepared.budget.work_units // prepared.budget.processing_frames
                           + self.channels * len(prepared.project.tracks))

    @property
    def report(self) -> AuditionCacheReport:
        return AuditionCacheReport(self._hits, self._misses, self._restarts, self._evictions,
                                   len(self._cache), self._bytes, self._processed, self._work)

    def _size(self, block: RenderedMixBlock) -> int:
        return block.region.frames * self.channels * 4 * (1 + len(self.track_names))

    def _store(self, block: RenderedMixBlock) -> None:
        size = self._size(block)
        if size > self.limits.cache_bytes:
            return
        while self._cache and (self._bytes + size > self.limits.cache_bytes
                               or len(self._cache) >= self.limits.cache_blocks):
            _, removed = self._cache.popitem(last=False)
            self._bytes -= self._size(removed)
            self._evictions += 1
        old = self._cache.pop(block.region.start, None)
        if old is not None:
            self._bytes -= self._size(old)
        self._cache[block.region.start] = block
        self._bytes += size

    def _reset(self) -> None:
        if self._iterator is not None:
            self._iterator.close()
        self._iterator = None
        self._next = self.region.start
        self._processed_until = 0

    def _get(self, frame: int) -> RenderedMixBlock:
        key = max(self.region.start, frame // self.block_frames * self.block_frames)
        if key in self._cache:
            self._hits += 1
            self._cache.move_to_end(key)
            return self._cache[key]
        self._misses += 1
        if key < self._next:
            self._reset()
            self._restarts += 1
        if self._iterator is None:
            self._iterator = self.prepared.blocks()
        while self._next <= key:
            stop = min(self.region.stop, (self._next // self.block_frames + 1) * self.block_frames)
            frames = stop - self._processed_until
            work = frames * self._per_frame
            if self._pull_work + work > self.limits.pull_work or self._work + work > self.limits.session_work:
                raise AudioLimitError("mix audition exceeds causal replay work budget")
            # Charge attempted work before advancing the iterator. Exceptions
            # cannot make expensive failed renders free or advance the cursor.
            self._pull_work += work
            self._work += work
            self._processed += frames
            try:
                block = next(self._iterator)
                if block.region != FrameRegion(self._next, stop):
                    raise SequenceError("invalid mix audition block geometry")
            except BaseException:
                self._reset()
                raise
            self._processed_until = stop
            self._next = stop
            self._store(block)
            if block.region.start == key:
                return block
        raise SequenceError("mix audition could not locate requested frame")

    def render(self, region: FrameRegion) -> AuditionWindow:
        if not self.region.start <= region.start < region.stop <= self.region.stop:
            raise SequenceError("mix audition region outside prepared mix")
        if region.frames * self.channels * 4 * (1 + len(self.track_names)) > MAX_PACKET_PCM_BYTES:
            raise AudioLimitError("mix audition window exceeds PCM byte budget")
        output = np.empty((self.channels, region.frames), dtype=np.float32)
        tracks = {name: np.empty_like(output) for name in self.track_names}
        position = region.start
        while position < region.stop:
            block = self._get(position)
            stop = min(region.stop, block.region.stop)
            source = slice(position - block.region.start, stop - block.region.start)
            target = slice(position - region.start, stop - region.start)
            output[:, target] = block.audio.samples[:, source]
            for name, audio in block.nodes:
                tracks[name][:, target] = audio.samples[:, source]
            position = stop
        return AuditionWindow(make_buffer(output, self.sample_rate),
                              tuple(PreviewStem(name, make_buffer(tracks[name], self.sample_rate))
                                    for name in self.track_names))


class MixTransport(PreviewTransport):
    """Reuse the existing transport cursor, with bounded causal mix block replay."""

    def __init__(self, prepared: PreparedMix, limits: AuditionLimits = AuditionLimits()) -> None:
        if type(prepared) is not PreparedMix or type(limits) is not AuditionLimits:
            raise SequenceError("expected prepared mix and audition limits")
        self._audition = _MixAudition(prepared, limits)
        self._initialize(self._audition)

    @property
    def cache_report(self) -> AuditionCacheReport:
        return self._audition.report

    def pull(self, frames: int):
        self._audition._pull_work = 0
        return super().pull(frames)

    def clear_cache(self) -> None:
        """Release cached blocks, preserving the cursor and replay accounting."""
        self._audition._cache.clear()
        self._audition._bytes = 0
        self._audition._reset()
        self._audition._restarts += 1


@dataclass(frozen=True, slots=True)
class MixAuditionScript:
    bundle_sha256: str
    recipe_sha256: str
    operations: tuple[TransportOperation, ...]
    limits: AuditionLimits = AuditionLimits()

    def __post_init__(self) -> None:
        TransportScript(self.bundle_sha256, self.operations)
        _sha(self.recipe_sha256)
        if type(self.limits) is not AuditionLimits:
            raise SequenceError("expected audition limits")

    def encode(self) -> bytes:
        raw = _json({"format": FORMAT, "bundle_sha256": self.bundle_sha256,
                     "recipe_sha256": self.recipe_sha256, "limits": asdict(self.limits),
                     "operations": [op.as_dict() for op in self.operations]})
        if len(raw) > MAX_SCRIPT_BYTES:
            raise AudioLimitError("mix audition script exceeds byte budget")
        return raw


def parse_mix_audition(data: bytes) -> MixAuditionScript:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_SCRIPT_BYTES:
        raise SequenceError("invalid mix audition script size")
    obj = _object(_decode(data), {"format", "bundle_sha256", "recipe_sha256", "operations"},
                  {"limits"}, "mix audition script")
    if obj["format"] != FORMAT:
        raise SequenceError("unsupported mix audition format")
    base = parse_transport_script(_json({"format": BASE_FORMAT, "bundle_sha256": obj["bundle_sha256"],
                                         "operations": obj["operations"]}))
    limits = AuditionLimits(**_object(obj.get("limits", {}), set(),
                                    {"cache_bytes", "cache_blocks", "pull_work", "session_work"},
                                    "mix audition limits"))
    return MixAuditionScript(base.bundle_sha256, obj["recipe_sha256"], base.operations, limits)


@dataclass(frozen=True, slots=True)
class MixAuditionResult:
    script_sha256: str
    recipe_sha256: str
    audio: AudioBuffer | None
    stems: tuple[PreviewStem, ...]
    receipts: tuple[OperationReceipt, ...]
    final_state: TransportSnapshot
    cache: AuditionCacheReport

    def as_dict(self) -> dict:
        def record(audio):
            return {"pcm_sha256": sha256(audio.samples.astype("<f4", copy=False).tobytes()).hexdigest(),
                    "signal": asdict(signal_stats(audio))}
        return {"protocol": "sonumio-mix-audition-result-v1", "script_sha256": self.script_sha256,
                "recipe_sha256": self.recipe_sha256, "master": record(self.audio) if self.audio else None,
                "stems": {stem.name: record(stem.audio) for stem in self.stems},
                "operations": [asdict(receipt) for receipt in self.receipts],
                "final_state": asdict(self.final_state), "cache": asdict(self.cache),
                "hardware_playback": False, "loop_crossfade_applied": False}


def run_mix_audition(bundle: VerifiedSampleBundle, recipe: MixRecipe,
                     script: MixAuditionScript) -> MixAuditionResult:
    if type(bundle) is not VerifiedSampleBundle or type(recipe) is not MixRecipe or type(script) is not MixAuditionScript:
        raise SequenceError("expected bundle, recipe and mix audition script")
    if bundle.archive_sha256 != script.bundle_sha256 or recipe.bundle_sha256 != script.bundle_sha256 or recipe.sha256 != script.recipe_sha256:
        raise AudioIntegrityError("mix audition bundle or recipe digest mismatch")
    requested = sum(op.frames or 0 for op in script.operations)
    if (requested * bundle.project.channels * (1 + len(recipe.options.retain_nodes)) > MAX_SCRIPT_PCM_SAMPLES
            or requested > bundle.project.sample_rate * 120):
        raise AudioLimitError("mix audition script exceeds aggregate PCM budget")
    prepared = PreparedMix(bundle.project, bundle.sources, recipe.graph, recipe.options)
    transport = MixTransport(prepared, script.limits)
    receipts = []
    master = []
    stems = {name: [] for name in recipe.options.retain_nodes}
    for index, operation in enumerate(script.operations):
        packet = None
        try:
            rendered = dispatch_transport_operation(transport, operation)
            if rendered is not None:
                packet = rendered.as_dict()
                master.append(rendered.audio.samples)
                for stem in rendered.stems:
                    stems[stem.name].append(stem.audio.samples)
        except (SequenceError, AudioContractError) as exc:
            raise type(exc)(f"mix audition operation {index}: {exc}") from exc
        receipts.append(OperationReceipt(index, operation, transport.snapshot, packet))
    def merge(parts):
        return make_buffer(np.concatenate(parts, axis=1), bundle.project.sample_rate,
                           source_note="offline mix audition")
    return MixAuditionResult(sha256(script.encode()).hexdigest(), recipe.sha256,
                             merge(master) if master else None,
                             tuple(PreviewStem(name, merge(parts)) for name, parts in stems.items() if parts),
                             tuple(receipts), transport.snapshot, transport.cache_report)
