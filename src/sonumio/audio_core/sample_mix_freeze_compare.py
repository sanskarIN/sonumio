"""Numerical null comparisons between independently verified frozen assets.

Only explicit sample ranges are aligned. Neither clock conversion, timing
search, polarity inversion nor gain fitting is performed implicitly. Source
regions and identity hashes remain visible in the receipt. This supports
reproducibility checking across project revisions and offline bounces.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256

import numpy as np

from .errors import AudioIntegrityError, AudioLimitError
from .sample_mix_compare import _DeltaAccumulator, DeltaStream
from .sample_mix_freeze import VerifiedFreeze
from .sample_sequence import SequenceError, _integer, _label, _number
from .sample_sequence_io import _array, _object
from .sample_sequence_preview import FrameRegion
from .sample_sequence_project import SourceIdentity, _decode, _json, _sha

FORMAT = "sonumio-frozen-mix-compare-plan-v1"
MAX_PAIRS = 16
MAX_PLAN_BYTES = 128 * 1024
MAX_COMPARISON_SAMPLES = 12_000_000


@dataclass(frozen=True, slots=True)
class FrozenPair:
    name: str
    before: str
    after: str
    before_start: int = 0
    after_start: int = 0
    frames: int | None = None
    max_peak_delta: float = 0.
    max_rms_delta: float = 0.

    def __post_init__(self) -> None:
        for field in ("name", "before", "after"):
            _label(getattr(self, field), f"frozen comparison {field}")
        for field in ("before_start", "after_start"):
            _integer(getattr(self, field), field, 0, 120 * 192000 - 1)
        if self.frames is not None:
            _integer(self.frames, "comparison frames", 1, 120 * 192000)
        for field in ("max_peak_delta", "max_rms_delta"):
            _number(getattr(self, field), field, 0, 2 * float(np.finfo(np.float32).max))


@dataclass(frozen=True, slots=True)
class FreezeComparePlan:
    before_sha256: str
    after_sha256: str
    pairs: tuple[FrozenPair, ...]

    def __post_init__(self) -> None:
        _sha(self.before_sha256)
        _sha(self.after_sha256)
        if (type(self.pairs) is not tuple or not 1 <= len(self.pairs) <= MAX_PAIRS
                or any(type(pair) is not FrozenPair for pair in self.pairs)):
            raise SequenceError("expected bounded frozen comparison pairs")
        if len({pair.name for pair in self.pairs}) != len(self.pairs):
            raise SequenceError("duplicate frozen comparison name")

    def encode(self) -> bytes:
        return _json({"format": FORMAT, **asdict(self)})

    @property
    def sha256(self) -> str:
        return sha256(self.encode()).hexdigest()


def parse_freeze_compare(data: bytes) -> FreezeComparePlan:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_PLAN_BYTES:
        raise SequenceError("invalid frozen comparison plan size")
    obj = _object(_decode(data), {"format", "before_sha256", "after_sha256", "pairs"}, set(), "frozen comparison plan")
    if obj["format"] != FORMAT:
        raise SequenceError("unsupported frozen comparison format")
    pairs = tuple(FrozenPair(**_object(raw, {"name", "before", "after"},
                    {"before_start", "after_start", "frames", "max_peak_delta", "max_rms_delta"}, "frozen pair"))
                  for raw in _array(obj["pairs"], MAX_PAIRS, "frozen pairs"))
    return FreezeComparePlan(obj["before_sha256"], obj["after_sha256"], pairs)


@dataclass(frozen=True, slots=True)
class FrozenPairReport:
    pair: FrozenPair
    before_identity: SourceIdentity
    after_identity: SourceIdentity
    before_project_region: FrameRegion
    after_project_region: FrameRegion
    delta: DeltaStream
    before_payload_sha256: str
    after_payload_sha256: str

    @property
    def passed(self) -> bool:
        return all(ch.peak_delta <= self.pair.max_peak_delta and ch.delta_rms <= self.pair.max_rms_delta
                   for ch in self.delta.channels)

    @property
    def bytes_equal(self) -> bool:
        return self.before_payload_sha256 == self.after_payload_sha256

    def as_dict(self) -> dict:
        return {**asdict(self), "delta": self.delta.as_dict(), "passed": self.passed, "bytes_equal": self.bytes_equal}


@dataclass(frozen=True, slots=True)
class FreezeComparison:
    plan_sha256: str
    before_sha256: str
    after_sha256: str
    pairs: tuple[FrozenPairReport, ...]

    @property
    def passed(self) -> bool:
        return all(pair.passed for pair in self.pairs)

    def as_dict(self) -> dict:
        return {"protocol": "sonumio-frozen-mix-comparison-v1", "plan_sha256": self.plan_sha256,
                "before_sha256": self.before_sha256, "after_sha256": self.after_sha256,
                "pairs": [pair.as_dict() for pair in self.pairs], "passed": self.passed,
                "alignment": "explicit local frame offsets", "resampling_applied": False,
                "level_matching_applied": False, "perceptual_equivalence_measured": False}


def compare_frozen_mixes(before: VerifiedFreeze, after: VerifiedFreeze, plan: FreezeComparePlan,
                         *, packet_frames: int = 8192) -> FreezeComparison:
    if type(before) is not VerifiedFreeze or type(after) is not VerifiedFreeze or type(plan) is not FreezeComparePlan:
        raise SequenceError("expected two verified frozen mixes and comparison plan")
    if before.archive_sha256 != plan.before_sha256 or after.archive_sha256 != plan.after_sha256:
        raise AudioIntegrityError("frozen comparison archive digest mismatch")
    _integer(packet_frames, "comparison packet frames", 1, 65536)
    # Validate every pair and total work before allocating analysis buffers.
    validated = []
    samples = 0
    for pair in plan.pairs:
        a, x = before.source(pair.before)
        b, y = after.source(pair.after)
        if (a.sample_rate, a.channels) != (b.sample_rate, b.channels):
            raise SequenceError("frozen comparison requires matching sample clocks and channels")
        remain_a, remain_b = a.frames - pair.before_start, b.frames - pair.after_start
        frames = pair.frames
        if frames is None:
            if remain_a != remain_b:
                raise SequenceError("different remaining durations require an explicit comparison length")
            frames = remain_a
        if not 1 <= frames <= min(remain_a, remain_b):
            raise SequenceError("frozen comparison range exceeds source")
        samples += frames * a.channels * 2
        if samples > MAX_COMPARISON_SAMPLES:
            raise AudioLimitError("frozen comparison sample budget exceeded")
        validated.append((pair, a, b, x, y, frames))
    reports = []
    for pair, a, b, x, y, frames in validated:
        region_a = FrameRegion(before.manifest.recipe.options.region.start + pair.before_start,
                               before.manifest.recipe.options.region.start + pair.before_start + frames)
        region_b = FrameRegion(after.manifest.recipe.options.region.start + pair.after_start,
                               after.manifest.recipe.options.region.start + pair.after_start + frames)
        delta = _DeltaAccumulator(pair.name, FrameRegion(0, frames), a.channels)
        # Hash per-channel bytes in canonical channel-first order without
        # creating an interleaved copy or depending on analysis packet size.
        digests = []
        for audio, start in ((x, pair.before_start), (y, pair.after_start)):
            digest = sha256()
            for channel in range(audio.channels):
                for offset in range(0, frames, packet_frames):
                    stop = min(offset + packet_frames, frames)
                    digest.update(audio.samples[channel, start + offset:start + stop].astype("<f4", copy=False).tobytes())
            digests.append(digest.hexdigest())
        for offset in range(0, frames, packet_frames):
            stop = min(offset + packet_frames, frames)
            delta.push(offset, x.samples[:, pair.before_start + offset:pair.before_start + stop],
                       y.samples[:, pair.after_start + offset:pair.after_start + stop])
        reports.append(FrozenPairReport(pair, a, b, region_a, region_b, delta.finish(), *digests))
    return FreezeComparison(plan.sha256, before.archive_sha256, after.archive_sha256, tuple(reports))
