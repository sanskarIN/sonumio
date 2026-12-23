"""Finite, opt-in post-mix reverb adapter for procedural stereo scores."""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from .bounded_stereo_reverb import StereoReverb, StereoReverbConfig
from .polyphonic_synthesis import (
    MAX_BLOCK, MAX_SECONDS, PolyphonicRenderer, Statistics, SynthesisError, integer,
)

MAX_REVERB_SCORE_TAIL_SECONDS = 8
MAX_REVERB_STAGE_FRAMES = 48_000_000
TAIL_PEAK_LIMIT = 0.0001
_REVERB_KEYS = frozenset({
    "wet", "rt60_seconds", "damping", "diffusion", "stereo_spread_seconds",
    "comb_delays_seconds", "diffuser_delays_seconds", "tail_frames",
})
_COUNTERS = ("started", "stolen", "dropped", "peak_active", "peak_tails")


@dataclass(frozen=True, slots=True)
class ScoreReverbPlan:
    config: StereoReverbConfig
    tail_frames: int


def parse_reverb_bus(obj: object, sample_rate: int) -> ScoreReverbPlan | None:
    """An explicit zero-wet bus is equivalent to not installing a bus."""
    if type(obj) is not dict:
        raise SynthesisError("reverb_bus must be an object")
    if obj.keys() - _REVERB_KEYS:
        raise SynthesisError("reverb_bus has unexpected fields")
    opts = obj.copy()
    tail = opts.pop("tail_frames", 0)
    integer(tail, "reverb_bus tail_frames", 0, sample_rate * MAX_REVERB_SCORE_TAIL_SECONDS)
    for name in ("comb_delays_seconds", "diffuser_delays_seconds"):
        if name in opts:
            if type(opts[name]) is not list:
                raise SynthesisError(f"reverb_bus {name} must be an array")
            opts[name] = tuple(opts[name])
    try:
        config = StereoReverbConfig(sample_rate=sample_rate, **opts)
    except (TypeError, ValueError) as error:
        raise SynthesisError(f"invalid reverb_bus: {error}") from error
    if config.wet == 0:
        if tail != 0:
            raise SynthesisError("reverb_bus wet=0 requires zero tail_frames")
        return None
    if tail == 0:
        raise SynthesisError("reverb_bus with wet audio requires positive tail_frames")
    return ScoreReverbPlan(config, tail)


class ReverbScoreRenderer:
    """Frame-major score adapter with fixed length known before WAV writing.

    The wrapped dry renderer owns all synthesis and scheduling. This adapter
    owns the single stereo post-mix effect and the final output statistics.
    """

    __slots__ = ("settings", "position", "frames", "dry_frames", "stats",
                 "_renderer", "_effect", "_tail_frames", "_tail_peak", "_failed")

    def __init__(self, renderer: PolyphonicRenderer, plan: ScoreReverbPlan):
        settings = renderer.settings
        if settings.channels != 2 or settings.sample_rate != plan.config.sample_rate:
            raise SynthesisError("reverb_bus requires matching stereo score geometry")
        if renderer.position != 0 or renderer.frames <= 0:
            raise SynthesisError("reverb_bus requires a fresh nonempty score renderer")
        if plan.config.wet == 0:
            raise SynthesisError("do not construct a renderer for a bypassed reverb_bus")
        tail = integer(plan.tail_frames, "reverb_bus tail_frames", 1,
                       settings.sample_rate * MAX_REVERB_SCORE_TAIL_SECONDS)
        total = renderer.frames + tail
        if total > MAX_SECONDS * settings.sample_rate:
            raise SynthesisError("reverb_bus dry duration plus tail exceeds score duration budget")
        stages = len(plan.config.comb_delays_seconds) + len(plan.config.diffuser_delays_seconds)
        if 2 * total * stages > MAX_REVERB_STAGE_FRAMES:
            raise SynthesisError("reverb_bus stage-frame work exceeds budget")
        try:
            effect = StereoReverb(plan.config)
        except (MemoryError, TypeError, ValueError) as error:
            raise SynthesisError(f"could not initialize reverb_bus: {error}") from error
        self.settings = settings
        self.position = 0
        self.frames = total
        self.dry_frames = renderer.frames
        self.stats = Statistics()
        self._renderer = renderer
        self._effect = effect
        self._tail_frames = tail
        self._tail_peak = None
        self._failed = False

    @property
    def mix_gain(self) -> float:
        """The underlying fixed voice mix gain, before this post-mix bus."""
        return self._renderer.mix_gain

    def _source_block(self, count: int) -> np.ndarray:
        needed = min(count, max(0, self.dry_frames - self.position))
        if needed == count:
            return self._renderer.render_block(needed).T
        block = np.zeros((2, count), dtype=np.float64)
        if needed:
            block[:, :needed] = self._renderer.render_block(needed).T
        return block

    def render_block(self, frames: int) -> np.ndarray:
        integer(frames, "block frames", 1, MAX_BLOCK)
        if self._failed:
            raise SynthesisError("cannot reuse renderer after reverb_bus failure")
        count = min(frames, self.frames - self.position)
        if count == 0:
            return np.empty((0, 2), dtype=np.float64)
        try:
            output = self._effect.process(self._source_block(count)).T
            completed = self.position + count
            if completed == self.frames:
                peak_bound = self._effect.remaining_tail_peak_bound()
                if peak_bound > TAIL_PEAK_LIMIT:
                    raise SynthesisError(
                        f"reverb_bus tail_frames exhausted above the {TAIL_PEAK_LIMIT:g} peak bound"
                    )
                self._tail_peak = peak_bound
        except (ArithmeticError, MemoryError, ValueError) as exc:
            self._failed = True
            if isinstance(exc, SynthesisError):
                raise
            raise SynthesisError(f"reverb_bus could not render: {exc}") from exc
        for field in _COUNTERS:
            setattr(self.stats, field, getattr(self._renderer.stats, field))
        self.stats.peak = max(self.stats.peak, float(np.max(np.abs(output))))
        self.stats.sum_squares += float(np.sum(output * output))
        self.stats.samples += output.size
        self.position = completed
        return output

    def blocks(self, block_frames: int = 4096) -> Iterator[np.ndarray]:
        integer(block_frames, "block frames", 1, MAX_BLOCK)
        while self.position < self.frames:
            yield self.render_block(block_frames)

    def post_mix_reverb_receipt(self) -> dict:
        if self._failed or self._tail_peak is None or self.position != self.frames:
            raise SynthesisError("reverb_bus receipt requires a completed render")
        return {
            "algorithm": "damped-comb-allpass-v1",
            "dry_frames": self.dry_frames,
            "tail_frames": self._tail_frames,
            "tail_peak_bound": self._tail_peak,
            "tail_peak_limit": TAIL_PEAK_LIMIT,
            "wet": self._effect.config.wet,
            "state_bytes": self._effect.state_bytes,
        }
