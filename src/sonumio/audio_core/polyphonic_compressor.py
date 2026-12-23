"""Optional bounded score adapter for the linked RMS compressor.

The upstream score renderer owns voice lifetimes, delay and reverb tails.
This stage processes their final samples without inventing a new tail or
changing any WAV writer.
"""
from __future__ import annotations

from typing import Iterator

import numpy as np

from .linked_rms_compressor import DynamicsError, LinkedRmsCompressor, LinkedRmsSettings
from .polyphonic_synthesis import MAX_BLOCK, Settings, Statistics, SynthesisError, integer

MAX_COMPRESSOR_BUS_SAMPLES = 4_000_000
_FIELDS = frozenset(("threshold_dbfs", "ratio", "attack_seconds", "release_seconds",
                     "knee_db", "bypass"))
_COUNTERS = ("started", "stolen", "dropped", "peak_active", "peak_tails")


def parse_compressor_bus(obj) -> LinkedRmsSettings | None:
    """Validate explicit controls even if bypass means no state allocation."""
    if type(obj) is not dict or obj.keys() - _FIELDS:
        raise SynthesisError("compressor_bus must be an object with supported controls")
    options = dict(obj)
    bypass = options.pop("bypass", False)
    if type(bypass) is not bool:
        raise SynthesisError("compressor_bus bypass must be a boolean")
    try:
        settings = LinkedRmsSettings(**options)
    except DynamicsError as exc:
        raise SynthesisError(f"compressor_bus: {exc}") from exc
    return None if bypass else settings


class CompressorScoreRenderer:
    """Length-preserving feed-forward score bus, after optional time effects."""

    __slots__ = ("settings", "frames", "position", "stats", "_source",
                 "_processor", "_peak_reduction_db", "_failed")

    def __init__(self, upstream, plan: LinkedRmsSettings):
        settings = getattr(upstream, "settings", None)
        frames = getattr(upstream, "frames", None)
        if (type(settings) is not Settings or type(frames) is not int or frames < 1
                or type(getattr(upstream, "position", None)) is not int
                or upstream.position != 0 or not callable(getattr(upstream, "render_block", None))):
            raise SynthesisError("compressor_bus requires a fresh nonempty score renderer")
        if frames * settings.channels > MAX_COMPRESSOR_BUS_SAMPLES:
            raise SynthesisError("compressor_bus sample work exceeds score budget")
        try:
            processor = LinkedRmsCompressor(settings.sample_rate, settings.channels, plan)
        except DynamicsError as exc:
            raise SynthesisError(f"compressor_bus: {exc}") from exc
        self.settings = settings
        self.frames = frames
        self.position = 0
        self.stats = Statistics()
        self._source = upstream
        self._processor = processor
        self._peak_reduction_db = 0.
        self._failed = False

    @property
    def mix_gain(self) -> float:
        return self._source.mix_gain

    @property
    def post_mix_reverb_receipt(self):
        # preserve the established optional receipt hook; it is None
        # when upstream has no enabled reverb.
        return getattr(self._source, "post_mix_reverb_receipt", None)

    def render_block(self, frames: int) -> np.ndarray:
        integer(frames, "block frames", 1, MAX_BLOCK)
        if self._failed:
            raise SynthesisError("cannot continue after compressor_bus failure")
        count = min(frames, self.frames - self.position)
        if not count:
            return np.empty((0, self.settings.channels), dtype=np.float64)
        try:
            raw = self._source.render_block(count)
            if (type(raw) is not np.ndarray or raw.dtype != np.float64
                    or raw.shape != (count, self.settings.channels)):
                raise SynthesisError("compressor_bus received inconsistent sample geometry")
            packet = tuple(tuple(row) for row in raw.tolist())
            result = self._processor.process(packet, start_frame=self.position)
            output = np.asarray(result.samples, dtype=np.float64)
        except (ArithmeticError, MemoryError, ValueError) as exc:
            # Upstream may already have advanced. It cannot safely replay
            # the same samples, so no further blocks can be requested.
            self._failed = True
            if isinstance(exc, SynthesisError):
                raise
            raise SynthesisError(f"compressor_bus rejected block: {exc}") from exc
        for field in _COUNTERS:
            setattr(self.stats, field, getattr(self._source.stats, field))
        self.stats.peak = max(self.stats.peak, float(np.max(np.abs(output))))
        self.stats.sum_squares += float(np.sum(output * output))
        self.stats.samples += output.size
        self._peak_reduction_db = max(self._peak_reduction_db, result.peak_gain_reduction_db)
        self.position = result.end_frame
        return output

    def blocks(self, block_frames: int = 4096) -> Iterator[np.ndarray]:
        integer(block_frames, "block frames", 1, MAX_BLOCK)
        while self.position < self.frames:
            yield self.render_block(block_frames)

    def post_mix_compressor_receipt(self) -> dict:
        """Programmatic final meter; no change to existing WAV report schema."""
        if self._failed or self.position != self.frames:
            raise SynthesisError("compressor_bus receipt requires a completed render")
        return {
            "algorithm": "linked-rms-power-v1",
            "frames": self.frames,
            "peak_gain_reduction_db": self._peak_reduction_db,
            "ending_detector_rms": self._processor.detector_rms,
        }
