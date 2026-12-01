"""Random-access offline sample voices and bounded block rendering.

Source distance is evaluated against compiled pitch segments; envelope and
controls use the absolute output frame clock. Region rendering does not need
warmup, and block sizes do not change arithmetic or voice accumulation order.
Nearest/linear interpolation is unfiltered; optional finite sinc reduces
downsampling aliases without claiming ideal bandlimiting.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Iterator, Mapping

import numpy as np

from .contracts import AudioBuffer, make_buffer
from .errors import AudioLimitError
from .sample_instrument_compile import CompiledInstrumentScore, CompiledVoice, FrameControl, PartControls, compile_instrument
from .sample_instrument_expression import FrameCurve
from .sample_instrument_model import InstrumentBank, InstrumentRenderOptions, InstrumentScore, VoiceEnvelope
from .sample_instrument_sinc import SINC_MODES, sinc_geometry, sinc_sample, _integer_path
from .sample_sequence import SequenceError, _integer
from .sample_sequence_preview import FrameRegion
from .streaming import FramePacket

MAX_INSTRUMENT_BLOCK = 16384
MAX_RENDER_BLOCKS = 250_000
MAX_RENDER_BYTES = 96 * 1024 * 1024
MAX_RENDER_WORK = 180_000_000
MAX_SIGNAL = float(np.finfo(np.float32).max)


def _held_envelope(age: np.ndarray | int, env: VoiceEnvelope) -> np.ndarray:
    """Value at an integer age while a key remains held, including boundaries."""
    x = np.asarray(age, dtype=np.float64)
    result = np.full_like(x, env.sustain, dtype=np.float64)
    decay_start = env.attack + env.hold
    if env.decay:
        offset = x - decay_start
        result = np.where((offset >= 0) & (offset < env.decay),
                          1. - (1. - env.sustain) * offset / env.decay, result)
    result = np.where(x < decay_start, 1., result)
    if env.attack:
        result = np.where(x < env.attack, x / env.attack, result)
    return result


def voice_envelope(voice: CompiledVoice, start: int, stop: int) -> np.ndarray:
    """Return exact envelope samples for a half-open subregion of a voice."""
    if type(voice) is not CompiledVoice or not voice.start <= start < stop <= voice.stop:
        raise SequenceError("envelope region lies outside compiled voice")
    env = voice.zone.envelope
    age = np.arange(start - voice.start, stop - voice.start, dtype=np.int64)
    values = _held_envelope(age, env)
    if env.release and stop > voice.release_start:
        release_age = voice.release_start - voice.start
        release_level = float(_held_envelope(release_age, env))
        offset = age - release_age
        released = release_level * (1. - np.minimum(offset, env.release) / env.release)
        values = np.where(offset >= 0, released, values)
    if voice.choke_start is not None and voice.zone.choke_fade and stop > voice.choke_start:
        fade = np.clip(1. - (np.arange(start,stop,dtype=np.float64)-voice.choke_start)/voice.zone.choke_fade, 0.,1.)
        values *= fade
    return values


def voice_distances(voice: CompiledVoice, start: int, stop: int) -> np.ndarray:
    """Evaluate accumulated fractional source positions without integrating a block."""
    if type(voice) is not CompiledVoice or not voice.start <= start < stop <= voice.stop:
        raise SequenceError("pitch region lies outside compiled voice")
    out = np.empty(stop - start, dtype=np.float64)
    count = 0
    for segment in voice.pitch:
        left, right = max(start, segment.start), min(stop, segment.stop)
        if left < right:
            if segment.log_step == 0.:
                out[left - start:right - start] = segment.origin + np.arange(
                    left - segment.start, right - segment.start, dtype=np.float64) * segment.ratio
            else:
                # The scalar geometric-sum expression is also used for
                # source-exhaustion bisection; no vector-library boundary
                # discrepancy can read past the source on a ramp.
                out[left - start:right - start] = np.fromiter(
                    (segment.distance(frame) for frame in range(left, right)), dtype=np.float64, count=right-left)
            count += right - left
    if count != stop - start:
        raise SequenceError("compiled pitch segments do not cover voice region")
    return out


def _interpolate(samples: np.ndarray, pos: np.ndarray, low: int, high: int, mode: str,
                 *, wrap_at: int | None = None) -> np.ndarray:
    """Interpolate within [low, high); optional high-end wrap for forward loops."""
    base = np.floor(pos).astype(np.intp)
    if mode == "nearest":
        indices = np.floor(pos + .5).astype(np.intp)
        if wrap_at is not None:
            indices = np.where(indices >= high, wrap_at, indices)
        return samples[:, np.clip(indices, low, high - 1)].astype(np.float64)
    fraction = pos - base
    nxt = base + 1
    if wrap_at is not None:
        nxt = np.where(nxt >= high, wrap_at, nxt)
    left = samples[:, np.clip(base, low, high - 1)].astype(np.float64)
    right = samples[:, np.clip(nxt, low, high - 1)].astype(np.float64)
    return left * (1. - fraction) + right * fraction


def _sample_voice(voice: CompiledVoice, source: AudioBuffer, distances: np.ndarray) -> np.ndarray:
    zone = voice.zone
    loop = zone.loop
    # Work in region-relative coordinates. Removing unused leading PCM and
    # shifting all zone/loop bounds cannot change fractional arithmetic.
    samples = source.samples[:, zone.start:zone.stop]
    width = zone.stop - zone.start
    if loop is None:
        if zone.reverse:
            pos = np.maximum(0, width - 1 - distances)
        else:
            pos = np.minimum(width - 1, distances)
        return _interpolate(samples, pos, 0, width, zone.interpolation)
    low, high = loop.start - zone.start, loop.stop - zone.start
    pos = distances
    if loop.mode == "pingpong":
        width = high - low - 1
        cycle = np.remainder(pos - low, 2 * width)
        reflected = low + np.minimum(cycle, 2 * width - cycle)
        pos = np.where(pos >= low, reflected, pos)
        return _interpolate(samples, pos, 0, high, zone.interpolation)
    if voice.loop_exit_distance is not None:
        # Interpolate along the exact integer playback path. At the exit
        # boundary the next sample belongs to the original post-loop tail.
        base = np.floor(distances).astype(np.int64)
        if zone.interpolation == "nearest":
            return _integer_path(source, zone, np.floor(distances+.5).astype(np.int64), voice.loop_exit_distance)
        fraction = distances - base
        left = _integer_path(source, zone, base, voice.loop_exit_distance)
        right = _integer_path(source, zone, base+1, voice.loop_exit_distance)
        return left*(1.-fraction)+right*fraction
    # Initial traversal uses the full lead-in and loop body; subsequent
    # traversals start after the already crossfaded head interval.
    fade = loop.crossfade
    period = high - low - fade
    repeated = low + fade + np.remainder(pos - high, period)
    pos = np.where(pos >= high, repeated, pos)
    if fade == 0:
        return _interpolate(samples, pos, 0, high, zone.interpolation, wrap_at=low)
    output = _interpolate(samples, pos, 0, high, zone.interpolation)
    tail = pos >= high - fade
    if tail.any():
        offset = pos[tail] - (high - fade)
        head = _interpolate(samples, low + offset, low, high, zone.interpolation)
        alpha = offset / fade
        output[:, tail] = output[:, tail] * (1. - alpha) + head * alpha
    return output


def _control_values(control: FrameControl, start: int, stop: int) -> np.ndarray:
    frames = np.arange(start, stop, dtype=np.int64)
    indices = np.searchsorted(control.frames, frames, side="right") - 1
    return np.asarray(control.values, dtype=np.float64)[indices]


def _pan_voice(signal: np.ndarray, base_pan: float, pan: FrameControl, start: int,
               stop: int, channels: int) -> np.ndarray:
    if channels == 1:
        return signal
    result = np.empty((2, stop - start), dtype=np.float64)
    # Scalar trig per exact control interval is stable across block sizes.
    boundaries = (start, *pan.boundaries(start, stop), stop)
    for left, right in zip(boundaries, boundaries[1:]):
        value = min(1., max(-1., base_pan + pan.value_at(left)))
        sl = slice(left - start, right - start)
        if signal.shape[0] == 1:
            angle = (value + 1.) * math.pi / 4.
            # Endpoints are exact rather than tiny cos(pi/2) residue.
            gains = (0. if value == 1. else math.cos(angle), 0. if value == -1. else math.sin(angle))
            result[0, sl] = signal[0, sl] * gains[0]
            result[1, sl] = signal[0, sl] * gains[1]
        else:
            # Stereo samples preserve their original center image; balance
            # attenuates only the opposite channel, with no hidden crossfeed.
            result[0, sl] = signal[0, sl] * (1. - max(0., value))
            result[1, sl] = signal[1, sl] * (1. + min(0., value))
    return result


def _curve_pan(signal: np.ndarray, base_pan: float, part_pan: FrameControl, local_pan: FrameCurve,
               start: int, stop: int) -> np.ndarray:
    pan = np.clip(base_pan + _control_values(part_pan, start, stop) + local_pan.sample(start, stop), -1., 1.)
    if signal.shape[0] == 1:
        # Scalar trig uses the same definition regardless of NumPy SIMD
        # partition choices, and enforces the exact hard-pan endpoints.
        left = np.fromiter((0. if value == 1. else math.cos((value+1.)*math.pi/4.) for value in pan),
                           dtype=np.float64, count=stop-start)
        right = np.fromiter((0. if value == -1. else math.sin((value+1.)*math.pi/4.) for value in pan),
                            dtype=np.float64, count=stop-start)
        return np.stack((signal[0]*left,signal[0]*right))
    return signal * np.stack((1.-np.maximum(0.,pan),1.+np.minimum(0.,pan)))


def render_voice(voice: CompiledVoice, source: AudioBuffer, controls: PartControls,
                 start: int, stop: int, channels: int) -> np.ndarray:
    if not isinstance(source, AudioBuffer) or type(controls) is not PartControls:
        raise SequenceError("expected bound PCM source and part controls")
    _integer(channels, "voice output channels", 1, 2)
    _integer(start, "voice region start", voice.start, voice.stop - 1)
    _integer(stop, "voice region stop", start + 1, voice.stop)
    if stop - start > MAX_INSTRUMENT_BLOCK:
        raise AudioLimitError("voice block exceeds rendering cap")
    if source.channels > channels or voice.zone.stop > source.frames:
        raise SequenceError("source geometry differs from compiled voice")
    distances = voice_distances(voice, start, stop)
    if voice.zone.interpolation in SINC_MODES:
        values = np.empty((source.channels, stop - start), dtype=np.float64)
        for segment in voice.pitch:
            left, right = max(start, segment.start), min(stop, segment.stop)
            if left < right:
                sl = slice(left - start, right - start)
                values[:, sl] = sinc_sample(source, voice.zone, distances[sl], segment.maximum_ratio, exit_distance=voice.loop_exit_distance)
    else:
        values = _sample_voice(voice, source, distances)
    amp = voice_envelope(voice, start, stop) * _control_values(controls.expression, start, stop) * voice.gain
    if voice.curves.gain is not None:
        amp *= voice.curves.gain.sample(start, stop)
    values *= amp
    if voice.curves.pan is None or channels == 1:
        return _pan_voice(values, voice.pan, controls.pan, start, stop, channels)
    return _curve_pan(values, voice.pan, controls.pan, voice.curves.pan, start, stop)


def _to_pcm(data: np.ndarray) -> np.ndarray:
    if not np.isfinite(data).all() or np.max(np.abs(data)) > MAX_SIGNAL:
        raise AudioLimitError("instrument mix exceeds finite float32 range")
    return data.astype(np.float32)


@dataclass(frozen=True, slots=True)
class InstrumentBlock:
    master: FramePacket
    parts: Mapping[str, FramePacket]


@dataclass(frozen=True, slots=True)
class InstrumentRenderResult:
    audio: AudioBuffer
    parts: Mapping[str, AudioBuffer]
    compiled: CompiledInstrumentScore
    region: FrameRegion

    def summary(self) -> dict:
        def measure(audio: AudioBuffer) -> dict:
            values = audio.samples.astype(np.float64)
            return {"peak": float(np.max(np.abs(values))), "rms": float(np.sqrt(np.mean(values ** 2))),
                    "overrange_samples": int(np.count_nonzero(np.abs(values) > 1))}
        return {**self.compiled.summary(), "region": [self.region.start, self.region.stop],
                "master": measure(self.audio), "parts": {name: measure(audio) for name, audio in self.parts.items()},
                "source_verified": True, "clipping_applied": False}


class PreparedInstrument:
    """Verify immutable source identities and compile once for repeatable renders."""

    def __init__(self, bank: InstrumentBank, score: InstrumentScore, sources: Mapping[str, AudioBuffer],
                 options: InstrumentRenderOptions = InstrumentRenderOptions()):
        self.compiled = compile_instrument(bank, score, options)
        self.sources = MappingProxyType(bank.bind(sources))
        self.bank = bank
        self.score = score
        self.options = options
        self.part_names = tuple(sorted(part.name for part in score.parts))

    def _estimate(self, region: FrameRegion | None, block_frames: int,
                  retain_parts: tuple[str, ...]) -> tuple[FrameRegion, int]:
        if region is None:
            region = FrameRegion(0, self.compiled.frames)
        if type(region) is not FrameRegion or region.stop > self.compiled.frames:
            raise SequenceError("instrument region exceeds score")
        _integer(block_frames, "instrument block frames", 1, MAX_INSTRUMENT_BLOCK)
        if (type(retain_parts) is not tuple or any(type(name) is not str for name in retain_parts)
                or len(set(retain_parts)) != len(retain_parts) or set(retain_parts) - set(self.part_names)):
            raise SequenceError("invalid retained instrument part names")
        blocks = (region.frames + block_frames - 1) // block_frames
        if blocks > MAX_RENDER_BLOCKS:
            raise AudioLimitError("instrument block count exceeds work budget")
        overlap = 0
        for voice in self.compiled.voices:
            left, right = max(voice.start, region.start), min(voice.stop, region.stop)
            if left < right:
                voice_blocks = (right - 1 - region.start) // block_frames - (left - region.start) // block_frames + 1
                # Each active block examines compiled pitch/control boundaries;
                # include a conservative bound on this repeated metadata work.
                controls = self.compiled.controls[voice.part]
                overhead = len(voice.pitch) + len(controls.expression.frames) + len(controls.pan.frames) + voice.curves.point_count
                overlap += (right - left) * self.compiled.channels + voice_blocks * overhead
                if voice.zone.interpolation in SINC_MODES:
                    overlap += sum(max(0, min(right, segment.stop) - max(left, segment.start))
                                   * sinc_geometry(voice.zone.interpolation, segment.maximum_ratio).taps
                                   * self.sources[voice.source].channels for segment in voice.pitch)
        work = overlap + region.frames * self.compiled.channels * (1 + len(self.part_names)) + len(self.compiled.voices) + blocks
        if work > MAX_RENDER_WORK:
            raise AudioLimitError("instrument render exceeds arithmetic work budget")
        return region, work

    def _preflight(self, region: FrameRegion | None, block_frames: int,
                   retain_parts: tuple[str, ...]) -> FrameRegion:
        return self._estimate(region, block_frames, retain_parts)[0]

    def estimate_work(self, region: FrameRegion | None = None, *, block_frames: int = 4096,
                      retain_parts: tuple[str, ...] = ()) -> int:
        """Conservative arithmetic and repeated metadata work units."""
        return self._estimate(region, block_frames, retain_parts)[1]

    def iter_blocks(self, region: FrameRegion | None = None, *, block_frames: int = 4096,
                    retain_parts: tuple[str, ...] = ()) -> Iterator[InstrumentBlock]:
        region = self._preflight(region, block_frames, retain_parts)
        voices = self.compiled.voices
        channels = self.compiled.channels
        rate = self.compiled.sample_rate
        active: list[CompiledVoice] = []
        index = 0
        for start in range(region.start, region.stop, block_frames):
            stop = min(start + block_frames, region.stop)
            active = [voice for voice in active if voice.stop > start]
            while index < len(voices) and voices[index].start < stop:
                voice = voices[index]
                if voice.stop > start:
                    active.append(voice)
                index += 1
            mixes: dict[str, np.ndarray] = {}
            for voice in active:
                left, right = max(start, voice.start), min(stop, voice.stop)
                if left >= right:
                    continue
                if voice.part not in mixes:
                    mixes[voice.part] = np.zeros((channels, stop - start), dtype=np.float64)
                mixes[voice.part][:, left - start:right - start] += render_voice(
                    voice, self.sources[voice.source], self.compiled.controls[voice.part], left, right, channels)
            master = np.zeros((channels, stop - start), dtype=np.float64)
            for name in self.part_names:
                if name in mixes:
                    master += mixes[name]
            master *= self.options.master_gain
            stems = {}
            for name in retain_parts:
                data = mixes.get(name)
                if data is None:
                    data = np.zeros((channels, stop - start), dtype=np.float64)
                stems[name] = FramePacket(rate, start, _to_pcm(data))
            yield InstrumentBlock(FramePacket(rate, start, _to_pcm(master)), MappingProxyType(stems))

    def render(self, region: FrameRegion | None = None, *, block_frames: int = 4096,
               retain_parts: tuple[str, ...] = ()) -> InstrumentRenderResult:
        region = self._preflight(region, block_frames, retain_parts)
        channels = self.compiled.channels
        if (len(retain_parts) + 1) * channels * region.frames * 4 > MAX_RENDER_BYTES:
            raise AudioLimitError("materialized instrument stems exceed PCM budget; stream instead")
        master = np.empty((channels, region.frames), dtype=np.float32)
        parts = {name: np.empty_like(master) for name in retain_parts}
        for block in self.iter_blocks(region, block_frames=block_frames, retain_parts=retain_parts):
            start = block.master.start_frame - region.start
            stop = start + block.master.frames
            master[:, start:stop] = block.master.samples
            for name, packet in block.parts.items():
                parts[name][:, start:stop] = packet.samples
        rate = self.compiled.sample_rate
        audio = make_buffer(master, rate, source_note="offline pitched sample instrument")
        retained = {name: make_buffer(values, rate, source_note="offline instrument part") for name, values in parts.items()}
        return InstrumentRenderResult(audio, MappingProxyType(retained), self.compiled, region)
