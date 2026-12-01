"""Bounded causal inserts for the offline sequencer mixing graph.

All state belongs to a single rendering session. Processing contiguous blocks
is equivalent to processing their concatenation; effect parameters and channel
geometry are immutable for the life of a processor. There is no device I/O,
implicit clipping, lookahead, automatic latency compensation or neural model.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TypeAlias

import numpy as np

from .contracts import check_rate
from .sample_mix_biquad import BiquadInsert, BiquadState, design_biquad
from .sample_mix_dynamics import NoiseGate, SoftSaturation, StereoWidth, GateState, adjust_width, saturate
from .sample_mix_modulation import (MODULATION_TYPES, ModulatedDelayInsert, RingModInsert, TremoloInsert,
    ModulationState, modulation_cost, validate_modulation)
from .sample_mix_room import RoomInsert, RoomState, room_cost, validate_room
from .sample_mix_convolution import ConvolutionInsert, ConvolutionState, convolution_cost
from .sample_mix_latency import (LATENCY_TYPES, LatencyDelayInsert, LookaheadLimiterInsert, DelayState, LimiterState, latency_cost)
from .errors import AudioLimitError
from .sample_sequence import SequenceError, _integer, _label, _number
from .sample_sequence_preview import FrameRegion, GainCurve

MAX_DELAY_FRAMES = 384_000
MAX_FIR_TAPS = 256
MAX_EFFECT_BLOCK = 65_536
MAX_EFFECTS = 8
MAX_SIGNAL_MAGNITUDE = 1e12


@dataclass(frozen=True, slots=True)
class GainInsert:
    gain: float = 1.
    curve: GainCurve | None = None

    def __post_init__(self) -> None:
        _number(self.gain, "insert gain", 0, 4)
        if self.curve is not None and type(self.curve) is not GainCurve:
            raise SequenceError("expected absolute-clock gain curve")


@dataclass(frozen=True, slots=True)
class StereoBalance:
    """Attenuate the opposite channel; center is exact unity on both."""
    balance: float = 0.

    def __post_init__(self) -> None:
        _number(self.balance, "stereo balance", -1, 1)


@dataclass(frozen=True, slots=True)
class ChannelMatrix:
    """Explicit same-topology 1x1 or 2x2 linear mixing matrix."""
    rows: tuple[tuple[float, ...], ...]

    def __post_init__(self) -> None:
        if type(self.rows) is not tuple or len(self.rows) not in (1, 2):
            raise SequenceError("matrix must be mono or stereo square")
        for row in self.rows:
            if type(row) is not tuple or len(row) != len(self.rows):
                raise SequenceError("matrix must be square")
            for coefficient in row:
                _number(coefficient, "matrix coefficient", -2, 2)
            if sum(abs(v) for v in row) > 4:
                raise SequenceError("matrix row gain exceeds bound")


@dataclass(frozen=True, slots=True)
class FIRInsert:
    """Causal, same-channel direct convolution; no implicit normalization."""
    taps: tuple[float, ...]

    def __post_init__(self) -> None:
        if type(self.taps) is not tuple or not 1 <= len(self.taps) <= MAX_FIR_TAPS:
            raise SequenceError("expected bounded FIR tap tuple")
        for tap in self.taps:
            _number(tap, "FIR coefficient", -4, 4)
        if sum(abs(tap) for tap in self.taps) > 8:
            raise SequenceError("FIR absolute coefficient sum exceeds bound")


@dataclass(frozen=True, slots=True)
class DelayInsert:
    """Integer-frame feedforward/feedback delay with independent channels.

    At frame n: delayed = state[n % frames]; state = input + feedback*delayed;
    output = dry*input + wet*delayed. Feedback is strictly stable (< 1).
    """
    frames: int
    dry: float = 1.
    wet: float = .5
    feedback: float = 0.

    def __post_init__(self) -> None:
        _integer(self.frames, "delay frames", 1, MAX_DELAY_FRAMES)
        _number(self.dry, "delay dry", 0, 2)
        _number(self.wet, "delay wet", 0, 2)
        _number(self.feedback, "delay feedback", -.95, .95)


@dataclass(frozen=True, slots=True)
class PeakCompressor:
    """Linked peak detector with exponential attack/release, hard knee.

    Threshold is linear sample amplitude. The gain computer uses a static
    above-threshold power law. This is not a true-peak limiter or LUFS meter.
    """
    threshold: float = .5
    ratio: float = 4.
    attack_ms: float = 5.
    release_ms: float = 80.
    makeup: float = 1.

    def __post_init__(self) -> None:
        _number(self.threshold, "compressor threshold", 1e-5, 1)
        _number(self.ratio, "compressor ratio", 1, 40)
        _number(self.attack_ms, "compressor attack", 0, 5000)
        _number(self.release_ms, "compressor release", 0, 10000)
        _number(self.makeup, "compressor makeup", 0, 4)


@dataclass(frozen=True, slots=True)
class OnePoleFilter:
    """Causal exponential low-pass or complementary high-pass filter.

    The coefficient derives from an analog-style time constant, not an exact
    digital -3 dB specification. Cutoff must be below Nyquist at preparation.
    """
    cutoff_hz: float
    mode: str = "lowpass"

    def __post_init__(self) -> None:
        _number(self.cutoff_hz, "one-pole cutoff", 1, 96000)
        if self.mode not in ("lowpass", "highpass"):
            raise SequenceError("expected lowpass or highpass")


@dataclass(frozen=True, slots=True)
class KeyedCompressor:
    """Use another node's explicit pre/post-fader PCM as the peak detector.

    The graph establishes causal block dependencies; the key is never
    mixed into this insert's output. The config's makeup still applies.
    """
    key_node: str
    config: PeakCompressor = PeakCompressor()
    key_tap: str = "post"

    def __post_init__(self) -> None:
        _label(self.key_node, "compressor key node")
        if type(self.config) is not PeakCompressor or self.key_tap not in ("pre", "post"):
            raise SequenceError("invalid compressor key configuration")


@dataclass(frozen=True, slots=True)
class KeyedGate:
    """Gate the input according to an independent linked-channel key."""
    key_node: str
    config: NoiseGate = NoiseGate()
    key_tap: str = "post"

    def __post_init__(self) -> None:
        _label(self.key_node, "gate key node")
        if type(self.config) is not NoiseGate or self.key_tap not in ("pre", "post"):
            raise SequenceError("invalid gate key configuration")


KEYED_TYPES = (KeyedCompressor, KeyedGate)


Insert: TypeAlias = GainInsert | StereoBalance | ChannelMatrix | FIRInsert | DelayInsert | PeakCompressor | OnePoleFilter | BiquadInsert | NoiseGate | SoftSaturation | StereoWidth | KeyedCompressor | KeyedGate | TremoloInsert | RingModInsert | ModulatedDelayInsert | RoomInsert | ConvolutionInsert | LatencyDelayInsert | LookaheadLimiterInsert
INSERT_TYPES = (GainInsert, StereoBalance, ChannelMatrix, FIRInsert, DelayInsert, PeakCompressor, OnePoleFilter,
                BiquadInsert, NoiseGate, SoftSaturation, StereoWidth, *KEYED_TYPES, *MODULATION_TYPES, RoomInsert, ConvolutionInsert, *LATENCY_TYPES)


def validate_insert(insert: Insert, channels: int, rate: int) -> None:
    if type(insert) not in INSERT_TYPES:
        raise SequenceError("unsupported mixer insert")
    _integer(channels, "mixer channels", 1, 2)
    check_rate(rate)
    if type(insert) in (StereoBalance, StereoWidth) and channels != 2:
        raise SequenceError("stereo processing requires two channels")
    if type(insert) is ChannelMatrix and len(insert.rows) != channels:
        raise SequenceError("matrix does not match mixer channels")
    if type(insert) is OnePoleFilter and insert.cutoff_hz >= rate / 2:
        raise SequenceError("filter cutoff must be below Nyquist")
    if type(insert) is BiquadInsert:
        design_biquad(insert, rate)
    if type(insert) in MODULATION_TYPES:
        validate_modulation(insert, channels, rate)
    if type(insert) is RoomInsert:
        validate_room(insert, channels, rate)


def insert_cost(insert: Insert, channels: int) -> tuple[int, int]:
    """Return conservative state bytes and arithmetic work units per frame."""
    if type(insert) in LATENCY_TYPES:
        return latency_cost(insert, channels)
    if type(insert) is ConvolutionInsert:
        return convolution_cost(insert, channels)
    if type(insert) is RoomInsert:
        return room_cost(insert, channels)
    if type(insert) in MODULATION_TYPES:
        return modulation_cost(insert, channels)
    if type(insert) is FIRInsert:
        return channels * (len(insert.taps) - 1) * 8, channels * len(insert.taps) * 2
    if type(insert) is DelayInsert:
        return channels * insert.frames * 8, channels * 8
    if type(insert) in KEYED_TYPES:
        return insert_cost(insert.config, channels)
    if type(insert) is PeakCompressor:
        return 8, channels * 16 + 20
    if type(insert) is OnePoleFilter:
        return channels * 8, channels * 6
    if type(insert) is BiquadInsert:
        return channels * 16, channels * 12
    if type(insert) is NoiseGate:
        return 32, channels * 4 + 16
    if type(insert) is SoftSaturation:
        return 0, channels * 16
    if type(insert) is StereoWidth:
        return 0, 12
    if type(insert) is ChannelMatrix:
        return 0, channels * channels * 2
    return 0, channels * 4


def check_signal(samples: np.ndarray, channels: int) -> None:
    if (not isinstance(samples, np.ndarray) or samples.dtype != np.float64
            or samples.ndim != 2 or samples.shape[0] != channels
            or not 1 <= samples.shape[1] <= MAX_EFFECT_BLOCK):
        raise SequenceError("expected bounded channel-first float64 mixer block")
    if not np.isfinite(samples).all() or np.max(np.abs(samples)) > MAX_SIGNAL_MAGNITUDE:
        raise AudioLimitError("mixer signal exceeds finite working range")


class InsertProcessor:
    """One causal insert; a failed block invalidates the processor.

    Reject skipped or repeated frames to prevent accidental state reuse.
    The caller retains ownership of input samples. No external RNG is used.
    """
    __slots__ = ("insert", "channels", "rate", "position", "_history", "_cursor", "_envelope", "_failed", "_extra")

    def __init__(self, insert: Insert, channels: int, rate: int) -> None:
        validate_insert(insert, channels, rate)
        self.insert = insert
        self.channels = channels
        self.rate = rate
        self.position = 0
        self._cursor = 0
        self._envelope = 0.
        self._failed = False
        width = (len(insert.taps) - 1 if type(insert) is FIRInsert else
                 insert.frames if type(insert) is DelayInsert else
                 1 if type(insert) is OnePoleFilter else 0)
        self._history = np.zeros((channels, width), dtype=np.float64)
        self._extra = (BiquadState(design_biquad(insert, rate), channels) if type(insert) is BiquadInsert
                       else GateState(insert, rate) if type(insert) is NoiseGate
                       else GateState(insert.config, rate) if type(insert) is KeyedGate
                       else ModulationState(insert, channels, rate) if type(insert) in MODULATION_TYPES
                       else RoomState(insert, channels, rate) if type(insert) is RoomInsert
                       else ConvolutionState(insert, channels, rate) if type(insert) is ConvolutionInsert
                       else DelayState(insert.frames, channels) if type(insert) is LatencyDelayInsert
                       else LimiterState(insert, channels, rate) if type(insert) is LookaheadLimiterInsert else None)

    def process(self, samples: np.ndarray, start_frame: int, *, detector: np.ndarray | None = None) -> np.ndarray:
        if self._failed:
            raise SequenceError("insert is invalid after a failed block")
        _integer(start_frame, "insert start frame", 0, 120 * 192000 - 1)
        if start_frame != self.position:
            raise SequenceError("insert requires contiguous blocks beginning at zero")
        check_signal(samples, self.channels)
        if type(self.insert) in KEYED_TYPES:
            check_signal(detector, self.channels)
            if detector.shape != samples.shape:
                raise SequenceError("key detector geometry differs from input")
        elif detector is not None:
            raise SequenceError("detector supplied to non-keyed insert")
        stop = start_frame + samples.shape[1]
        if stop > 120 * self.rate:
            raise AudioLimitError("insert exceeds offline clock duration")
        try:
            result = self._apply(samples, start_frame, stop, detector)
            check_signal(result, self.channels)
        except Exception:
            self._failed = True
            raise
        self.position = stop
        return result

    def _apply(self, samples: np.ndarray, start: int, stop: int, detector: np.ndarray | None) -> np.ndarray:
        insert = self.insert
        if type(insert) in (RoomInsert, ConvolutionInsert, *LATENCY_TYPES):
            return self._extra.process(samples)
        if type(insert) in MODULATION_TYPES:
            return self._extra.process(samples, start)
        if type(insert) is GainInsert:
            result = samples * insert.gain
            if insert.curve is not None:
                result *= insert.curve.values(FrameRegion(start, stop))[None, :]
            return result
        if type(insert) is StereoBalance:
            left = 1 - max(0., insert.balance)
            right = 1 + min(0., insert.balance)
            return samples * np.array([[left], [right]], dtype=np.float64)
        if type(insert) is ChannelMatrix:
            output = np.zeros_like(samples)
            for dest, row in enumerate(insert.rows):
                for source, coefficient in enumerate(row):
                    output[dest] += coefficient * samples[source]
            return output
        if type(insert) is FIRInsert:
            return self._fir(samples, insert)
        if type(insert) is DelayInsert:
            return self._delay(samples, insert)
        if type(insert) is PeakCompressor:
            return self._compress(samples, insert)
        if type(insert) is KeyedCompressor:
            return self._compress(samples, insert.config, detector)
        if type(insert) is KeyedGate:
            return self._extra.process(samples, detector)
        if type(insert) is OnePoleFilter:
            return self._filter(samples, insert)
        if type(insert) in (BiquadInsert, NoiseGate):
            return self._extra.process(samples)
        if type(insert) is SoftSaturation:
            return saturate(samples, insert)
        if type(insert) is StereoWidth:
            return adjust_width(samples, insert)
        raise SequenceError("unknown insert")

    def _fir(self, samples: np.ndarray, insert: FIRInsert) -> np.ndarray:
        width = len(insert.taps) - 1
        frames = samples.shape[1]
        padded = np.concatenate((self._history, samples), axis=1)
        output = np.zeros_like(samples)
        # Fixed tap order gives identical per-sample summation regardless of
        # how the caller partitions a signal into blocks.
        for index, tap in enumerate(insert.taps):
            output += tap * padded[:, width - index:width - index + frames]
        if width:
            self._history[:, :] = padded[:, -width:]
        return output

    def _delay(self, samples: np.ndarray, insert: DelayInsert) -> np.ndarray:
        output = np.empty_like(samples)
        cursor = self._cursor
        # Split at ring wrap. A contiguous segment cannot depend on any
        # writes within that segment, so feedback remains causal.
        begin = 0
        while begin < samples.shape[1]:
            length = min(insert.frames - cursor, samples.shape[1] - begin)
            delayed = self._history[:, cursor:cursor + length]
            current = samples[:, begin:begin + length]
            output[:, begin:begin + length] = insert.dry * current + insert.wet * delayed
            delayed[:] = current + insert.feedback * delayed
            cursor = (cursor + length) % insert.frames
            begin += length
        self._cursor = cursor
        return output

    def _compress(self, samples: np.ndarray, insert: PeakCompressor, detector: np.ndarray | None = None) -> np.ndarray:
        attack = _smoothing(insert.attack_ms, self.rate)
        release = _smoothing(insert.release_ms, self.rate)
        envelope = self._envelope
        gains = np.empty(samples.shape[1], dtype=np.float64)
        power = 1 / insert.ratio - 1
        key = samples if detector is None else detector
        for index, peak in enumerate(np.max(np.abs(key), axis=0)):
            peak = float(peak)
            coefficient = attack if peak > envelope else release
            envelope = coefficient * envelope + (1 - coefficient) * peak
            gain = (envelope / insert.threshold) ** power if envelope > insert.threshold else 1.
            gains[index] = gain * insert.makeup
        self._envelope = envelope
        return samples * gains[None, :]

    def _filter(self, samples: np.ndarray, insert: OnePoleFilter) -> np.ndarray:
        coefficient = math.exp(-2 * math.pi * insert.cutoff_hz / self.rate)
        output = np.empty_like(samples)
        for channel in range(self.channels):
            state = float(self._history[channel, 0])
            for index, sample in enumerate(samples[channel]):
                sample = float(sample)
                state = coefficient * state + (1 - coefficient) * sample
                output[channel, index] = state if insert.mode == "lowpass" else sample - state
            self._history[channel, 0] = state
        return output


def _smoothing(milliseconds: float, rate: int) -> float:
    return 0. if milliseconds == 0 else math.exp(-1000 / (milliseconds * rate))
