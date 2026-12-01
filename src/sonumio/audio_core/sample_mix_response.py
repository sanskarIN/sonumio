"""Analytic frequency response of linear, time-invariant mixer graphs.

Each response maps a single input track's channel vector to a selected
post-fader output node. Parallel paths are added as complex amplitudes, so
cancellation and phase shifts are preserved. Nonlinear or time-varying
inserts are rejected, even when an edge would make them inaudible. The
report does not approximate a compressor or gate by a fixed linear filter.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .contracts import check_rate
from .errors import AudioLimitError
from .sample_mix_biquad import BiquadInsert, design_biquad
from .sample_mix_dynamics import NoiseGate, SoftSaturation, StereoWidth
from .sample_mix_effects import (
    ChannelMatrix, DelayInsert, FIRInsert, GainInsert, OnePoleFilter,
    PeakCompressor, StereoBalance, KeyedCompressor, KeyedGate, validate_insert,
)
from .sample_mix_modulation import MODULATION_TYPES, modulation_response
from .sample_mix_room import RoomInsert, room_response
from .sample_mix_convolution import ConvolutionInsert, convolution_response
from .sample_mix_latency import LatencyDelayInsert
from .sample_mix_graph import MixGraph
from .sample_sequence import SequenceError, _integer, _number

MAX_FREQUENCIES = 2048
MAX_OUTPUT_NODES = 16
MAX_RESPONSE_VALUES = 262144
MAX_RESPONSE_WORK = 8_000_000
PHASE_EPSILON = 1e-12


def _frequencies(values: tuple[float, ...], rate: int) -> np.ndarray:
    check_rate(rate)
    if type(values) is not tuple or not 1 <= len(values) <= MAX_FREQUENCIES:
        raise SequenceError("expected bounded frequency tuple")
    result = np.array([_number(f, "response frequency", 0, rate / 2) for f in values], dtype=np.float64)
    if np.any(result[1:] <= result[:-1]):
        raise SequenceError("response frequencies must strictly increase")
    return result


def frequency_grid(rate: int, count: int, *, minimum_hz: float = 20., maximum_hz: float | None = None,
                   spacing: str = "log") -> tuple[float, ...]:
    check_rate(rate)
    _integer(count, "response frequency count", 2, MAX_FREQUENCIES)
    maximum = rate / 2 if maximum_hz is None else maximum_hz
    low = _number(minimum_hz, "minimum response frequency", 0, rate / 2)
    high = _number(maximum, "maximum response frequency", 0, rate / 2)
    if high <= low:
        raise SequenceError("response frequency bounds must increase")
    if spacing == "log" and low > 0:
        values = np.geomspace(low, high, count)
    elif spacing == "linear":
        values = np.linspace(low, high, count)
    else:
        raise SequenceError("log grid requires positive lower frequency; unknown spacing")
    values[0], values[-1] = low, high
    result = tuple(map(float, values))
    _frequencies(result, rate)
    return result


def _identity(count: int, channels: int) -> np.ndarray:
    return np.broadcast_to(np.eye(channels, dtype=np.complex128), (count, channels, channels)).copy()


def _static_curve(curve) -> float:
    if curve is None:
        return 1.
    values = {point.gain for point in curve.points}
    if len(values) != 1:
        raise SequenceError("time-varying gain has no static frequency response")
    return float(next(iter(values)))


def insert_response(insert, frequencies: np.ndarray, channels: int, rate: int) -> np.ndarray:
    """Complex response array shaped (frequency, output, input)."""
    validate_insert(insert, channels, rate)
    if not isinstance(frequencies, np.ndarray) or frequencies.ndim != 1:
        raise SequenceError("expected one-dimensional frequency array")
    frequencies = _frequencies(tuple(frequencies.tolist()), rate)
    identity = _identity(len(frequencies), channels)
    z = np.exp(-2j * np.pi * frequencies / rate)
    if type(insert) is LatencyDelayInsert:
        return identity * np.exp(-2j * np.pi * frequencies * insert.frames / rate)[:, None, None]
    if type(insert) is ConvolutionInsert:
        return convolution_response(insert, frequencies, channels, rate)
    if type(insert) is RoomInsert:
        return room_response(insert, frequencies, channels, rate)
    if type(insert) in MODULATION_TYPES:
        return modulation_response(insert, frequencies, channels, rate)
    if type(insert) is GainInsert:
        return identity * (insert.gain * _static_curve(insert.curve))
    if type(insert) is StereoBalance:
        return identity * np.array([1 - max(0., insert.balance), 1 + min(0., insert.balance)])[None, :, None]
    if type(insert) is ChannelMatrix:
        return np.broadcast_to(np.asarray(insert.rows, dtype=np.complex128), identity.shape).copy()
    if type(insert) is StereoWidth:
        same, cross = (1 + insert.width) / 2, (1 - insert.width) / 2
        return np.broadcast_to(np.array([[same,cross],[cross,same]], dtype=np.complex128), identity.shape).copy()
    if type(insert) is FIRInsert:
        response = np.zeros_like(z)
        for tap, coefficient in enumerate(insert.taps):
            response += coefficient * np.exp(-2j * np.pi * frequencies * tap / rate)
    elif type(insert) is DelayInsert:
        delayed = np.exp(-2j * np.pi * frequencies * insert.frames / rate)
        response = insert.dry + insert.wet * delayed / (1 - insert.feedback * delayed)
    elif type(insert) is OnePoleFilter:
        coefficient = math.exp(-2 * math.pi * insert.cutoff_hz / rate)
        response = (1 - coefficient) / (1 - coefficient * z)
        if insert.mode == "highpass":
            response = 1 - response
    elif type(insert) is BiquadInsert:
        response = design_biquad(insert, rate).response(frequencies, rate)
    elif type(insert) is PeakCompressor and insert.ratio == 1:
        return identity * insert.makeup
    elif type(insert) is KeyedCompressor and insert.config.ratio == 1:
        return identity * insert.config.makeup
    elif type(insert) is KeyedGate and insert.config.floor == 1:
        return identity
    elif type(insert) is NoiseGate and insert.floor == 1:
        return identity
    elif type(insert) is SoftSaturation and insert.mix == 0:
        return identity
    else:
        raise SequenceError("nonlinear insert has no static frequency response")
    return identity * response[:, None, None]


@dataclass(frozen=True, slots=True)
class ResponsePlan:
    frequencies_hz: tuple[float, ...]
    outputs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        # Sample-rate-specific Nyquist validation is deferred to analysis.
        _frequencies(self.frequencies_hz, 192000)
        if (type(self.outputs) is not tuple or len(self.outputs) > MAX_OUTPUT_NODES
                or any(type(name) is not str for name in self.outputs)
                or len(set(self.outputs)) != len(self.outputs)):
            raise SequenceError("expected unique bounded response outputs")


@dataclass(frozen=True, slots=True)
class TransferResponse:
    track: str
    output: str
    # Immutable complex samples: frequency then output then input channel.
    values: tuple[tuple[tuple[complex, ...], ...], ...]

    def as_dict(self) -> dict:
        array = np.array(self.values, dtype=np.complex128)
        magnitude = np.abs(array)
        # Exact and near cancellation has undefined phase and unbounded
        # negative decibel magnitude. Use JSON null, not NaN or infinity.
        points = []
        for index in range(array.shape[0]):
            rows = []
            for out in range(array.shape[1]):
                row = []
                for inp in range(array.shape[2]):
                    value = complex(array[index, out, inp])
                    amplitude = float(magnitude[index, out, inp])
                    row.append({"real": value.real, "imag": value.imag, "magnitude": amplitude,
                                "magnitude_db": 20 * math.log10(amplitude) if amplitude > 0 else None,
                                "phase_rad": math.atan2(value.imag, value.real) if amplitude > PHASE_EPSILON else None})
                rows.append(row)
            points.append(rows)
        return {"track": self.track, "output": self.output, "values": points}


@dataclass(frozen=True, slots=True)
class GraphResponse:
    sample_rate: int
    channels: int
    frequencies_hz: tuple[float, ...]
    outputs: tuple[str, ...]
    transfers: tuple[TransferResponse, ...]

    def as_dict(self) -> dict:
        return {"protocol": "sonumio-linear-graph-response-v1", "sample_rate": self.sample_rate,
                "channels": self.channels, "frequencies_hz": self.frequencies_hz,
                "outputs": self.outputs, "transfers": [entry.as_dict() for entry in self.transfers],
                "channel_order": "output,input", "phase_epsilon": PHASE_EPSILON,
                "source_audio_analyzed": False, "latency_compensated": False,
                "perceptual_quality_measured": False}


def analyze_graph_response(graph: MixGraph, plan: ResponsePlan, channels: int, rate: int) -> GraphResponse:
    if type(graph) is not MixGraph or type(plan) is not ResponsePlan:
        raise SequenceError("expected graph and response plan")
    _integer(channels, "response channels", 1, 2)
    frequencies = _frequencies(plan.frequencies_hz, rate)
    count = len(frequencies)
    tracks = graph.track_names
    outputs = plan.outputs or (graph.master,)
    nodes = {node.name: node for node in graph.nodes}
    if set(outputs) - set(nodes):
        raise SequenceError("unknown graph response output")
    if count * channels * channels * len(tracks) * len(outputs) > MAX_RESPONSE_VALUES:
        raise AudioLimitError("graph response result exceeds value budget")
    # A node's transfer matrix is built once, then reused for every input.
    cost = count * channels ** 3 * (len(tracks) * (len(graph.edges) + len(nodes))
                                     + sum(len(n.inserts) for n in graph.nodes))
    cost += count * sum(len(insert.taps) for node in graph.nodes for insert in node.inserts if type(insert) in (FIRInsert, ConvolutionInsert))
    cost += count * channels * 128 * sum(type(insert) is RoomInsert for node in graph.nodes for insert in node.inserts)
    if cost > MAX_RESPONSE_WORK:
        raise AudioLimitError("graph response exceeds work budget")
    order = graph.topological_order()
    incoming = {name: tuple(sorted((edge for edge in graph.edges if edge.target == name), key=lambda e:(e.source,e.tap)))
                for name in order}
    stage = {}
    for name in order:
        node = nodes[name]
        matrix = _identity(count, channels)
        for insert in node.inserts:
            try:
                matrix = insert_response(insert, frequencies, channels, rate) @ matrix
            except SequenceError as exc:
                raise SequenceError(f"node {name}: {exc}") from exc
        gain = node.gain * _static_curve(node.curve)
        if node.mute:
            matrix[:] = 0
        stage[name] = (matrix, gain)
    transfers = []
    for track in tracks:
        signals = {}
        for name in order:
            node = nodes[name]
            if node.track is not None:
                signal = _identity(count, channels) if node.track == track else np.zeros((count, channels, channels), dtype=np.complex128)
            else:
                signal = np.zeros((count, channels, channels), dtype=np.complex128)
                for edge in incoming[name]:
                    contribution = signals[edge.source][0 if edge.tap == "pre" else 1] * (edge.gain * _static_curve(edge.curve))
                    if edge.delay_frames:
                        contribution *= np.exp(-2j * np.pi * frequencies * edge.delay_frames / rate)[:, None, None]
                    signal += contribution
            pre = stage[name][0] @ signal
            post = pre * stage[name][1]
            if not np.isfinite(post).all() or not np.isfinite(pre).all():
                raise AudioLimitError("nonfinite graph response")
            signals[name] = (pre, post)
        for name in outputs:
            values = tuple(tuple(tuple(complex(value) for value in row) for row in matrix) for matrix in signals[name][1])
            transfers.append(TransferResponse(track, name, values))
    return GraphResponse(rate, channels, tuple(map(float, frequencies)), outputs, tuple(transfers))
