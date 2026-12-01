"""Declared processing delay and a linked sample-peak lookahead limiter.

The delay is explicit in the stream: there is no implicit trimming of the
leading zeros or extension of the project. Lookahead examines the input
window from the sample being emitted through the current sample, applying
instantaneous attenuation and a bounded exponential recovery. It limits
sample peaks only, not reconstructed intersample (true) peaks.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from .contracts import check_rate
from .sample_sequence import SequenceError, _integer, _number

MAX_LATENCY_FRAMES=384000
MAX_LOOKAHEAD_FRAMES=65536


@dataclass(frozen=True,slots=True)
class LatencyDelayInsert:
    frames: int

    def __post_init__(self):
        _integer(self.frames,"declared processing latency",0,MAX_LATENCY_FRAMES)


@dataclass(frozen=True,slots=True)
class LookaheadLimiterInsert:
    ceiling: float=.98
    lookahead_frames: int=64
    release_ms: float=50.

    def __post_init__(self):
        _number(self.ceiling,"limiter sample peak ceiling",1e-6,1.)
        _integer(self.lookahead_frames,"limiter lookahead frames",0,MAX_LOOKAHEAD_FRAMES)
        _number(self.release_ms,"limiter recovery milliseconds",0,10000)


LATENCY_TYPES=(LatencyDelayInsert,LookaheadLimiterInsert)


def declared_latency(insert) -> int:
    if type(insert) is LatencyDelayInsert:
        return insert.frames
    if type(insert) is LookaheadLimiterInsert:
        return insert.lookahead_frames
    return 0


def latency_cost(insert,channels: int) -> tuple[int,int]:
    frames=declared_latency(insert)
    if type(insert) is LatencyDelayInsert:
        return frames*channels*8,channels*4
    # Bound both the ring and the Python monotonic deque's entries. This
    # estimate intentionally overcounts tuple/int/float overhead.
    return frames*channels*8+(frames+1)*160,channels*8+32


class DelayState:
    """Fixed causal delay with bounded ring storage, independent of packets."""
    __slots__=("frames","channels","_history","_cursor")

    def __init__(self,frames: int,channels: int):
        _integer(frames,"delay state frames",0,MAX_LATENCY_FRAMES)
        _integer(channels,"delay channels",1,2)
        self.frames,self.channels=frames,channels
        self._history=np.zeros((channels,frames),dtype=np.float64)
        self._cursor=0

    def process(self,samples: np.ndarray) -> np.ndarray:
        if not self.frames:
            return samples.copy()
        output=np.empty_like(samples); offset=0; cursor=self._cursor
        while offset<samples.shape[1]:
            count=min(self.frames-cursor,samples.shape[1]-offset)
            part=slice(offset,offset+count)
            output[:,part]=self._history[:,cursor:cursor+count]
            self._history[:,cursor:cursor+count]=samples[:,part]
            cursor=(cursor+count)%self.frames; offset+=count
        self._cursor=cursor
        return output


class LimiterState:
    """Linked gain computer using an amortized O(1) sliding maximum deque."""
    def __init__(self,insert: LookaheadLimiterInsert,channels: int,rate: int):
        if type(insert) is not LookaheadLimiterInsert:
            raise SequenceError("expected lookahead limiter settings")
        check_rate(rate)
        self.insert=insert
        self.delay=DelayState(insert.lookahead_frames,channels)
        self._maxima=deque()
        self.position=0
        self._gain=1.
        self._release=math.exp(-1/(insert.release_ms*rate/1000)) if insert.release_ms else 0.

    def process(self,samples: np.ndarray) -> np.ndarray:
        delayed=self.delay.process(samples)
        gain=self._gain; window=self._maxima; p=self.insert
        for offset,peak in enumerate(np.max(np.abs(samples),axis=0)):
            frame=self.position+offset; value=float(peak)
            first=frame-p.lookahead_frames
            while window and window[0][0]<first:
                window.popleft()
            while window and window[-1][1]<=value:
                window.pop()
            window.append((frame,value))
            maximum=window[0][1]
            required=min(1.,p.ceiling/maximum) if maximum else 1.
            if required<gain:
                gain=required
            else:
                gain=min(required,self._release*gain+(1-self._release)*required)
            # The delayed sample is inside the detector window. A tiny
            # floating-point multiplication overshoot is avoided by using
            # the adjacent representable gain toward zero if necessary.
            peak_out=float(np.max(np.abs(delayed[:,offset])))*gain
            applied=math.nextafter(gain,0.) if peak_out>p.ceiling else gain
            delayed[:,offset]*=applied
        self.position+=samples.shape[1]
        self._gain=gain
        return delayed
