"""Sample-clock modulation for offline sound design.

Every oscillator phase is derived from an absolute frame, so block boundaries
never restart an LFO or accumulate a different phase error. A variable delay
uses causal linear interpolation of previously written samples, with optional
stereo cross-feedback. It is not a band-limited pitch shifter or a real-time
modulation scheduler. Feedback magnitudes remain strictly below unity.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .contracts import check_rate
from .sample_sequence import SequenceError, _number

MAX_MOD_DELAY_FRAMES = 384000
WAVEFORMS = ("sine", "triangle")


def _phase(value: float) -> None:
    _number(value, "modulation phase in turns", 0, 1)


def oscillator(frame: int, rate: int, frequency: float, phase: float, waveform: str) -> float:
    # Caller validates frame, clock and frequency once per render.
    turns = (frame * frequency / rate + phase) % 1.
    if waveform == "sine":
        return math.sin(math.tau * turns)
    if waveform == "triangle":
        return 1 - 4 * abs(turns - .5)
    raise SequenceError("unknown modulation waveform")


@dataclass(frozen=True, slots=True)
class TremoloInsert:
    frequency_hz: float = 4.
    depth: float = .5
    phase: float = 0.
    stereo_phase: float = 0.
    waveform: str = "sine"

    def __post_init__(self):
        _number(self.frequency_hz, "tremolo frequency", 0, 100)
        _number(self.depth, "tremolo depth", 0, 1)
        _phase(self.phase)
        _phase(self.stereo_phase)
        if self.waveform not in WAVEFORMS:
            raise SequenceError("unknown tremolo waveform")


@dataclass(frozen=True, slots=True)
class RingModInsert:
    frequency_hz: float = 100.
    mix: float = 1.
    phase: float = 0.
    stereo_phase: float = 0.

    def __post_init__(self):
        _number(self.frequency_hz, "ring modulation frequency", 0, 96000)
        _number(self.mix, "ring modulation wet mix", 0, 1)
        _phase(self.phase)
        _phase(self.stereo_phase)


@dataclass(frozen=True, slots=True)
class ModulatedDelayInsert:
    center_frames: float
    depth_frames: float = 0.
    frequency_hz: float = .5
    dry: float = 1.
    wet: float = .5
    feedback: float = 0.
    phase: float = 0.
    stereo_phase: float = 0.
    waveform: str = "sine"
    feedback_mode: str = "independent"

    def __post_init__(self):
        _number(self.center_frames, "variable delay center", 1, MAX_MOD_DELAY_FRAMES)
        _number(self.depth_frames, "variable delay depth", 0, MAX_MOD_DELAY_FRAMES)
        if self.center_frames-self.depth_frames < 1 or self.center_frames+self.depth_frames > MAX_MOD_DELAY_FRAMES:
            raise SequenceError("variable delay must stay inside causal frame bounds")
        _number(self.frequency_hz, "delay modulation frequency", 0, 100)
        _number(self.dry, "variable delay dry gain", 0, 2)
        _number(self.wet, "variable delay wet gain", 0, 2)
        _number(self.feedback, "variable delay feedback", -.95, .95)
        _phase(self.phase)
        _phase(self.stereo_phase)
        if self.waveform not in WAVEFORMS or self.feedback_mode not in ("independent", "cross"):
            raise SequenceError("unknown variable delay modulation options")

    @property
    def history_frames(self):
        return math.ceil(self.center_frames+self.depth_frames)+1


MODULATION_TYPES = (TremoloInsert, RingModInsert, ModulatedDelayInsert)


def validate_modulation(insert, channels: int, rate: int) -> None:
    if type(insert) not in MODULATION_TYPES or type(channels) is not int or channels not in (1,2):
        raise SequenceError("invalid modulation type or topology")
    check_rate(rate)
    if insert.frequency_hz >= rate/2:
        raise SequenceError("modulation frequency must be below Nyquist")
    if channels == 1 and (insert.stereo_phase != 0 or getattr(insert,"feedback_mode",None)=="cross"):
        raise SequenceError("stereo modulation options require stereo channels")


def modulation_cost(insert, channels: int) -> tuple[int,int]:
    if type(insert) is ModulatedDelayInsert:
        return channels*insert.history_frames*8,channels*40+8
    return 0,channels*20


def _phase_for(insert,channel):
    return insert.phase+channel*insert.stereo_phase


def _delay_at(insert: ModulatedDelayInsert,frame: int,rate: int,channel: int) -> float:
    if insert.depth_frames == 0:
        return float(insert.center_frames)
    value=insert.center_frames+insert.depth_frames*oscillator(frame,rate,insert.frequency_hz,_phase_for(insert,channel),insert.waveform)
    # Clamp only tiny arithmetic drift at a mathematically exact bound.
    return min(MAX_MOD_DELAY_FRAMES,max(1.,value))


def _amplitude(insert,frame: int,rate: int,channel: int) -> float:
    if type(insert) is TremoloInsert:
        if insert.depth==0:
            return 1.
        return 1-insert.depth*(.5+.5*oscillator(frame,rate,insert.frequency_hz,_phase_for(insert,channel),insert.waveform))
    if insert.mix==0:
        return 1.
    return (1-insert.mix)+insert.mix*oscillator(frame,rate,insert.frequency_hz,_phase_for(insert,channel),"sine")


class ModulationState:
    """The outer insert adapter validates PCM and contiguous frame positions."""
    __slots__=("insert","rate","channels","_history","_cursor")

    def __init__(self,insert,channels: int,rate: int):
        validate_modulation(insert,channels,rate)
        self.insert,self.rate,self.channels=insert,rate,channels
        self._history=(np.zeros((channels,insert.history_frames),dtype=np.float64)
                       if type(insert) is ModulatedDelayInsert else None)
        self._cursor=0

    def process(self,samples: np.ndarray,start_frame: int) -> np.ndarray:
        insert=self.insert
        if type(insert) is not ModulatedDelayInsert:
            if (type(insert) is TremoloInsert and insert.depth==0) or (type(insert) is RingModInsert and insert.mix==0):
                return samples.copy()
            output=np.empty_like(samples)
            for channel in range(self.channels):
                for offset in range(samples.shape[1]):
                    output[channel,offset]=samples[channel,offset]*_amplitude(insert,start_frame+offset,self.rate,channel)
            return output
        if insert.wet==0:
            # No future parameter changes are permitted, so an inaudible
            # delay need not update state. Absolute positions still advance.
            return samples*insert.dry
        history=self._history; size=history.shape[1]; cursor=self._cursor
        delayed=np.empty(self.channels,dtype=np.float64)
        output=np.empty_like(samples)
        for offset in range(samples.shape[1]):
            frame=start_frame+offset
            for channel in range(self.channels):
                delay=_delay_at(insert,frame,self.rate,channel)
                integer=math.floor(delay); fraction=delay-integer
                recent=history[channel,(cursor-integer)%size]
                if fraction:
                    recent=(1-fraction)*recent+fraction*history[channel,(cursor-integer-1)%size]
                delayed[channel]=recent
            for channel in range(self.channels):
                current=samples[channel,offset]
                output[channel,offset]=insert.dry*current+insert.wet*delayed[channel]
                key=delayed[1-channel] if insert.feedback_mode=="cross" else delayed[channel]
                history[channel,cursor]=current+insert.feedback*key
            cursor=(cursor+1)%size
        self._cursor=cursor
        return output


def modulation_response(insert,frequencies: np.ndarray,channels: int,rate: int) -> np.ndarray:
    """Exact LTI transfer for static settings; reject time-varying effects."""
    validate_modulation(insert,channels,rate)
    identity=np.broadcast_to(np.eye(channels,dtype=np.complex128),(len(frequencies),channels,channels)).copy()
    if type(insert) is not ModulatedDelayInsert:
        bypass=(type(insert) is TremoloInsert and insert.depth==0) or (type(insert) is RingModInsert and insert.mix==0)
        if insert.frequency_hz!=0 and not bypass:
            raise SequenceError("time-varying modulation has no static frequency response")
        return identity*np.array([_amplitude(insert,0,rate,ch) for ch in range(channels)])[None,:,None]
    if insert.wet==0:
        return identity*insert.dry
    if insert.frequency_hz!=0 and insert.depth_frames!=0:
        raise SequenceError("time-varying delay has no static frequency response")
    delay=np.zeros_like(identity)
    for ch in range(channels):
        frames=_delay_at(insert,0,rate,ch); integer=math.floor(frames); frac=frames-integer
        delay[:,ch,ch]=(1-frac)*np.exp(-2j*np.pi*frequencies*integer/rate)+frac*np.exp(-2j*np.pi*frequencies*(integer+1)/rate)
    feedback=(np.array([[0.,1.],[1.,0.]]) if insert.feedback_mode=="cross" else np.eye(channels))*insert.feedback
    # d = D(x + Fd); solve for the delayed contribution to the output.
    return identity*insert.dry+insert.wet*np.linalg.solve(identity-delay@feedback,delay)
