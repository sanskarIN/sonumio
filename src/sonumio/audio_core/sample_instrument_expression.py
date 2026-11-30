"""Note-local expression curves for polyphonic sample performance.

Point positions are normalized per-mille of the *physical key duration*,
not ticks or source frames. They follow a note through quantization and
stretching; the final value holds during sustain pedal and release tails.
Interpolation is on the output sample clock. Pitch curves use cents, gain
curves are multiplicative, and pan curves add to channel/zone balance.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .errors import AudioLimitError
from .sample_sequence import MAX_FRAMES, SequenceError, _integer, _number, _round_frame, _tuple

NOTE_CURVE_DEFAULTS = {"pitch_cents": 0., "gain": 1., "pan": 0.}
NOTE_CURVE_RANGES = {"pitch_cents": (-2400., 2400.), "gain": (0., 2.), "pan": (-1., 1.)}
MAX_NOTE_CURVE_POINTS = 64
MAX_SCORE_CURVE_POINTS = 8192


@dataclass(frozen=True, slots=True)
class NoteCurvePoint:
    position_per_mille: int
    value: float

    def __post_init__(self) -> None:
        _integer(self.position_per_mille, "note curve position", 0, 1000)
        _number(self.value, "note curve value", -2400, 2400)


@dataclass(frozen=True, slots=True)
class NoteCurve:
    kind: str
    points: tuple[NoteCurvePoint, ...]
    interpolation: str = "linear"

    def __post_init__(self) -> None:
        if type(self.kind) is not str or self.kind not in NOTE_CURVE_RANGES:
            raise SequenceError("unsupported note expression curve")
        if self.interpolation not in ("step", "linear"):
            raise SequenceError("unsupported note curve interpolation")
        _tuple(self.points, NoteCurvePoint, "note expression points", 1, MAX_NOTE_CURVE_POINTS)
        low, high = NOTE_CURVE_RANGES[self.kind]
        for point in self.points:
            _number(point.value, self.kind, low, high)
        if any(a.position_per_mille >= b.position_per_mille for a,b in zip(self.points,self.points[1:])):
            raise SequenceError("note expression positions must strictly increase")


def validate_note_curves(curves: tuple[NoteCurve, ...]) -> None:
    _tuple(curves, NoteCurve, "note curves", 0, len(NOTE_CURVE_RANGES))
    if len({curve.kind for curve in curves}) != len(curves):
        raise SequenceError("duplicate note expression curve kind")


@dataclass(frozen=True, slots=True)
class FrameCurve:
    """Compiled absolute-frame curve with exact segment boundary ownership."""
    frames: tuple[int, ...]
    values: tuple[float, ...]
    interpolation: str

    def __post_init__(self) -> None:
        if (type(self.frames) is not tuple or type(self.values) is not tuple or not self.frames
                or len(self.frames) != len(self.values) or len(self.frames) > MAX_NOTE_CURVE_POINTS + 1):
            raise SequenceError("invalid compiled note curve geometry")
        if self.interpolation not in ("step", "linear"):
            raise SequenceError("invalid compiled curve interpolation")
        for frame in self.frames:
            _integer(frame, "compiled note curve frame", 0, MAX_FRAMES)
        for value in self.values:
            _number(value, "compiled note curve value", -2400, 2400)
        if any(a>=b for a,b in zip(self.frames,self.frames[1:])):
            raise SequenceError("compiled note curve frames must strictly increase")

    def _index(self, frame: int) -> int:
        index=bisect_right(self.frames,frame)-1
        if index<0:
            raise SequenceError("note curve evaluated before note start")
        return index

    def slope_at(self, frame: int) -> float:
        index=self._index(frame)
        if self.interpolation=="step" or index+1==len(self.frames):
            return 0.
        return (self.values[index+1]-self.values[index])/(self.frames[index+1]-self.frames[index])

    def value_at(self, frame: int) -> float:
        index=self._index(frame)
        return self.values[index]+(frame-self.frames[index])*self.slope_at(frame)

    def boundaries(self, start: int, stop: int) -> tuple[int, ...]:
        return self.frames[bisect_right(self.frames,start):bisect_right(self.frames,stop-1)]

    def sample(self, start: int, stop: int) -> np.ndarray:
        if not self.frames[0]<=start<stop<=MAX_FRAMES:
            raise SequenceError("curve sample request outside output frame geometry")
        if stop-start>65536:
            raise AudioLimitError("note curve sample request exceeds block budget")
        output=np.empty(stop-start,dtype=np.float64)
        bounds=(start,*self.boundaries(start,stop),stop)
        for left,right in zip(bounds,bounds[1:]):
            index=self._index(left)
            slope=self.slope_at(left)
            # Use original segment origin, not the current block start. This
            # avoids changing roundoff when a block is split inside a ramp.
            offset=np.arange(left-self.frames[index],right-self.frames[index],dtype=np.float64)
            output[left-start:right-start]=self.values[index]+offset*slope
        return output


@dataclass(frozen=True, slots=True)
class CompiledNoteCurves:
    pitch: FrameCurve | None = None
    gain: FrameCurve | None = None
    pan: FrameCurve | None = None

    @property
    def point_count(self) -> int:
        return sum(len(curve.frames) for curve in (self.pitch,self.gain,self.pan) if curve is not None)


def compile_note_curve(curve: NoteCurve, start: int, note_off: int) -> FrameCurve:
    if type(curve) is not NoteCurve:
        raise SequenceError("expected note expression curve")
    _integer(start,"curve note start",0,MAX_FRAMES-1)
    _integer(note_off,"curve physical note-off",start+1,MAX_FRAMES)
    points={start:NOTE_CURVE_DEFAULTS[curve.kind]}
    for point in curve.points:
        frame=start+_round_frame(Fraction((note_off-start)*point.position_per_mille,1000))
        # Last authored point wins at coincident output frames, as with the
        # existing score-level step controllers. No fractional-frame state.
        points[frame]=float(point.value)
    frames=tuple(sorted(points))
    values=tuple(points[frame] for frame in frames)
    # For linear curves, retain equal-valued adjacent anchors: a flat
    # plateau followed by a ramp has different timing than one long ramp.
    if curve.interpolation=="step":
        pairs=[]
        for frame,value in zip(frames,values):
            if not pairs or value!=pairs[-1][1]:
                pairs.append((frame,value))
        frames=tuple(frame for frame,_ in pairs);values=tuple(value for _,value in pairs)
    return FrameCurve(frames,values,curve.interpolation)


def compile_note_curves(curves: tuple[NoteCurve, ...], start: int, note_off: int) -> CompiledNoteCurves:
    validate_note_curves(curves)
    compiled={curve.kind:compile_note_curve(curve,start,note_off) for curve in curves}
    return CompiledNoteCurves(compiled.get("pitch_cents"),compiled.get("gain"),compiled.get("pan"))
