"""A bounded four-line feedback delay network for diffuse offline tails.

This is a synthetic reverberator, not a measured room impulse response.
The normalized Hadamard feedback matrix is orthogonal; the per-line
one-pole damping filters have gain at most one. A strictly sub-unity
feedback coefficient gives a stable network in exact arithmetic.
Stereo can use offset line lengths to decorrelate the wet fields. There is
no claim of a particular room size, RT60, spatial accuracy or realism.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .contracts import check_rate
from .sample_sequence import SequenceError, _integer, _number

MAX_LINE_FRAMES = 96000
HADAMARD = np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],dtype=np.float64)*.5
HADAMARD.setflags(write=False)


@dataclass(frozen=True,slots=True)
class RoomInsert:
    delays: tuple[int,int,int,int]
    feedback: float = .7
    damping: float = .4
    dry: float = 1.
    wet: float = .4
    stereo_offset_frames: int = 0
    wet_width: float = 1.

    def __post_init__(self):
        if type(self.delays) is not tuple or len(self.delays)!=4:
            raise SequenceError("room requires four explicit delay line lengths")
        for delay in self.delays:
            _integer(delay,"room delay line frames",1,MAX_LINE_FRAMES)
        if any(a>=b for a,b in zip(self.delays,self.delays[1:])):
            raise SequenceError("room delay line lengths must strictly increase")
        _integer(self.stereo_offset_frames,"room stereo delay offset",0,MAX_LINE_FRAMES)
        if self.delays[-1]+4*self.stereo_offset_frames>MAX_LINE_FRAMES:
            raise SequenceError("offset room delay line exceeds memory bound")
        _number(self.feedback,"room feedback",0,.92)
        _number(self.damping,"room damping coefficient",0,.99)
        _number(self.dry,"room dry gain",0,2)
        _number(self.wet,"room wet gain",0,2)
        _number(self.wet_width,"room wet stereo width",0,2)

    def line_lengths(self,channel: int) -> tuple[int,...]:
        _integer(channel,"room channel index",0,1)
        return tuple(delay+channel*(index+1)*self.stereo_offset_frames for index,delay in enumerate(self.delays))

    @classmethod
    def from_milliseconds(cls,rate: int,delays_ms: tuple[float,...],*,stereo_offset_ms: float=0.,**kwargs):
        check_rate(rate)
        if type(delays_ms) is not tuple or len(delays_ms)!=4:
            raise SequenceError("expected four room delays in milliseconds")
        _number(stereo_offset_ms,"room stereo offset ms",0,12000)
        frames=tuple(math.floor(_number(v,"room delay milliseconds",0,12000)*rate/1000+.5) for v in delays_ms)
        offset=math.floor(stereo_offset_ms*rate/1000+.5)
        # Rounded duplicate or zero lengths are rejected by the explicit
        # frame contract; there is no silent minimum or prime adjustment.
        return cls(frames,stereo_offset_frames=offset,**kwargs)


def validate_room(insert: RoomInsert,channels: int,rate: int):
    if type(insert) is not RoomInsert or type(channels) is not int or channels not in (1,2):
        raise SequenceError("invalid room insert or topology")
    check_rate(rate)
    if channels==1 and (insert.stereo_offset_frames or insert.wet_width!=1):
        raise SequenceError("room stereo controls require stereo channels")


def room_cost(insert: RoomInsert,channels: int) -> tuple[int,int]:
    return 8*sum(sum(insert.line_lengths(ch))+4 for ch in range(channels)),channels*64+8


class RoomState:
    """Per-channel delay rings and four lowpass states, no block-sized history."""
    def __init__(self,insert: RoomInsert,channels: int,rate: int):
        validate_room(insert,channels,rate)
        self.insert=insert
        self.channels=channels
        self._rings=tuple(tuple(np.zeros(n,dtype=np.float64) for n in insert.line_lengths(ch)) for ch in range(channels))
        self._cursors=[[0]*4 for _ in range(channels)]
        self._damped=np.zeros((channels,4),dtype=np.float64)

    def process(self,samples: np.ndarray) -> np.ndarray:
        p=self.insert
        if p.wet==0:
            return samples*p.dry
        output=np.empty_like(samples)
        wet=np.empty(self.channels,dtype=np.float64)
        # Scalar fixed-order butterfly arithmetic, independent of BLAS
        # reduction order and caller partition size. Read all four line
        # outputs before writing any state at the current sample.
        for frame in range(samples.shape[1]):
            for ch in range(self.channels):
                rings=self._rings[ch]; cursors=self._cursors[ch]; damped=self._damped[ch]
                a,b,c,d=(float(ring[index]) for ring,index in zip(rings,cursors))
                wet[ch]=.5*((a+b)+(c+d))
                damped[0]=p.damping*damped[0]+(1-p.damping)*a
                damped[1]=p.damping*damped[1]+(1-p.damping)*b
                damped[2]=p.damping*damped[2]+(1-p.damping)*c
                damped[3]=p.damping*damped[3]+(1-p.damping)*d
                a,b,c,d=map(float,damped)
                mixed=((a+b)+(c+d),(a-b)+(c-d),(a+b)-(c+d),(a-b)-(c-d))
                injection=.5*float(samples[ch,frame])
                for line in range(4):
                    rings[line][cursors[line]]=injection+.5*p.feedback*mixed[line]
                    cursors[line]=(cursors[line]+1)%len(rings[line])
            if self.channels==2 and p.wet_width!=1:
                mid=.5*(wet[0]+wet[1]); side=.5*(wet[0]-wet[1])*p.wet_width
                wet[0],wet[1]=mid+side,mid-side
            output[:,frame]=p.dry*samples[:,frame]+p.wet*wet
        return output


def room_response(insert: RoomInsert,frequencies: np.ndarray,channels: int,rate: int) -> np.ndarray:
    """Closed-form transfer including damping and orthogonal feedback."""
    validate_room(insert,channels,rate)
    count=len(frequencies)
    identity=np.broadcast_to(np.eye(channels,dtype=np.complex128),(count,channels,channels)).copy()
    if insert.wet==0:
        return identity*insert.dry
    z=np.exp(-2j*np.pi*frequencies/rate)
    damp=(1-insert.damping)/(1-insert.damping*z)
    network_identity=np.broadcast_to(np.eye(4,dtype=np.complex128),(count,4,4))
    response=np.zeros_like(identity)
    for ch in range(channels):
        delays=np.array(insert.line_lengths(ch),dtype=np.float64)
        delay=np.exp((-2j*np.pi/rate)*frequencies[:,None]*delays[None,:])
        # d = D(0.5*x + feedback*H*L*d), solve the four-line network.
        system=network_identity-delay[:,:,None]*HADAMARD[None,:,:]*(insert.feedback*damp[:,None,None])
        state=np.linalg.solve(system,(delay*.5)[:,:,None])[:,:,0]
        response[:,ch,ch]=.5*np.sum(state,axis=1)
    if channels==2 and insert.wet_width!=1:
        same=(1+insert.wet_width)/2; cross=(1-insert.wet_width)/2
        response=np.array([[same,cross],[cross,same]])@response
    return identity*insert.dry+insert.wet*response
