"""Zero-extra-latency hybrid partitioned convolution for longer impulse responses.

The first partition is evaluated directly as a causal FIR. All later
partitions begin at one or more whole internal blocks of delay, allowing
FFT overlap-add to compute their contribution before it is needed. The
internal sample grid is fixed at frame zero regardless of caller packets.
This is an offline reference, not a real-time deadline guarantee.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .contracts import AudioBuffer, check_rate
from .sample_sequence import SequenceError, _integer, _number

MAX_IR_TAPS=16384
MIN_PARTITION=32
MAX_PARTITION=512
MAX_IR_ABSOLUTE_SUM=32.


@dataclass(frozen=True,slots=True)
class ConvolutionInsert:
    taps: tuple[float,...]
    partition_frames: int = 128
    dry: float = 0.
    wet: float = 1.

    def __post_init__(self):
        if type(self.taps) is not tuple or not 1<=len(self.taps)<=MAX_IR_TAPS:
            raise SequenceError("expected bounded impulse response taps")
        for tap in self.taps:
            _number(tap,"impulse response tap",-4,4)
        if math.fsum(abs(tap) for tap in self.taps)>MAX_IR_ABSOLUTE_SUM:
            raise SequenceError("impulse response absolute coefficient sum exceeds limit")
        _integer(self.partition_frames,"convolution partition frames",MIN_PARTITION,MAX_PARTITION)
        if self.partition_frames & (self.partition_frames-1):
            raise SequenceError("convolution partition size must be a power of two")
        _number(self.dry,"convolution dry gain",0,2)
        _number(self.wet,"convolution wet gain",0,2)

    @property
    def tail_partitions(self):
        return (len(self.taps)+self.partition_frames-1)//self.partition_frames-1

    @classmethod
    def from_impulse(cls,audio: AudioBuffer,*,expected_rate: int,partition_frames: int=128,dry: float=0.,wet: float=1.):
        check_rate(expected_rate)
        if not isinstance(audio,AudioBuffer) or audio.channels!=1 or audio.sample_rate!=expected_rate:
            raise SequenceError("convolution impulse must be mono with explicit matching sample clock")
        if audio.frames>MAX_IR_TAPS:
            raise SequenceError("convolution impulse exceeds tap budget")
        return cls(tuple(map(float,audio.samples[0])),partition_frames,dry,wet)


def convolution_cost(insert: ConvolutionInsert,channels: int) -> tuple[int,int]:
    p=insert.partition_frames; m=insert.tail_partitions; bins=p+1
    head=min(p,len(insert.taps))
    # Precomputed filter spectra and circular input spectra, plus persistent
    # direct-head history and double-buffered overlap/tail/input blocks.
    state=16*bins*m*(channels+1)+8*channels*(head-1+4*p)
    # Conservatively count two real FFTs and complex multiply-accumulate
    # amortized over a partition; Python overhead is not a latency promise.
    fft_work=32*(p.bit_length()+1) if m else 0
    return state,channels*(2*head+8*m+fft_work+8)


class ConvolutionState:
    """Independent same-channel filters, one shared immutable impulse response."""
    def __init__(self,insert: ConvolutionInsert,channels: int,rate: int):
        if type(insert) is not ConvolutionInsert or type(channels) is not int or channels not in (1,2):
            raise SequenceError("invalid convolution state geometry")
        check_rate(rate)
        self.insert,self.channels,self.rate=insert,channels,rate
        p=insert.partition_frames; m=insert.tail_partitions
        self._head=insert.taps[:p]
        self._history=np.zeros((channels,len(self._head)-1),dtype=np.float64)
        self._input=np.zeros((channels,p),dtype=np.float64)
        self._ready=np.zeros((channels,p),dtype=np.float64)
        self._overlap=np.zeros((channels,p),dtype=np.float64)
        self._filters=np.zeros((m,p+1),dtype=np.complex128)
        self._spectra=np.zeros((m,channels,p+1),dtype=np.complex128)
        self._block_index=0
        self._filled=0
        for index in range(m):
            begin=(index+1)*p
            taps=np.asarray(insert.taps[begin:begin+p],dtype=np.float64)
            self._filters[index]=np.fft.rfft(taps,n=2*p)

    def _finish_partition(self):
        p=self.insert.partition_frames; m=self.insert.tail_partitions
        if m:
            self._spectra[self._block_index%m]=np.fft.rfft(self._input,n=2*p,axis=1)
            spectrum=np.zeros((self.channels,p+1),dtype=np.complex128)
            # The first FFT partition begins at offset p. The newest input
            # block therefore contributes to the next (not current) block.
            for index in range(min(m,self._block_index+1)):
                spectrum+=self._spectra[(self._block_index-index)%m]*self._filters[index][None,:]
            convolved=np.fft.irfft(spectrum,n=2*p,axis=1)
            self._ready[:]=convolved[:,:p]+self._overlap
            self._overlap[:]=convolved[:,p:]
        self._block_index+=1
        self._filled=0

    def process(self,samples: np.ndarray) -> np.ndarray:
        insert=self.insert
        if insert.wet==0:
            return samples*insert.dry
        result=np.empty_like(samples)
        p=insert.partition_frames; width=len(self._head)-1; offset=0
        while offset<samples.shape[1]:
            count=min(p-self._filled,samples.shape[1]-offset)
            current=samples[:,offset:offset+count]
            padded=np.concatenate((self._history,current),axis=1)
            filtered=np.zeros_like(current)
            for i,tap in enumerate(self._head):
                filtered+=tap*padded[:,width-i:width-i+count]
            if width:
                self._history[:]=padded[:,-width:]
            part=slice(self._filled,self._filled+count)
            # Same arithmetic order per sample, regardless of input chunks.
            filtered+=self._ready[:,part]
            result[:,offset:offset+count]=insert.dry*current+insert.wet*filtered
            self._input[:,part]=current
            self._filled+=count; offset+=count
            if self._filled==p:
                self._finish_partition()
        return result


def convolution_response(insert: ConvolutionInsert,frequencies: np.ndarray,channels: int,rate: int) -> np.ndarray:
    # Horner evaluation of the FIR polynomial avoids a frequency-by-tap
    # matrix allocation. The graph response preflight accounts for tap work.
    z=np.exp(-2j*np.pi*frequencies/rate)
    values=np.zeros_like(z)
    if insert.wet:
        for tap in reversed(insert.taps):
            values=values*z+tap
    values=insert.dry+insert.wet*values
    return np.eye(channels,dtype=np.complex128)[None,:,:]*values[:,None,None]
