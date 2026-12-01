"""Stream the signed difference of two explicitly aligned instrument regions.

This is a numerical null-test export, not a listening-quality assessment.
The residual is after minus before, before optional positive gain and PCM
quantization. Use the existing atomic WAV writer and streaming dither.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .dither import QuantizationSettings
from .errors import AudioIntegrityError
from .sample_instrument_compare import ComparisonPlan, ComparisonStreams, preflight_comparison
from .sample_mix_compare import _DeltaAccumulator
from .sample_preview_export import ExportSettings
from .sample_sequence import SequenceError, _number
from .sample_sequence_project import _sha
from .stream_dither import STREAM_TPDF_VERSION
from .streaming import FramePacket
from .wave_stream import WavPacketResult, WavPacketSpec, WavPacketWriter


@dataclass(frozen=True,slots=True)
class NullExportResult:
    plan_sha256:str
    stream:str
    wav:WavPacketResult
    settings:ExportSettings
    gain_db:float
    effective_peak:float
    overrange_samples:int
    comparison:dict

    def summary(self):
        return {'protocol':'sonumio-instrument-null-wav-v1','plan_sha256':self.plan_sha256,'stream':self.stream,
            'output':str(self.wav.path),'wav_sha256':self.wav.wav_sha256,'bytes_written':self.wav.bytes_written,
            'frames':self.wav.frames,'sample_rate':self.wav.sample_rate,'channels':self.wav.channels,
            'bits_per_sample':self.wav.bits_per_sample,'settings':asdict(self.settings),'residual_gain_db':self.gain_db,
            'effective_peak':self.effective_peak,'effective_overrange_samples':self.overrange_samples,
            'comparison':self.comparison,'difference_direction':'after-minus-before',
            'dither_protocol':STREAM_TPDF_VERSION if self.settings.dither_seed is not None else None,
            'perceptual_equivalence_verified':False}


def export_instrument_null(path:str|Path,before,after,plan:ComparisonPlan,*,stream='master',gain_db=0.,
    settings:ExportSettings=ExportSettings(),block_frames=4096,expected_sha256=None,overwrite=False):
    if type(settings) is not ExportSettings or type(overwrite) is not bool:
        raise SequenceError('invalid null export settings')
    gain_db=_number(gain_db,'null residual gain dB',-60,60)
    if expected_sha256 is not None:_sha(expected_sha256)
    if type(plan) is not ComparisonPlan or stream not in ('master',*(p.name for p in plan.pairs)):
        raise SequenceError('unknown comparison stream')
    prepared=preflight_comparison(before,after,plan,block_frames=block_frames)
    gain=10**(gain_db/20);headroom=10**(settings.headroom_db/20)
    # Apply gain in float64 then convert once. Headroom remains a separate
    # encoder operation, exactly as in existing streaming mixer exports.
    quant=QuantizationSettings(settings.bits,settings.dither_seed is not None,settings.dither_seed,settings.headroom_db)
    spec=WavPacketSpec(prepared.sample_rate,prepared.channels,plan.before_region.frames,quant)
    accum=_DeltaAccumulator(None if stream=='master' else stream,plan.before_region,prepared.channels)
    peak=0.;overrange=0;position=0
    with WavPacketWriter(path,spec,overwrite=overwrite) as writer:
        for rows in ComparisonStreams(prepared,block_frames=block_frames).blocks():
            packet=rows[stream]
            if packet.offset!=position:raise AudioIntegrityError('noncontiguous null residual')
            accum.push(plan.before_region.start+position,packet.before,packet.after)
            residual=(packet.after.astype(np.float64)-packet.before.astype(np.float64))*gain
            if not np.isfinite(residual).all() or np.max(np.abs(residual))>np.finfo(np.float32).max:
                raise SequenceError('null residual exceeds finite float32 range')
            pcm=residual.astype(np.float32)
            effective=np.abs(pcm.astype(np.float64))*headroom
            local_peak=float(np.max(effective));peak=max(peak,local_peak)
            overrange+=int(np.count_nonzero(effective>1.))
            if local_peak>1. and not settings.allow_clipping:
                raise SequenceError('null residual exceeds normalized range; reduce gain or explicitly permit clipping')
            writer.push(FramePacket(prepared.sample_rate,position,pcm));position+=pcm.shape[1]
        if position!=plan.before_region.frames or writer.frames_written!=position:
            raise AudioIntegrityError('incomplete null residual stream')
        report=accum.finish();wav=writer.finish(expected_sha256=expected_sha256)
    return NullExportResult(plan.sha256,stream,wav,settings,gain_db,peak,overrange,report.as_dict())
