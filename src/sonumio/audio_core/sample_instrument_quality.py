"""Source-bound numerical instrument delivery gates using shared PCM meters.

The same fixed-bin waveform/quality evaluator used by the mixer measures
master or pre-master parts. Analysis is not a loudness, true peak or
perceptual certification. A failed policy prevents archive publication.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

from .errors import AudioContractError, AudioIntegrityError, AudioLimitError
from .interpolated_peak import (
    InterpolatedPeakAccumulator, PeakEstimateSettings,
    MAX_PRODUCTS as MAX_PEAK_PRODUCTS,
)
from .sample_instrument_archive import InstrumentArchiveOptions, VerifiedInstrumentRenderArchive, publish_instrument_render_archive
from .sample_instrument_bundle import VerifiedInstrumentBundle
from .sample_instrument_model import MAX_INSTRUMENTS
from .sample_instrument_render import MAX_RENDER_WORK
from .sample_mix_quality import (
    QualityRule, StreamLimits, StreamQualityReport, evaluate_quality,
    MAX_QUALITY_FINDINGS, update_peak_meter,
)
from .sample_preview_waveform import WaveformAccumulator, WaveformPlan, MAX_TOTAL_BIN_CHANNELS
from .sample_sequence import SequenceError, _integer, _tuple
from .sample_sequence_io import _array, _object
from .sample_sequence_preview import FrameRegion
from .sample_sequence_project import _decode, _json, _sha

FORMAT='sonumio-instrument-quality-v1'
MAX_QUALITY_BYTES=256*1024


@dataclass(frozen=True,slots=True)
class InstrumentQualityPolicy:
    bundle_sha256: str
    region: FrameRegion
    bins: int
    rules: tuple[QualityRule,...]

    def __post_init__(self):
        _sha(self.bundle_sha256);WaveformPlan(self.region,self.bins)
        _tuple(self.rules,QualityRule,'instrument quality rules',1,MAX_INSTRUMENTS+1)
        if len({r.node for r in self.rules})!=len(self.rules): raise SequenceError('duplicate instrument quality stream')

    def encode(self):
        document={'format':FORMAT,**asdict(self)}
        for rule in document['rules']:
            if rule['limits']['maximum_estimated_peak'] is None:
                del rule['limits']['maximum_estimated_peak']
        data=_json(document)
        if len(data)>MAX_QUALITY_BYTES: raise AudioLimitError('quality policy exceeds byte cap')
        return data

    @property
    def digest(self): return sha256(self.encode()).hexdigest()


def parse_instrument_quality(data:bytes)->InstrumentQualityPolicy:
    if type(data) is not bytes or not 1<=len(data)<=MAX_QUALITY_BYTES: raise AudioLimitError('invalid quality policy bytes')
    row=_object(_decode(data),{'format','bundle_sha256','region','bins','rules'},set(),'instrument quality policy')
    if row['format']!=FORMAT: raise SequenceError('unsupported instrument quality format')
    region=FrameRegion(**_object(row['region'],{'start','stop'},set(),'quality region'))
    rules=[]
    for raw in _array(row['rules'],MAX_INSTRUMENTS+1,'quality rules'):
        r=_object(raw,{'node'},{'limits'},'quality stream')
        rules.append(QualityRule(r['node'],StreamLimits(**_object(r.get('limits',{}),set(),set(StreamLimits.__dataclass_fields__),'stream limits'))))
    return InstrumentQualityPolicy(row['bundle_sha256'],region,row['bins'],tuple(rules))


@dataclass(frozen=True,slots=True)
class InstrumentQualityReport:
    bundle_sha256: str
    policy_sha256: str
    streams: tuple[StreamQualityReport,...]

    @property
    def passed(self): return all(s.passed for s in self.streams)

    def as_dict(self,*,include_bins=False):
        report={'protocol':'sonumio-instrument-quality-report-v1','bundle_sha256':self.bundle_sha256,
            'policy_sha256':self.policy_sha256,'passed':self.passed,'streams':[s.as_dict(include_bins=include_bins) for s in self.streams],
            'stage':'pre-encoding-float32','true_peak_measured':False,
            'loudness_lufs_measured':False,'perceptual_quality_verified':False}
        if any(s.estimated_intersample_peak is not None for s in self.streams):
            report['finite_sinc_peak_estimate_measured']=True
        return report

    @property
    def digest(self): return sha256(_json(self.as_dict(include_bins=True))).hexdigest()


def inspect_instrument_quality(bundle:VerifiedInstrumentBundle,policy:InstrumentQualityPolicy,*,block_frames=4096)->InstrumentQualityReport:
    if type(bundle) is not VerifiedInstrumentBundle or type(policy) is not InstrumentQualityPolicy:
        raise SequenceError('expected verified instrument and quality policy')
    if bundle.archive_sha256!=policy.bundle_sha256: raise AudioIntegrityError('instrument quality digest mismatch')
    prepared=bundle.prepare();channels=prepared.compiled.channels
    retained=tuple(sorted(r.node for r in policy.rules if r.node is not None))
    prepared.estimate_work(policy.region,block_frames=block_frames,retain_parts=retained)
    if channels!=2 and any(r.limits.minimum_correlation is not None for r in policy.rules):
        raise SequenceError('correlation policy requires stereo PCM')
    if policy.bins*len(policy.rules)*channels>MAX_TOTAL_BIN_CHANNELS:
        raise AudioLimitError('instrument quality exceeds bin/channel budget')
    if (policy.bins*2+channels*6)*len(policy.rules)>MAX_QUALITY_FINDINGS:
        raise AudioLimitError('instrument quality exceeds finding budget')
    plan=WaveformPlan(policy.region,policy.bins)
    settings=PeakEstimateSettings()
    count=sum(rule.limits.maximum_estimated_peak is not None for rule in policy.rules)
    if count*settings.work(channels,policy.region.frames)>MAX_PEAK_PRODUCTS:
        raise AudioLimitError("combined instrument peak estimation exceeds work budget")
    meters={r.node:WaveformAccumulator(prepared.compiled.sample_rate,channels,plan) for r in policy.rules}
    peaks={r.node:InterpolatedPeakAccumulator(
        prepared.compiled.sample_rate,channels,settings=settings,expected_frames=policy.region.frames
    ) for r in policy.rules if r.limits.maximum_estimated_peak is not None}
    for block in prepared.iter_blocks(policy.region,block_frames=block_frames,retain_parts=retained):
        for name,meter in meters.items():
            packet=block.master if name is None else block.parts[name]
            meter.push(packet.start_frame,packet.as_buffer())
        for name,meter in peaks.items():
            packet=block.master if name is None else block.parts[name]
            update_peak_meter(meter,packet.samples,packet.start_frame-policy.region.start)
    peak_reports={name:meter.finish() for name,meter in peaks.items()}
    return InstrumentQualityReport(bundle.archive_sha256,policy.digest,tuple(
        evaluate_quality(r,meters[r.node].finish(),peak_report=peak_reports.get(r.node))
        for r in policy.rules
    ))


@dataclass(frozen=True,slots=True)
class CheckedInstrumentPublication:
    quality: InstrumentQualityReport
    archive: VerifiedInstrumentRenderArchive

    def summary(self):
        return {'protocol':'sonumio-checked-instrument-publication-v1','quality':self.quality.as_dict(),
                'quality_sha256':self.quality.digest,'archive':self.archive.summary()}


def publish_checked_instrument(path:str|Path,bundle:VerifiedInstrumentBundle,policy:InstrumentQualityPolicy,
    options:InstrumentArchiveOptions,*,block_frames=4096,expected_sha256=None,overwrite=False)->CheckedInstrumentPublication:
    if type(options) is not InstrumentArchiveOptions or type(policy) is not InstrumentQualityPolicy or type(bundle) is not VerifiedInstrumentBundle:
        raise SequenceError('expected checked instrument publication options')
    if options.region!=policy.region: raise SequenceError('quality region must match published region')
    # No stream can be published without a rule covering it. Additional
    # quality-only parts are permitted, e.g. a monitoring stem.
    covered={r.node for r in policy.rules}
    if {None,*options.parts}-covered: raise SequenceError('quality rules must cover all published streams')
    prepared=bundle.prepare()
    analysis=prepared.estimate_work(policy.region,block_frames=block_frames,retain_parts=tuple(sorted(n for n in covered if n is not None)))
    export=prepared.estimate_work(options.region,block_frames=block_frames,retain_parts=options.parts)
    if analysis+export>MAX_RENDER_WORK: raise AudioLimitError('quality and archive exceed combined work budget')
    quality=inspect_instrument_quality(bundle,policy,block_frames=block_frames)
    if not quality.passed: raise AudioContractError('instrument quality gate failed; inspect policy report before publication')
    archive=publish_instrument_render_archive(path,bundle,options,block_frames=block_frames,expected_sha256=expected_sha256,overwrite=overwrite)
    return CheckedInstrumentPublication(quality,archive)
