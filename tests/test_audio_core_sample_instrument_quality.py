"""Verified instrument delivery policy, shared waveform meters, no-clobber gate."""
from dataclasses import replace
import numpy as np
import pytest
from sonumio.audio_core.errors import AudioContractError,AudioIntegrityError
from sonumio.audio_core.sample_instrument_archive import InstrumentArchiveOptions,read_instrument_render_archive
from sonumio.audio_core.sample_instrument_quality import InstrumentQualityPolicy,inspect_instrument_quality,parse_instrument_quality,publish_checked_instrument
from sonumio.audio_core.sample_instrument_model import InstrumentNote,InstrumentZone,SampleLoop
from sonumio.audio_core.sample_mix_quality import QualityRule,StreamLimits
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_preview import FrameRegion
from test_audio_core_sample_instrument_bundle import bundled


def test_quality_reports_independent_statistics_and_partition_invariance():
    b=bundled(values=[.5,-.5,1.5,-1.5]+[0]*12)
    policy=InstrumentQualityPolicy(b.archive_sha256,FrameRegion(0,12),3,(QualityRule(None,StreamLimits(maximum_abs_dc=.1,quiet_peak=.01,maximum_quiet_frames=3)),QualityRule('main')))
    r=inspect_instrument_quality(b,policy,block_frames=12)
    assert r==inspect_instrument_quality(b,policy,block_frames=1)
    assert parse_instrument_quality(policy.encode())==policy
    assert not r.passed
    master=r.streams[0];assert master.waveform.channels[0].peak==1.5
    assert master.waveform.channels[0].rms==pytest.approx(np.sqrt(5/12))
    assert master.waveform.channels[0].dc_mean==0
    assert master.quiet_regions==(FrameRegion(4,12),)
    assert {f.code for f in master.findings}=={'peak','overrange-fraction','quiet-span'}


def test_quality_gate_requires_all_published_streams(tmp_path):
    b=bundled();region=FrameRegion(0,16);policy=InstrumentQualityPolicy(b.archive_sha256,region,4,(QualityRule(None),))
    with pytest.raises(SequenceError,match='cover all'):publish_checked_instrument(tmp_path/'a.zip',b,policy,InstrumentArchiveOptions(region,('main',)))
    assert not (tmp_path/'a.zip').exists()


def test_failed_quality_gate_preserves_existing_file(tmp_path):
    b=bundled(values=[1.5]*16);region=FrameRegion(0,16);policy=InstrumentQualityPolicy(b.archive_sha256,region,4,(QualityRule(None),))
    p=tmp_path/'a.zip';p.write_bytes(b'old')
    with pytest.raises(AudioContractError,match='quality gate failed'):
        publish_checked_instrument(p,b,policy,InstrumentArchiveOptions(region,encoding='float32'),overwrite=True)
    assert p.read_bytes()==b'old'


def test_successful_quality_publication_replays(tmp_path):
    b=bundled();region=FrameRegion(0,16);policy=InstrumentQualityPolicy(b.archive_sha256,region,4,(QualityRule(None),QualityRule('main')))
    p=tmp_path/'a.zip';r=publish_checked_instrument(p,b,policy,InstrumentArchiveOptions(region,('main',),'float32'))
    assert r.quality.passed and read_instrument_render_archive(p,replay_bundle=b).replay_verified
    assert r.summary()['quality_sha256']==r.quality.digest


def test_stereo_phase_gate_and_region_guard(tmp_path):
    x=np.array([.1,-.1]*8);b=bundled(values=[x,-x],channels=2)
    region=FrameRegion(0,8);policy=InstrumentQualityPolicy(b.archive_sha256,region,2,(QualityRule(None,StreamLimits(minimum_correlation=0)),))
    r=inspect_instrument_quality(b,policy);assert {f.code for f in r.streams[0].findings}=={'stereo-correlation'}
    with pytest.raises(SequenceError):publish_checked_instrument(tmp_path/'a.zip',b,policy,InstrumentArchiveOptions(FrameRegion(0,9)))
    with pytest.raises(AudioIntegrityError):inspect_instrument_quality(b,replace(policy,bundle_sha256='f'*64))


def test_invalid_part_and_mono_correlation():
    b=bundled();region=FrameRegion(0,8)
    for rule in (QualityRule('unknown'),QualityRule(None,StreamLimits(minimum_correlation=0))):
        with pytest.raises(SequenceError):inspect_instrument_quality(b,InstrumentQualityPolicy(b.archive_sha256,region,2,(rule,)))
