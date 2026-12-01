from dataclasses import replace
import json

import numpy as np
import pytest

from sonumio.audio_core.contracts import make_buffer
from sonumio.audio_core.errors import AudioContractError, AudioIntegrityError
from sonumio.audio_core.sample_mix_quality import (StreamLimits, QualityRule, MixQualityPolicy,
    evaluate_quality, inspect_mix_quality, parse_quality_policy, publish_checked_mix)
from sonumio.audio_core.sample_preview_waveform import inspect_waveform
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_preview import FrameRegion
from test_audio_core_sample_mix_archive import fixture


def meter(values,bins=2,start=10):
    return inspect_waveform(make_buffer(np.array(values,dtype=np.float32),8000),bins,start_frame=start)


def test_channel_limits_and_absolute_peak():
    wave=meter([[0.,2.,-1.,1.]])
    limits=StreamLimits(maximum_peak=.9,maximum_rms=.8,maximum_abs_dc=.2,maximum_rail_fraction=.2)
    result=evaluate_quality(QualityRule(None,limits),wave)
    findings={f.code:f for f in result.findings}
    assert set(findings)=={'peak','rms-high','absolute-dc','overrange-fraction','rail-fraction'}
    assert findings['peak'].measured==2
    assert findings['absolute-dc'].measured==.5
    assert findings['overrange-fraction'].measured==.25
    assert findings['rail-fraction'].measured==.5
    assert all(f.region==FrameRegion(10,14) for f in findings.values())
    assert not result.passed


def test_minimum_rms_and_boundary_equality():
    wave=meter([[.5,-.5,.5,-.5]])
    assert evaluate_quality(QualityRule(None,StreamLimits(maximum_peak=.5,minimum_rms=.5,maximum_rms=.5)),wave).passed
    report=evaluate_quality(QualityRule(None,StreamLimits(minimum_rms=.6)),wave)
    assert report.findings[0].code=='rms-low'


def test_quiet_bins_merge_with_absolute_frames():
    wave=meter([[0,0,0,0,1,1,0,0]],4,100)
    report=evaluate_quality(QualityRule(None,StreamLimits(quiet_peak=0.,maximum_quiet_frames=2)),wave)
    assert report.quiet_regions==(FrameRegion(100,104),FrameRegion(106,108))
    assert len(report.findings)==1 and report.findings[0].region==FrameRegion(100,104)
    assert report.findings[0].measured==4


def test_stereo_phase_and_undefined_correlations():
    wave=meter([[1,-1,0,0,.5,.5,1,-1],[-1,1,0,0,.5,.5,1,-1]],4)
    limits=StreamLimits(minimum_correlation=.5,correlation_minimum_rms=.1)
    result=evaluate_quality(QualityRule(None,limits),wave)
    assert result.correlation_bins_checked==3 and result.correlation_bins_skipped==1
    assert [f.code for f in result.findings]==['stereo-correlation','undefined-correlation']
    assert result.findings[0].measured==pytest.approx(-1.)
    assert result.findings[1].measured is None


@pytest.mark.parametrize('values',[{'maximum_peak':-1},{'minimum_rms':.9,'maximum_rms':.1},
    {'maximum_overrange_fraction':1.1},{'quiet_peak':0.},{'maximum_quiet_frames':3},
    {'minimum_correlation':2},{'maximum_abs_dc':float('nan')},{'maximum_peak':True}])
def test_invalid_limits(values):
    with pytest.raises(SequenceError):
        StreamLimits(**values)


def test_mono_rejects_stereo_policy():
    with pytest.raises(SequenceError,match='stereo'):
        evaluate_quality(QualityRule(None,StreamLimits(minimum_correlation=0.)),meter([[0,1,0,1]]))


def policy_fixture():
    b,r=fixture()
    policy=MixQualityPolicy(b.archive_sha256,r.sha256,4,(QualityRule(),QualityRule('a'),QualityRule('b')))
    return b,r,policy


def test_policy_roundtrip_and_block_boundary_invariance():
    b,r,p=policy_fixture();assert parse_quality_policy(p.encode())==p
    result=inspect_mix_quality(b,r,p)
    other=replace(r,options=replace(r.options,block_frames=3))
    compared=inspect_mix_quality(b,other,replace(p,recipe_sha256=other.sha256))
    assert result.streams==compared.streams
    assert result.sha256==inspect_mix_quality(b,r,p).sha256
    assert not result.as_dict()['true_peak_measured']
    assert not result.as_dict()['perceptual_quality_verified']


@pytest.mark.parametrize('field',['bundle_sha256','recipe_sha256'])
def test_quality_source_guards(field):
    b,r,p=policy_fixture()
    with pytest.raises(AudioIntegrityError):
        inspect_mix_quality(b,r,replace(p,**{field:'0'*64}))


def test_policy_rejects_unknown_stream_and_duplicate_rules():
    b,r,p=policy_fixture()
    with pytest.raises(SequenceError):
        replace(p,rules=(QualityRule(),QualityRule()))
    with pytest.raises(SequenceError,match='unretained'):
        inspect_mix_quality(b,r,replace(p,rules=(QualityRule('unknown'),)))


def test_checked_publication_fail_closed(tmp_path):
    b,r,p=policy_fixture();path=tmp_path/'mix.zip'
    rejected=replace(p,rules=(QualityRule(None,StreamLimits(maximum_peak=0.)),))
    assert not inspect_mix_quality(b,r,rejected).passed
    with pytest.raises(AudioContractError,match='quality gate failed'):
        publish_checked_mix(path,b,r,rejected)
    assert not path.exists()
    with pytest.raises(AudioIntegrityError):
        publish_checked_mix(path,b,r,p,expected_sha256='0'*64)
    assert not path.exists()
    result=publish_checked_mix(path,b,r,p)
    assert result.quality.passed and result.archive.bytes_written==path.stat().st_size
    original=path.read_bytes()
    with pytest.raises(AudioContractError):
        publish_checked_mix(path,b,r,rejected,overwrite=True)
    assert path.read_bytes()==original
