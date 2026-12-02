"""Rigorous numerical regression tests for source-verified stereo release comparisons."""
from dataclasses import asdict, replace
import json
import math
import pytest

from sonumio.audio_core.errors import AudioContractError, AudioIntegrityError
from sonumio.audio_core.stereo_delivery import StereoNumericalSummary
from sonumio.audio_core.stereo_compare import (
    POLICY_FORMAT, StereoComparisonPolicy, parse_stereo_comparison_policy,
    stereo_comparison_metrics, evaluate_stereo_comparison,
)


def summary(*, correlation=.8, retention=.94, imbalance=1.5,
            dc=.01, minrms=.3, left=.5, right=.4):
    return StereoNumericalSummary(correlation, retention, imbalance, dc,
                                  minrms, left, right)


def compare(reference=None, candidate=None, policy=None, rf=48000, cf=48000):
    if reference is None: reference=summary()
    if candidate is None: candidate=summary()
    if policy is None: policy=StereoComparisonPolicy()
    return evaluate_stereo_comparison(policy, reference, candidate,
                                      reference_frames=rf,candidate_frames=cf)


def test_identity_produces_zero_deltas_and_passes_all_gates():
    policy=StereoComparisonPolicy(maximum_correlation_drop=0,
        maximum_mono_retention_drop=0,maximum_channel_imbalance_increase_db=0,
        maximum_channel_dc_difference_increase=0,
        maximum_min_channel_rms_drop_db=0, maximum_lr_balance_shift_db=0,
        maximum_frame_difference=0,forbid_strong_correlation_sign_flip=True)
    metrics,findings=compare(policy=policy)
    assert findings==()
    for field in ('correlation_change','correlation_drop','mono_retention_change',
                  'mono_retention_drop','channel_imbalance_change_db',
                  'channel_dc_difference_change','minimum_channel_rms_change_db',
                  'lr_balance_shift_db'):
        assert getattr(metrics,field)==pytest.approx(0,abs=1e-12)
    assert metrics.strong_correlation_sign_flip is False


def test_all_numerical_findings_are_reported_and_unit_labeled():
    ref=summary(correlation=.9,retention=.95,imbalance=0,dc=0,
                minrms=.4,left=.5,right=.5)
    cand=summary(correlation=-.8,retention=.7,imbalance=10,
                 dc=.2,minrms=.1,left=.5,right=.05)
    policy=StereoComparisonPolicy(maximum_correlation_drop=.1,
        maximum_mono_retention_drop=.1,maximum_channel_imbalance_increase_db=2,
        maximum_channel_dc_difference_increase=.01,
        maximum_min_channel_rms_drop_db=3,maximum_lr_balance_shift_db=4,
        maximum_frame_difference=1,forbid_strong_correlation_sign_flip=True)
    metrics,findings=compare(ref,cand,policy,rf=48000,cf=48003)
    assert metrics.correlation_drop==pytest.approx(1.7)
    assert metrics.mono_retention_drop==pytest.approx(.25)
    assert metrics.minimum_channel_rms_drop_db==pytest.approx(20*math.log10(4))
    assert metrics.frame_difference==3
    assert {f.code for f in findings}=={
        'correlation-drop','mono-retention-drop','channel-imbalance-increase',
        'dc-difference-increase','minimum-rms-drop','left-right-balance-shift',
        'frame-difference','strong-correlation-sign-flip'
    }
    assert all(f.limit>=0 for f in findings)


def test_candidate_improvements_do_not_trigger_one_sided_gates():
    policy=StereoComparisonPolicy(maximum_correlation_drop=0,
       maximum_mono_retention_drop=0,maximum_channel_imbalance_increase_db=0,
       maximum_channel_dc_difference_increase=0,maximum_min_channel_rms_drop_db=0)
    ref=summary(correlation=.1,retention=.7,imbalance=8,dc=.4,
                minrms=.1,left=.3,right=.2)
    cand=summary(correlation=.8,retention=.99,imbalance=1,dc=.01,
                 minrms=.5,left=.7,right=.6)
    metrics,findings=compare(ref,cand,policy)
    assert metrics.correlation_drop<0
    assert metrics.mono_retention_drop<0
    assert metrics.channel_imbalance_increase_db<0
    assert metrics.minimum_channel_rms_drop_db<0
    assert findings==()


@pytest.mark.parametrize('corr_before,corr_after,expected',[ (.9,-.7,True),(-.8,.9,True),(.4,-.9,False),(.8,.3,False),(-.8,-.9,False),(.5,-.5,True)])
def test_strong_correlation_sign_flips(corr_before,corr_after,expected):
    a=summary(correlation=corr_before)
    b=summary(correlation=corr_after)
    metrics,_=compare(a,b)
    assert metrics.strong_correlation_sign_flip is expected


def test_undefined_strong_correlation_fails_optional_gate():
    a=summary(correlation=None)
    b=summary(correlation=.9)
    policy=StereoComparisonPolicy(forbid_strong_correlation_sign_flip=True)
    _,findings=compare(a,b,policy)
    assert [finding.code for finding in findings]==['strong-correlation-sign-flip']


@pytest.mark.parametrize('name,value',[
 ('maximum_correlation_drop',-1),
 ('maximum_mono_retention_drop',2),
 ('maximum_channel_imbalance_increase_db',121),
 ('maximum_channel_dc_difference_increase',2.01),
 ('maximum_min_channel_rms_drop_db',float('nan')),
 ('maximum_lr_balance_shift_db',float('inf')),
 ('maximum_frame_difference',True),
 ('maximum_frame_difference',-1),
 ('forbid_strong_correlation_sign_flip',1),
 ('minimum_strong_correlation',1.5),
 ('minimum_strong_correlation',False),
])
def test_invalid_policy_rejected(name,value):
    with pytest.raises(AudioContractError): StereoComparisonPolicy(**{name:value})


@pytest.mark.parametrize('name,value',[('centered_correlation',2),('equal_mix_retention',-1),
 ('channel_imbalance_db',121),('channel_dc_difference',float('inf')),
 ('minimum_channel_rms',float('nan')),('left_rms',True),('right_rms',11)])
def test_invalid_source_numerical_metrics_rejected(name,value):
    with pytest.raises(AudioIntegrityError):
        compare(replace(summary(),**{name:value}))


def test_undefined_metrics_fail_optional_rules():
    ref=summary(correlation=None,retention=None,imbalance=None,minrms=0,left=0,right=0)
    cand=summary(correlation=.3,retention=.9,imbalance=1,minrms=.2,left=.2,right=.2)
    policy=StereoComparisonPolicy(maximum_correlation_drop=0,
       maximum_mono_retention_drop=0,maximum_channel_imbalance_increase_db=0,
       maximum_min_channel_rms_drop_db=0,maximum_lr_balance_shift_db=0)
    metrics,findings=compare(ref,cand,policy)
    assert metrics.correlation_change is None
    assert metrics.lr_balance_shift_db is None
    assert {f.code for f in findings}=={'correlation-drop','mono-retention-drop',
        'channel-imbalance-increase','minimum-rms-drop','left-right-balance-shift'}


def test_policy_round_trip_and_reproducible_digest():
    policy=StereoComparisonPolicy(maximum_correlation_drop=.3,forbid_strong_correlation_sign_flip=True)
    assert parse_stereo_comparison_policy(policy.encode())==policy
    assert parse_stereo_comparison_policy(policy.encode()).sha256==policy.sha256
    assert json.loads(policy.encode())['format']==POLICY_FORMAT


@pytest.mark.parametrize('payload',[
 b'',b'{}',b'[]',b'null',b'{"format":"bad","limits":{}}',
 b'{"format":"sonumio-stereo-release-comparison-policy-v1","limits":{"unexpected":3}}',
 b'{"format":"sonumio-stereo-release-comparison-policy-v1","limits":{"maximum_correlation_drop":NaN}}',
 b'{"format":"sonumio-stereo-release-comparison-policy-v1","limits":{},"limits":{}}',
 b'\xff',
])
def test_policy_rejects_invalid_data(payload):
    with pytest.raises(AudioContractError):parse_stereo_comparison_policy(payload)


def test_degenerate_zero_signals_have_missing_ratios():
    silent=summary(correlation=None,retention=None,imbalance=0,dc=0,minrms=0,left=0,right=0)
    metrics,findings=compare(silent,silent)
    assert metrics.minimum_channel_rms_change_db is None
    assert metrics.lr_balance_shift_db is None
    assert findings==()


@pytest.mark.parametrize('rf,cf',[(0,1),(1,0),(True,1),(1,True),(-1,1),(1,120*192000+1)])
def test_invalid_frame_counts_are_rejected(rf,cf):
    with pytest.raises(AudioContractError):compare(rf=rf,cf=cf)
