"""Pure verified-audit comparison and strict policy regression tests."""
from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json

import pytest

from sonumio.audio_core.delivery_audit import (
    DeliveryPolicy, DeliveryAuditOptions, VerifiedDeliveryAudit,
)
from sonumio.audio_core.delivery_compare import (
    COMPARISON_FORMAT, MAX_COMPARISON_POLICY_BYTES,
    ComparisonPolicy, VerifiedDeliveryComparison,
    evaluate_comparison, parse_comparison_policy,
)
from sonumio.audio_core.errors import AudioContractError, AudioLimitError
from sonumio.audio_core.quality import QualityReport


def audit(*, digest='a'*64, integrated=-20., momentary=-18., lra=6.,
          peak=.6, estimated=.71, dc=.004, clip=0., rms=.15,
          frames=48000, channels=2, include_lra=True, include_peak=True):
    quality = QualityReport(48000, frames, channels, peak, rms, dc, clip,
                            .8, 0., 0., tuple())
    return VerifiedDeliveryAudit(
        digest, 48000, channels, frames, 16, 44+frames*channels*2,
        DeliveryPolicy().sha256, DeliveryAuditOptions(), quality,
        {'integrated_lkfs': integrated, 'maximum_momentary_lkfs': momentary},
        {'range_lu': lra} if include_lra else None,
        {'estimated_peak':estimated} if include_peak else None,
        tuple(),
    )


def test_policy_roundtrip_and_hash():
    policy=ComparisonPolicy(maximum_abs_integrated_shift_lu=1.5,
                            maximum_abs_rms_shift_db=3., maximum_lra_increase_lu=2.,
                            maximum_sample_peak_increase=.1, require_same_frames=False)
    assert parse_comparison_policy(policy.encode())==policy
    assert policy.sha256==sha256(policy.encode()).hexdigest()
    assert json.loads(policy.encode())['format']==COMPARISON_FORMAT


def test_defaults_are_noninvasive():
    p=ComparisonPolicy()
    deltas,findings=evaluate_comparison(p,audit(),audit(digest='b'*64))
    assert findings==()
    assert len(deltas)==9
    assert all(item.signed_change==0 for item in deltas)


@pytest.mark.parametrize('option,baseline,candidate,expected',[
    ('maximum_abs_integrated_shift_lu',audit(integrated=-20),audit(integrated=-17), 'integrated-loudness-shift'),
    ('maximum_momentary_increase_lu',audit(momentary=-18),audit(momentary=-15), 'momentary-loudness-increase'),
    ('maximum_lra_increase_lu',audit(lra=4),audit(lra=9), 'loudness-range-increase'),
    ('maximum_sample_peak_increase',audit(peak=.6),audit(peak=.9), 'sample-peak-increase'),
    ('maximum_estimated_peak_increase',audit(estimated=.7),audit(estimated=.98), 'estimated-peak-increase'),
    ('maximum_absolute_dc_increase',audit(dc=.01),audit(dc=.06), 'dc-increase'),
    ('maximum_clipping_fraction_increase',audit(clip=0.),audit(clip=.03), 'clip-fraction-increase'),
    ('maximum_abs_rms_shift_db',audit(rms=.1),audit(rms=.2), 'rms-shift'),
    ('maximum_abs_frame_delta',audit(frames=48000),audit(frames=47500), 'frame-delta'),
])
def test_each_regression_code(option,baseline,candidate,expected):
    policy=ComparisonPolicy(**{option:0},require_same_frames=False)
    _,issues=evaluate_comparison(policy,baseline,candidate)
    assert any(issue.code==expected for issue in issues)
    assert all(issue.measured is None or issue.measured>issue.limit for issue in issues)


def test_negative_signed_increase_is_permitted():
    baseline=audit(integrated=-20,momentary=-12,peak=.9,estimated=1.02,dc=.03,clip=.04,lra=12)
    candidate=audit(digest='b'*64,integrated=-20,momentary=-21,peak=.4,estimated=.5,
                    dc=.01,clip=0.,lra=5.)
    strict=ComparisonPolicy(maximum_momentary_increase_lu=0,
        maximum_lra_increase_lu=0,maximum_sample_peak_increase=0,
        maximum_estimated_peak_increase=0,maximum_absolute_dc_increase=0,
        maximum_clipping_fraction_increase=0)
    _,issues=evaluate_comparison(strict,baseline,candidate)
    assert issues==()


def test_equal_source_hash_and_digest_are_serialized():
    before=audit()
    after=audit()
    policy=ComparisonPolicy()
    changes,issues=evaluate_comparison(policy,before,after)
    report=VerifiedDeliveryComparison(before,after,policy.sha256,changes,issues)
    value=report.as_dict()
    assert value['both_sources_verified'] is True
    assert value['identical_source_bytes'] is True
    assert report.passed
    assert len(report.digest)==64
    assert report.digest==report.digest
    assert 'baseline_audit' not in value
    assert 'baseline_audit' in report.as_dict(include_audits=True)
    assert value['human_quality_comparison_performed'] is False


def test_frame_mismatch_defaults_to_failure():
    _,issues=evaluate_comparison(ComparisonPolicy(),audit(frames=48000),
                                 audit(frames=48001))
    assert [issue.code for issue in issues]==['duration-changed']


def test_channel_mismatch_defaults_to_failure():
    _,issues=evaluate_comparison(ComparisonPolicy(),audit(channels=1),
                                 audit(channels=2))
    assert [issue.code for issue in issues]==['channel-topology-changed']


def test_optional_metrics_missing_fail_closed():
    before=audit(include_peak=False,include_lra=False)
    after=audit(include_peak=False,include_lra=False)
    limits=ComparisonPolicy(maximum_lra_increase_lu=1.,
                            maximum_estimated_peak_increase=0.)
    _,issues=evaluate_comparison(limits,before,after)
    assert {issue.code for issue in issues}=={'loudness-range-increase','estimated-peak-increase'}
    assert all(issue.measured is None for issue in issues)


def test_undefined_rms_delta_is_not_zero():
    _,issues=evaluate_comparison(ComparisonPolicy(maximum_abs_rms_shift_db=3.),
        audit(rms=0.),audit(rms=.1))
    assert issues[0].code=='rms-shift'
    assert issues[0].measured is None


@pytest.mark.parametrize('name,value',[
    ('maximum_abs_integrated_shift_lu',True),
    ('maximum_momentary_increase_lu',float('nan')),
    ('maximum_lra_increase_lu',-1.),
    ('maximum_sample_peak_increase',11.),
    ('maximum_estimated_peak_increase',float('inf')),
    ('maximum_absolute_dc_increase',-1),
    ('maximum_clipping_fraction_increase',1.1),
    ('maximum_abs_rms_shift_db',-1),
    ('maximum_abs_frame_delta',-1),
    ('maximum_abs_frame_delta',2.5),
    ('require_same_frames',1),
    ('require_same_channels',None),
])
def test_invalid_policy_field_rejected(name,value):
    with pytest.raises(AudioContractError):ComparisonPolicy(**{name:value})


@pytest.mark.parametrize('raw',[
    b'', b'[]', b'null', b'NaN', b'notjson',
    b'{"format":"wrong","limits":{}}',
    b'{"format":"sonumio-audio-delivery-comparison-policy-v1","limits":{"typo":1}}',
    b'{"format":"sonumio-audio-delivery-comparison-policy-v1","limits":[],"extra":true}',
    b'{"format":"sonumio-audio-delivery-comparison-policy-v1","limits":{"require_same_frames":false,"require_same_frames":true}}',
    b'{"format":"sonumio-audio-delivery-comparison-policy-v1","limits":{"maximum_abs_rms_shift_db":NaN}}',
])
def test_bad_policy_json_rejected(raw):
    with pytest.raises((AudioContractError,AudioLimitError)):
        parse_comparison_policy(raw)


def test_policy_size_cap():
    with pytest.raises(AudioLimitError):parse_comparison_policy(b' '*(MAX_COMPARISON_POLICY_BYTES+1))
