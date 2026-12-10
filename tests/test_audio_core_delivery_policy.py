"""Strict delivery policy, pure numerical gate and canonical receipt tests."""
from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json
from types import SimpleNamespace

import pytest

from sonumio.audio_core.errors import AudioContractError, AudioIntegrityError, AudioLimitError
from sonumio.audio_core.quality import QualityReport
from sonumio.audio_core.interpolated_peak import PeakEstimateSettings
from sonumio.audio_core.delivery_audit import (
    DeliveryPolicy, DeliveryAuditOptions, DeliveryFinding,
    VerifiedDeliveryAudit, _check_gate, evaluate_delivery_policy,
    parse_delivery_policy, MAX_POLICY_BYTES, POLICY_FORMAT,
)


def _quality(*, frames=20000, channels=2, peak=.75, dc=.002, clipping=0.):
    return QualityReport(48000,frames,channels,peak,.2,dc,clipping,.7,.001,1.,tuple())


def _loudness(*, frames=20000, integrated=-21., momentary=-19.):
    return SimpleNamespace(frames=frames,integrated_lkfs=integrated,
                           maximum_momentary_lkfs=momentary)


def _lra(*, frames=20000, channels=2, range_lu=8.):
    return SimpleNamespace(frames=frames,channels=channels,range_lu=range_lu)


def _peak(*, frames=20000, channels=2, estimated=0.8):
    return SimpleNamespace(frames=frames,channels=channels,estimated_peak=estimated)


def test_empty_policy_is_explicitly_opt_in():
    policy=DeliveryPolicy()
    assert policy.needs_lra is False
    assert policy.needs_peak_estimate is False
    assert evaluate_delivery_policy(policy,_quality(),_loudness(),None,None)==()


def test_roundtrip_and_canonical_digest():
    policy=DeliveryPolicy(minimum_integrated_lkfs=-26.,maximum_integrated_lkfs=-18.,
                          maximum_loudness_range_lu=12.,maximum_sample_peak=.95,
                          maximum_estimated_peak=1.0,minimum_frames=500)
    encoded=policy.encode()
    assert parse_delivery_policy(encoded)==policy
    assert json.loads(encoded)['format']==POLICY_FORMAT
    assert policy.sha256==sha256(encoded).hexdigest()
    assert encoded==policy.encode()


def test_all_present_limits_can_pass():
    policy=DeliveryPolicy(minimum_integrated_lkfs=-24.,maximum_integrated_lkfs=-20.,
        maximum_loudness_range_lu=12.,maximum_momentary_lkfs=-18.,
        maximum_sample_peak=.85,maximum_estimated_peak=.91,
        maximum_absolute_dc=.01,maximum_clipping_fraction=.002,
        minimum_frames=15000)
    result=evaluate_delivery_policy(policy,_quality(),_loudness(integrated=-21.,momentary=-19.),
                                    _lra(),_peak())
    assert result==()


def test_every_numerical_metric_fails_with_named_finding():
    # A policy may not contain mutually contradictory integrated bounds.
    with pytest.raises(AudioContractError):
        DeliveryPolicy(minimum_integrated_lkfs=-19.,maximum_integrated_lkfs=-23.)


@pytest.mark.parametrize('field,value,expected_code',[
    ('minimum_integrated_lkfs',-19.,'integrated-lkfs-low'),
    ('maximum_integrated_lkfs',-23.,'integrated-lkfs-high'),
    ('maximum_loudness_range_lu',5.,'loudness-range-high'),
    ('maximum_momentary_lkfs',-22.,'momentary-lkfs-high'),
    ('maximum_sample_peak',.5,'sample-peak-high'),
    ('maximum_estimated_peak',.7,'estimated-inter-sample-peak-high'),
    ('maximum_absolute_dc',.001,'dc-absolute-high'),
    ('maximum_clipping_fraction',0.,'clip-fraction-high'),
    ('minimum_frames',25000,'duration-frames-low'),
])
def test_one_violating_gate_produces_specific_finding(field,value,expected_code):
    policy=DeliveryPolicy(**{field:value})
    result=evaluate_delivery_policy(policy,_quality(clipping=.0001),
                                    _loudness(),_lra(),_peak())
    assert len(result)==1
    assert result[0].code==expected_code
    assert result[0].unit in ('LKFS','LU','linear','fraction','frames')
    assert result[0].relation in ('minimum','maximum')


def test_insufficient_loudness_measurement_fails_closed():
    policy=DeliveryPolicy(minimum_integrated_lkfs=-50.)
    result=evaluate_delivery_policy(policy,_quality(),_loudness(integrated=None),None,None)
    assert result[0].measured is None
    assert result[0].code=='integrated-lkfs-low'


def test_lra_gate_needs_real_measurement():
    with pytest.raises(AudioContractError,match='LRA gate needs'):
        evaluate_delivery_policy(DeliveryPolicy(maximum_loudness_range_lu=10.),
                                 _quality(),_loudness(),None,None)
    result=evaluate_delivery_policy(DeliveryPolicy(maximum_loudness_range_lu=10.),
                                    _quality(),_loudness(),_lra(range_lu=None),None)
    assert result[0].code=='loudness-range-high'


def test_peak_gate_needs_real_estimate():
    with pytest.raises(AudioContractError,match='peak evidence'):
        evaluate_delivery_policy(DeliveryPolicy(maximum_estimated_peak=1.),
                                 _quality(),_loudness(),None,None)


@pytest.mark.parametrize('mutate',[
    lambda: (_quality(frames=999),_loudness(),None,None),
    lambda: (_quality(),_loudness(),_lra(frames=100),None),
    lambda: (_quality(),_loudness(),None,_peak(channels=1)),
])
def test_inconsistent_metric_clocks_are_rejected(mutate):
    q,l,r,p=mutate()
    with pytest.raises(AudioIntegrityError):
        evaluate_delivery_policy(DeliveryPolicy(),q,l,r,p)


@pytest.mark.parametrize('field,bad',[
    ('minimum_integrated_lkfs',True),('maximum_integrated_lkfs',float('nan')),
    ('maximum_momentary_lkfs',float('inf')),
    ('maximum_loudness_range_lu',-1),('maximum_sample_peak',-1),
    ('maximum_estimated_peak',11),('maximum_absolute_dc',-1),
    ('maximum_clipping_fraction',1.1),('minimum_frames',True),
    ('minimum_frames',0),('minimum_frames',6000000),
])
def test_policy_field_validation(field,bad):
    with pytest.raises(AudioContractError):DeliveryPolicy(**{field:bad})


def test_minimum_integrated_cannot_exceed_maximum():
    with pytest.raises(AudioContractError):
        DeliveryPolicy(minimum_integrated_lkfs=-10.,maximum_integrated_lkfs=-20.)


@pytest.mark.parametrize('data',[
    b'',b'not-json',b'[]',b'{}',b'null',b'NaN',
    b'{"format":"other","limits":{}}',
    b'{"format":"sonumio-audio-delivery-policy-v1","limits":{"unexpected":1}}',
    b'{"format":"sonumio-audio-delivery-policy-v1","limits":{"maximum_sample_peak":NaN}}',
    b'{"format":"sonumio-audio-delivery-policy-v1","limits":[],"unused":1}',
    b'{"format":"sonumio-audio-delivery-policy-v1","limits":{"minimum_frames":1,"minimum_frames":2}}',
])
def test_bad_json_policy_is_rejected(data):
    with pytest.raises((AudioContractError,AudioLimitError)):
        parse_delivery_policy(data)


def test_policy_size_cap():
    with pytest.raises(AudioLimitError):parse_delivery_policy(b' '* (MAX_POLICY_BYTES+1))


def test_custom_audit_options_are_validated():
    assert DeliveryAuditOptions().packet_frames==8192
    assert DeliveryAuditOptions(include_loudness_range=True).include_loudness_range
    for options in [dict(packet_frames=0),dict(packet_frames=True),
                    dict(include_loudness_range=1),
                    dict(include_finite_sinc_peak=1),
                    dict(peak_settings=None)]:
        with pytest.raises(AudioContractError):DeliveryAuditOptions(**options)


def test_findings_have_serializable_named_units():
    finding=DeliveryFinding('sample-peak-high',.99,.9,'maximum','linear')
    assert finding.as_dict()['measured']==.99
    assert finding.as_dict()['unit']=='linear'


def test_policy_with_nonzero_default_is_not_implicitly_strict():
    q=_quality(peak=2.,clipping=.1,dc=.2)
    assert evaluate_delivery_policy(DeliveryPolicy(),q,_loudness(),None,None)==()
