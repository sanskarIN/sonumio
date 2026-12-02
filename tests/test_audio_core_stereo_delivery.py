"""Pure numerical stereo gate contract and JSON interoperability regressions."""
from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json
import math
import pytest

from sonumio.audio_core.channel_relationships import (
    ChannelPairReport,ChannelRelationshipReport,
)
from sonumio.audio_core.errors import AudioContractError,AudioIntegrityError,AudioLimitError
from sonumio.audio_core.stereo_delivery import (
    StereoDeliveryPolicy,VerifiedStereoDelivery,summarize_stereo,
    evaluate_stereo_policy,parse_stereo_policy,MAX_POLICY_BYTES,POLICY_FORMAT,
)


def report(*,corr=.8,retention=.9,left=.2,right=.15,dc=(0.,0.)):
    pair=ChannelPairReport(0,1,corr,.1,.15,retention)
    return ChannelRelationshipReport(48000,2,48000,(left,right),tuple(dc),(pair,))


def test_perfect_in_phase_stereo_quality_metrics():
    q=summarize_stereo(report(corr=1.,retention=1.,left=.2,right=.2))
    assert q.centered_correlation==1
    assert q.equal_mix_retention==1
    assert q.channel_imbalance_db==0
    assert q.channel_dc_difference==0


def test_negative_correlation_and_mono_collapse_are_pure_numeric():
    p=StereoDeliveryPolicy(minimum_centered_correlation=0.,minimum_equal_mix_retention=.5)
    findings=evaluate_stereo_policy(p,report(corr=-1.,retention=0.))
    assert {x.code for x in findings}=={'stereo-correlation-low','mono-retention-low'}
    assert all(f.relation=='minimum' for f in findings)


def test_stereo_channel_imbalance_in_db():
    summary=summarize_stereo(report(left=.4,right=.2))
    assert summary.channel_imbalance_db==pytest.approx(20*math.log10(2))
    issue=evaluate_stereo_policy(StereoDeliveryPolicy(maximum_channel_imbalance_db=3.),
                                 report(left=.4,right=.2))
    assert [x.code for x in issue]==['channel-imbalance-high']


def test_difference_in_channel_dc_is_checked():
    issues=evaluate_stereo_policy(StereoDeliveryPolicy(maximum_dc_difference=.03),
                report(dc=(.05,-.02)))
    assert issues[0].code=='dc-channel-difference-high'
    assert issues[0].measured==pytest.approx(.07)


def test_minimum_rms_of_both_channels():
    issues=evaluate_stereo_policy(StereoDeliveryPolicy(minimum_channel_rms=.1),
                report(left=.05,right=.2))
    assert [x.code for x in issues]==['channel-rms-low']


def test_unmeasurable_silent_correlation_fails_closed():
    q=report(corr=None,retention=None,left=0.,right=0.)
    assert summarize_stereo(q).channel_imbalance_db==0.
    policy=StereoDeliveryPolicy(minimum_centered_correlation=.1,
                                minimum_equal_mix_retention=.1)
    issues=evaluate_stereo_policy(policy,q)
    assert len(issues)==2
    assert all(x.measured is None for x in issues)


def test_one_silent_channel_has_undefined_imbalance():
    q=report(left=.1,right=0.)
    summary=summarize_stereo(q)
    assert summary.channel_imbalance_db is None
    issues=evaluate_stereo_policy(StereoDeliveryPolicy(maximum_channel_imbalance_db=10.),q)
    assert issues[0].measured is None


def test_empty_policy_does_not_automatically_reject():
    assert evaluate_stereo_policy(StereoDeliveryPolicy(),report(corr=-1.,retention=0.))==()


def test_policy_round_trip_and_canonical_hash():
    p=StereoDeliveryPolicy(minimum_centered_correlation=-.2,
                           minimum_equal_mix_retention=.6,
                           maximum_channel_imbalance_db=12.,
                           maximum_dc_difference=.04,
                           minimum_channel_rms=.02)
    assert parse_stereo_policy(p.encode())==p
    assert json.loads(p.encode())['format']==POLICY_FORMAT
    assert p.sha256==sha256(p.encode()).hexdigest()


def test_report_digest_reproducibility():
    q=report()
    policy=StereoDeliveryPolicy()
    obj=VerifiedStereoDelivery('a'*64,48000,2,48000,policy.sha256,q,
                               summarize_stereo(q),())
    assert obj.passed
    doc=obj.as_dict()
    assert doc['source_verified'] is True
    assert doc['physical_phase_measured'] is False
    assert doc['perceptual_quality_assessed'] is False
    assert obj.digest==obj.digest
    assert len(obj.digest)==64


@pytest.mark.parametrize('field,bad',[
    ('minimum_centered_correlation',-1.1),
    ('minimum_centered_correlation',True),
    ('minimum_centered_correlation',float('nan')),
    ('minimum_equal_mix_retention',1.1),
    ('minimum_equal_mix_retention',-1.),
    ('maximum_channel_imbalance_db',121.),
    ('maximum_channel_imbalance_db',float('inf')),
    ('maximum_dc_difference',-1.),
    ('maximum_dc_difference',2.1),
    ('minimum_channel_rms',-1.),
])
def test_invalid_policy_params(field,bad):
    with pytest.raises(AudioContractError):StereoDeliveryPolicy(**{field:bad})


@pytest.mark.parametrize('raw',[
    b'',b'NaN',b'[]',b'null',b'not JSON',b'{}',
    b'{"format":"wrong","limits":{}}',
    b'{"format":"sonumio-stereo-numerical-delivery-policy-v1","limits":{"bad":2}}',
    b'{"format":"sonumio-stereo-numerical-delivery-policy-v1","limits":{"minimum_channel_rms":NaN}}',
    b'{"format":"sonumio-stereo-numerical-delivery-policy-v1","limits":{"minimum_channel_rms":0,"minimum_channel_rms":1}}',
])
def test_invalid_json_rejected(raw):
    with pytest.raises((AudioContractError,AudioLimitError)):
        parse_stereo_policy(raw)


def test_encoded_byte_limit_rejected():
    with pytest.raises(AudioLimitError):parse_stereo_policy(b' '*(MAX_POLICY_BYTES+1))


def test_non_stereo_relationship_report_is_rejected():
    q=ChannelRelationshipReport(48000,1,48000,(.2,),(0.,),())
    with pytest.raises(AudioContractError):summarize_stereo(q)


def test_invalid_report_fields_rejected():
    q=report()
    with pytest.raises(AudioIntegrityError):summarize_stereo(replace(q,channel_rms=(float('nan'),.1)))
    with pytest.raises(AudioIntegrityError):summarize_stereo(report(corr=2.))
    with pytest.raises(AudioIntegrityError):summarize_stereo(report(retention=-.2))
