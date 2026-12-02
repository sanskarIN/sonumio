"""Offline report view: strict schemas, HTML escaping, provenance caveats."""
from __future__ import annotations

from hashlib import sha256
import json
import pytest

from sonumio.audio_core.delivery_report_html import (
    STEREO_COMPARE,STEREO_COMPARE_BATCH,REPORT_TYPES,ReportHtmlError,
    parse_pinned_report_json,normalize_report,render_pinned_report_json,
)
from sonumio.audio_core.stereo_delivery import StereoNumericalSummary
from sonumio.audio_core.stereo_compare import (
    StereoComparisonPolicy,VerifiedStereoComparison,evaluate_stereo_comparison,
)


def summary(*,correlation=.8,retention=.85,imbalance=.5,left=.2,right=.19):
    return StereoNumericalSummary(correlation,retention,imbalance,.01,
                                  min(left,right),left,right)


def document():
    base=summary()
    cand=summary(correlation=-.8,retention=.15,imbalance=2.,left=.19,right=.1)
    policy=StereoComparisonPolicy(maximum_correlation_drop=.1,
        maximum_mono_retention_drop=.1,forbid_strong_correlation_sign_flip=True)
    metrics,findings=evaluate_stereo_comparison(policy,base,cand,
        reference_frames=48000,candidate_frames=48010)
    report=VerifiedStereoComparison('a'*64,'b'*64,48000,48010,48000,
        policy.sha256,base,cand,metrics,findings)
    return report.as_dict()


def batch():
    item=document()
    return {'protocol':STEREO_COMPARE_BATCH,'all_sources_verified':True,
            'manifest_sha256':'c'*64,'policy_sha256':'d'*64,
            'pair_count':1,'passed':item['passed'],
            'pairs':[{'label':'trackA','comparison':item,'passed':item['passed']}]}


def render(doc):
    raw=json.dumps(doc,sort_keys=True,allow_nan=False).encode('utf-8')
    return render_pinned_report_json(raw,expected_sha256=sha256(raw).hexdigest())


def test_stereo_compare_html_has_reference_candidate_and_values():
    markup=render(document())
    assert '<!doctype html>' in markup
    assert 'Stereo release numerical comparison' in markup
    assert 'Correlation drop' in markup
    assert 'Mono fold-down retention drop' in markup
    assert 'Strong correlation sign flip' in markup
    assert 'Reference WAV SHA256' in markup
    assert 'Candidate WAV SHA256' in markup
    assert 'not a new source verification' in markup
    assert 'script-src' in markup
    assert '<script>' not in markup


def test_stereo_batch_html_has_aggregate_findings_and_labels():
    markup=render(batch())
    assert 'All-or-nothing' in markup
    assert 'trackA' in markup
    assert 'Mono retention drop' in markup
    assert 'Manifest SHA256' in markup
    assert 'This HTML conversion authenticates only the JSON bytes' in markup


def test_reports_are_registered_without_breaking_old_protocols():
    assert STEREO_COMPARE in REPORT_TYPES
    assert STEREO_COMPARE_BATCH in REPORT_TYPES
    assert len(REPORT_TYPES)>=9


def test_html_escapes_untrusted_batch_label():
    doc=batch()
    doc['pairs'][0]['label']='<img src=x onerror=alert(1)>'
    markup=render(doc)
    assert '&lt;img src=x onerror=alert(1)&gt;' in markup
    assert '<img src=x' not in markup


def test_sha_mismatch_rejected_before_rendering():
    raw=json.dumps(document()).encode()
    with pytest.raises(ReportHtmlError,match='SHA256'):
        render_pinned_report_json(raw,expected_sha256='0'*64)


def test_duplicate_json_keys_rejected():
    raw=b'{"protocol":"x","protocol":"x"}'
    with pytest.raises(ReportHtmlError,match='Duplicate'):
        parse_pinned_report_json(raw,expected_sha256=sha256(raw).hexdigest())


@pytest.mark.parametrize('key,bad',[('source_verified',False),
    ('both_sources_verified',False),('reference_sha256','wrong'),
    ('candidate_sha256','wrong'),('channels',1),('findings',None),
    ('metrics',None),('reference',None),('candidate',None),
    ('policy_sha256',None)])
def test_stereo_report_schema_rejects_malformed_evidence(key,bad):
    doc=document()
    doc[key]=bad
    with pytest.raises(ReportHtmlError):render(doc)


@pytest.mark.parametrize('key,bad',[('correlation_drop',float('nan')),
 ('mono_retention_drop',float('inf')),('frame_difference',-10e10),
 ('strong_correlation_sign_flip','yes'),('lr_balance_shift_db',True)])
def test_invalid_stereo_metric_format_rejected(key,bad):
    doc=document()
    doc['metrics'][key]=bad
    with pytest.raises((ReportHtmlError,ValueError)):render(doc)


@pytest.mark.parametrize('key,bad',[('all_sources_verified',False),
 ('manifest_sha256','bad'),('policy_sha256','bad'),('pair_count',2),
 ('pairs',[]),('passed','yes')])
def test_batch_schema_rejects_false_integrity(key,bad):
    doc=batch()
    doc[key]=bad
    with pytest.raises(ReportHtmlError):render(doc)


def test_batch_rejects_inner_forged_verification():
    doc=batch()
    doc['pairs'][0]['comparison']['both_sources_verified']=False
    with pytest.raises(ReportHtmlError):render(doc)


def test_batch_rejects_forged_inner_digest():
    doc=batch()
    doc['pairs'][0]['comparison']['candidate_sha256']='???'
    with pytest.raises(ReportHtmlError):render(doc)


def test_batch_rejects_conflicting_item_status():
    doc=batch()
    doc['pairs'][0]['passed']=not doc['pairs'][0]['comparison']['passed']
    with pytest.raises(ReportHtmlError):render(doc)


def test_batch_rejects_nested_wrong_protocol():
    doc=batch()
    doc['pairs'][0]['comparison']['protocol']='unknown'
    with pytest.raises(ReportHtmlError):render(doc)


def test_batch_escapes_html_without_exec():
    html=render(batch())
    assert '<script' not in html
    assert 'unsafe-inline' in html  # inline CSS only, scripts still disabled
    assert 'script-src \'none\'' in html
