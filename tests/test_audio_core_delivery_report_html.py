"""Pure no-network, escaped and SHA-pinned report HTML regressions."""
from __future__ import annotations

from hashlib import sha256
import json
import pytest

from sonumio.audio_core.delivery_report_html import (
    AUDIT,COMPARE,ALIGNMENT,BATCH_AUDIT,BATCH_COMPARE,MAX_JSON_BYTES,
    ReportHtmlError,parse_pinned_report_json,normalize_report,
    render_pinned_report_json,render_verified_report_html,
)

A='a'*64
B='b'*64
C='c'*64


def audit(*,passed=True,findings=None):
    return {
        'protocol':AUDIT,'passed':passed,'source_verified':True,
        'source_sha256':A,'sample_rate':48000,'channels':2,'frames':48000,
        'quality':{'peak_amplitude':.9,'rms_amplitude':.2,
                   'dc_offset_absolute':.01,'clipping_fraction':0.},
        'integrated_loudness':{'integrated_lkfs':-22.,
                               'maximum_momentary_lkfs':-19.},
        'loudness_range':{'range_lu':4.},
        'finite_sinc_peak':{'estimated_peak':.95},
        'findings':findings if findings is not None else [],
    }


def compare(*,passed=True):
    return {
        'protocol':COMPARE,'passed':passed,'both_sources_verified':True,
        'baseline_sha256':A,'candidate_sha256':B,
        'baseline_audit_sha256':B,'candidate_audit_sha256':C,
        'policy_sha256':A,'findings':[],
        'deltas':[{'code':'sample-peak','baseline':.8,'candidate':.9,
                   'signed_change':.1,'unit':'linear'}],
    }


def alignment(*,passed=True):
    return {
        'protocol':ALIGNMENT,'passed':passed,'both_sources_verified':True,
        'baseline_sha256':A,'candidate_sha256':B,
        'sample_rate':48000,'channels':2,'frames':48000,'usable_windows':3,
        'lag_range_frames':0,'findings':[],
        'windows':[{'start_frame':256+i*5000,'stop_frame':4352+i*5000,
                   'signed_lag_frames':5,'signed_correlation':.99,
                   'amplitude_ratio':1.0,'usable':True} for i in range(3)],
    }


def batch(*,comparison=True):
    if comparison:
        return {'protocol':BATCH_COMPARE,'passed':True,
                'all_sources_verified':True,'manifest_sha256':A,
                'pair_count':1,'pairs':[{'label':'mix','comparison':compare()}]}
    return {'protocol':BATCH_AUDIT,'passed':True,
            'verified_sources':True,'manifest_sha256':A,
            'file_count':1,'items':[{'label':'mix','audit':audit()}]}


def pinned(doc):
    data=json.dumps(doc,sort_keys=True,allow_nan=False).encode('utf-8')
    return data,sha256(data).hexdigest()


@pytest.mark.parametrize('source',[audit(),compare(),alignment(),batch(),batch(comparison=False)])
def test_supported_versioned_report_types_render(source):
    raw,digest=pinned(source)
    page=render_pinned_report_json(raw,expected_sha256=digest)
    assert page.startswith('<!doctype html>')
    assert page.endswith('</body></html>')
    assert 'Content-Security-Policy' in page
    assert "script-src 'none'" in page
    assert 'https://' not in page
    assert digest in page
    assert 'Generated locally' in page
    assert len(page)<50000


def test_raw_sha_verification_rejects_modified_json():
    raw,digest=pinned(audit())
    with pytest.raises(ReportHtmlError,match='mismatch'):
        render_pinned_report_json(raw+b' ',expected_sha256=digest)


def test_source_verification_flag_is_required():
    source=audit();source['source_verified']=False
    raw,digest=pinned(source)
    with pytest.raises(ReportHtmlError,match='verification'):
        render_pinned_report_json(raw,expected_sha256=digest)


def test_unverified_pair_rejected():
    source=compare();source['both_sources_verified']=False
    raw,digest=pinned(source)
    with pytest.raises(ReportHtmlError):render_pinned_report_json(raw,expected_sha256=digest)


def test_all_html_and_attribute_values_are_escaped():
    source=audit(passed=False,findings=[{'code':'<script>alert("x")</script>',
                  'measured':.9,'limit':.8,'unit':'linear'}])
    raw,digest=pinned(source)
    page=render_pinned_report_json(raw,expected_sha256=digest)
    assert '<script>alert' not in page
    assert '&lt;script&gt;' in page
    assert '"x"' not in page
    assert '<style>' in page
    assert 'Numerical findings' in page


def test_tables_escape_untrusted_delta_names():
    value=compare()
    value['deltas'][0]['code']='<img src=x onerror=alert(1)>'
    raw,digest=pinned(value)
    page=render_pinned_report_json(raw,expected_sha256=digest)
    assert '<img src=' not in page
    assert '&lt;img' in page


def test_false_success_is_not_accepted_as_boolean():
    source=audit()
    source['passed']=1
    raw,digest=pinned(source)
    with pytest.raises(ReportHtmlError):render_pinned_report_json(raw,expected_sha256=digest)


def test_mismatched_manifest_count_is_rejected():
    source=batch();source['pair_count']=2
    raw,digest=pinned(source)
    with pytest.raises(ReportHtmlError):render_pinned_report_json(raw,expected_sha256=digest)


def test_batch_flag_must_be_verification_boolean():
    source=batch(comparison=False);source['verified_sources']=False
    raw,digest=pinned(source)
    with pytest.raises(ReportHtmlError):render_pinned_report_json(raw,expected_sha256=digest)


@pytest.mark.parametrize('text',[
    b'',b'not-json',b'[]',b'null',b'NaN',
    b'{"protocol":"other"}',
    b'{"protocol":"other","protocol":"override"}',
    b'{"protocol":"sonumio-verified-audio-delivery-report-v1","passed":NaN}',
])
def test_malformed_or_unknown_reports_are_rejected(text):
    digest=sha256(text).hexdigest()
    with pytest.raises(ReportHtmlError):render_pinned_report_json(text,expected_sha256=digest)


def test_size_budget_rejected_before_json_parse():
    text=b' '*(MAX_JSON_BYTES+1)
    with pytest.raises(ReportHtmlError):parse_pinned_report_json(text,expected_sha256=sha256(text).hexdigest())


def test_invalid_or_missing_source_hash_is_rejected():
    source=audit();source['source_sha256']='NOPE'
    raw,digest=pinned(source)
    with pytest.raises(ReportHtmlError):render_pinned_report_json(raw,expected_sha256=digest)


def test_large_finding_table_is_rejected():
    value=audit(findings=[{'code':'peak','measured':.5,'limit':.4,'unit':'linear'}]*4097)
    raw,digest=pinned(value)
    with pytest.raises(ReportHtmlError):render_pinned_report_json(raw,expected_sha256=digest)


def test_nonfinite_json_metric_rejected():
    payload=b'{"protocol":"" , "value": NaN}'
    with pytest.raises(ReportHtmlError):parse_pinned_report_json(payload,
        expected_sha256=sha256(payload).hexdigest())


def test_no_overstated_wav_integrity_claim():
    raw,digest=pinned(audit())
    page=render_pinned_report_json(raw,expected_sha256=digest)
    assert 'only verifies the pinned JSON report' in page
    assert 'not the WAV again' in page


def test_report_deterministic_across_render_calls():
    raw,digest=pinned(alignment())
    assert render_pinned_report_json(raw,expected_sha256=digest)==render_pinned_report_json(raw,expected_sha256=digest)
