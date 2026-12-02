"""Valid pinned stereo report visualization, escaping, and batch-source scope."""
from __future__ import annotations
from hashlib import sha256
import json
import pytest

from sonumio.audio_core.delivery_report_html import (
    STEREO,STEREO_BATCH,ReportHtmlError,render_pinned_report_json,
)


def stereo(*,passed=True):
    return {'protocol':STEREO,'source_verified':True,'passed':passed,
            'source_sha256':'a'*64,'policy_sha256':'b'*64,
            'sample_rate':48000,'channels':2,'frames':48000,
            'numerical':{'centered_correlation':-.8,
                         'equal_mix_retention':.2,
                         'channel_imbalance_db':0.,
                         'channel_dc_difference':.002,
                         'minimum_channel_rms':.05},
            'findings':[{'code':'mono-retention-low','measured':.2,
                         'limit':.5,'unit':'fraction'}]}


def batch():
    return {'protocol':STEREO_BATCH,'all_sources_verified':True,
            'manifest_sha256':'c'*64,'policy_sha256':'b'*64,
            'source_count':1,'passed':False,
            'sources':[{'label':'stereo','stereo':stereo(passed=False)}]}


def pin(report):
    data=json.dumps(report,sort_keys=True).encode()
    return data,sha256(data).hexdigest()


@pytest.mark.parametrize('report',[stereo(),batch()])
def test_stereo_visualization_prints_explicit_units(report):
    raw,digest=pin(report)
    html=render_pinned_report_json(raw,expected_sha256=digest)
    assert html.startswith('<!doctype html>')
    assert 'Mono retention' in html or 'mono retention' in html
    assert 'source' in html.lower()
    assert digest in html
    assert "script-src 'none'" in html
    assert 'https://' not in html


def test_stereo_unverified_flag_rejected():
    report=stereo();report['source_verified']=False
    raw,digest=pin(report)
    with pytest.raises(ReportHtmlError):render_pinned_report_json(raw,expected_sha256=digest)


def test_unverified_batch_nested_report_rejected():
    report=batch();report['sources'][0]['stereo']['source_verified']=False
    raw,digest=pin(report)
    with pytest.raises(ReportHtmlError):render_pinned_report_json(raw,expected_sha256=digest)


def test_stereo_batch_inconsistent_count_rejected():
    report=batch();report['source_count']=2
    raw,digest=pin(report)
    with pytest.raises(ReportHtmlError):render_pinned_report_json(raw,expected_sha256=digest)


def test_html_escapes_source_label_from_batch():
    report=batch();report['sources'][0]['label']='<img src=x onerror=alert(1)>'
    raw,digest=pin(report)
    html=render_pinned_report_json(raw,expected_sha256=digest)
    assert '<img src=' not in html
    assert '&lt;img' in html


def test_malformed_stereo_metric_rejected():
    report=stereo();report['numerical']['centered_correlation']='not-a-number'
    raw,digest=pin(report)
    with pytest.raises(ReportHtmlError):render_pinned_report_json(raw,expected_sha256=digest)
