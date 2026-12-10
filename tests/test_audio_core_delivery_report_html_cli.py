"""No partial stdout, file-safety and output CSP regression tests."""
from __future__ import annotations

from hashlib import sha256
import json
import pytest

from sonumio.audio_core.delivery_report_html import ReportHtmlError
from sonumio.audio_core.delivery_report_html_cli import main,read_ordinary_report


def source():
    return {'protocol':'sonumio-verified-audio-delivery-report-v1',
            'source_verified':True,'passed':True,'source_sha256':'a'*64,
            'sample_rate':48000,'channels':1,'frames':48000,
            'quality':{'peak_amplitude':.7,'rms_amplitude':.1,
                       'dc_offset_absolute':0.,'clipping_fraction':0.},
            'integrated_loudness':{'integrated_lkfs':-20.,
                                   'maximum_momentary_lkfs':-19.},
            'findings':[]}


def write_input(tmp_path):
    path=tmp_path/'report.json'
    path.write_text(json.dumps(source(),sort_keys=True),encoding='utf-8')
    return path,sha256(path.read_bytes()).hexdigest()


def test_cli_prints_complete_self_contained_html(tmp_path,capsys):
    path,digest=write_input(tmp_path)
    assert main([str(path),'--expected-report-sha256',digest])==0
    out=capsys.readouterr().out
    assert out.startswith('<!doctype html>')
    assert out.endswith('</body></html>\n')
    assert digest in out


def test_cli_wrong_json_hash_emits_no_html(tmp_path,capsys):
    path,digest=write_input(tmp_path)
    assert main([str(path),'--expected-report-sha256','0'*64])==2
    result=capsys.readouterr()
    assert result.out==''
    assert 'SHA256' in result.err


def test_cli_missing_file_has_no_html(tmp_path,capsys):
    assert main([str(tmp_path/'missing.json'),'--expected-report-sha256','0'*64])==2
    assert capsys.readouterr().out==''


def test_cli_refuses_symlink_file(tmp_path,capsys):
    path,digest=write_input(tmp_path)
    link=tmp_path/'alias.json'
    try:link.symlink_to(path)
    except (OSError,NotImplementedError):pytest.skip('symlinks disabled')
    assert main([str(link),'--expected-report-sha256',digest])==2
    assert capsys.readouterr().out==''


def test_read_is_exact_raw_content(tmp_path):
    path,digest=write_input(tmp_path)
    assert read_ordinary_report(path)==path.read_bytes()
