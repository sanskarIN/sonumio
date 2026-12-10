"""CLI configuration forwarding without reading external files or claiming verification."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from sonumio.audio_core import stereo_band_spectrum_cli as cli


class _FakeReport:
    def __init__(self,passed=True):
        self.passed=passed

    def as_dict(self):
        return {'passed':self.passed,'synthetic_cli_forwarding_test':True}


def test_cli_help_exposes_optional_final_window(capsys):
    with pytest.raises(SystemExit) as error:
        cli.main(['--help'])
    assert error.value.code==0
    assert '--include-partial-tail' in capsys.readouterr().out


@pytest.mark.parametrize('included',[False,True])
def test_cli_only_enables_final_window_when_explicit(monkeypatch,capsys,included):
    received={}
    def capture(source,**kwargs):
        received['source']=source
        received.update(kwargs)
        return _FakeReport()
    monkeypatch.setattr(cli,'inspect_verified_stereo_bands',capture)
    arguments=['fake.wav','--fft-frames','2048','--hop-frames','512',
               '--packet-frames','127','--expected-sha256','c'*64,
               '--min-mono-retention','.4','--min-coherence','.5',
               '--min-band-rms','.002']
    if included:
        arguments.append('--include-partial-tail')
    assert cli.main(arguments)==0
    assert json.loads(capsys.readouterr().out)['passed']
    assert received['source']==Path('fake.wav')
    assert received['expected_sha256']=='c'*64
    assert received['packet_frames']==127
    assert received['plan'].fft_frames==2048
    assert received['plan'].hop_frames==512
    assert received['plan'].include_partial_tail is included
    assert received['limits'].minimum_mono_retention==.4
    assert received['limits'].minimum_coherence_magnitude_squared==.5
    assert received['limits'].minimum_band_reference_rms==.002


def test_cli_reports_requested_gate_failure_as_status_one(monkeypatch,capsys):
    monkeypatch.setattr(cli,'inspect_verified_stereo_bands',
                        lambda *args,**kwargs:_FakeReport(passed=False))
    assert cli.main(['fake.wav','--include-partial-tail',
                     '--fail-on-warnings'])==1
    assert json.loads(capsys.readouterr().out)['passed'] is False


def test_cli_rejects_invalid_fft_before_audio_read(capsys):
    assert cli.main(['missing.wav','--fft-frames','1023',
                     '--include-partial-tail'])==2
    assert capsys.readouterr().out==''
