"""CLI regression and publication safety for symbolic bar-by-bar harmony evidence."""
from hashlib import sha256
import json
import os
from pathlib import Path

import pytest

from sonumio.midi_workstation.midi_harmonic_timeline_cli import main
from sonumio.midi_workstation.smf import encode_smf
from test_workstation_midi_harmonic_timeline import chords


def prepared(tmp_path, **kwargs):
    input_path = tmp_path / "piano.mid"
    input_path.write_bytes(encode_smf(chords(**kwargs).midi))
    return input_path, tmp_path / "harmonic.json"


def invoke(source, *flags):
    return main([str(source), *map(str, flags)])


def test_stdout_only_is_readonly_json(tmp_path, capsys):
    source, target = prepared(tmp_path)
    original = source.read_bytes()
    assert invoke(source) == 0
    report = json.loads(capsys.readouterr().out)
    assert report['analysis_only'] is True
    assert report['analyzed_bars'][0]['hypotheses'][0]['symbol'] == 'C'
    assert report['source_sha256'] == sha256(original).hexdigest()
    assert source.read_bytes() == original
    assert not target.exists()


def test_stdout_only_repeat_is_bit_exact(tmp_path, capsys):
    source, target = prepared(tmp_path)
    assert invoke(source) == 0
    a = capsys.readouterr().out
    assert invoke(source) == 0
    assert capsys.readouterr().out == a


def test_bar_window_is_obeyed(tmp_path, capsys):
    source, target = prepared(tmp_path)
    assert invoke(source, '--first-bar', 2, '--maximum-bars', 1) == 0
    result = json.loads(capsys.readouterr().out)
    assert [bar['number'] for bar in result['analyzed_bars']] == [2]
    assert result['analyzed_bars'][0]['hypotheses'] == []


def test_select_channel_with_no_notes_reports_no_harmony(tmp_path, capsys):
    source, target = prepared(tmp_path)
    assert invoke(source, '--channel', 4) == 0
    report = json.loads(capsys.readouterr().out)
    assert all(not row['hypotheses'] for row in report['analyzed_bars'])


def test_custom_chord_quality_filter_reduces_candidate_space(tmp_path, capsys):
    source, target = prepared(tmp_path, notes=(60, 63, 67))
    assert invoke(source, '--qualities', 'minor', '--candidates', 1) == 0
    report = json.loads(capsys.readouterr().out)
    assert len(report['analyzed_bars'][0]['hypotheses']) == 1
    assert report['analyzed_bars'][0]['hypotheses'][0]['quality'] == 'minor'


def test_report_can_be_written_once_atomically(tmp_path, capsys):
    source, target = prepared(tmp_path)
    original = source.read_bytes()
    assert invoke(source, '--json-output', target) == 0
    receipt = json.loads(capsys.readouterr().out)
    saved = target.read_bytes()
    assert receipt['publication']['output_sha256'] == sha256(saved).hexdigest()
    assert receipt['inspection']['source_sha256'] == sha256(original).hexdigest()
    assert json.loads(saved)['analysis_only'] is True
    assert source.read_bytes() == original


def test_repeated_publication_has_identical_bytes(tmp_path, capsys):
    source, target = prepared(tmp_path)
    assert invoke(source, '--json-output', target) == 0
    saved = target.read_bytes()
    capsys.readouterr()
    assert invoke(source, '--json-output', target, '--overwrite') == 0
    assert target.read_bytes() == saved


def test_existing_target_requires_overwrite(tmp_path, capsys):
    source, target = prepared(tmp_path)
    target.write_bytes(b'unchanged')
    assert invoke(source, '--json-output', target) == 2
    assert target.read_bytes() == b'unchanged'
    assert capsys.readouterr().out == ''


def test_matching_previous_digest_permits_approved_replacement(tmp_path, capsys):
    source, target = prepared(tmp_path)
    target.write_bytes(b'old')
    assert invoke(source, '--json-output', target, '--overwrite',
                  '--previous-sha256', sha256(b'old').hexdigest()) == 0
    assert json.loads(target.read_bytes())['analysis_only']


def test_stale_previous_digest_preserves_existing_target(tmp_path, capsys):
    source, target = prepared(tmp_path)
    target.write_bytes(b'original')
    assert invoke(source, '--json-output', target, '--overwrite',
                  '--previous-sha256', '0' * 64) == 2
    assert target.read_bytes() == b'original'


def test_source_sha_mismatch_rejected_before_publication(tmp_path, capsys):
    source, target = prepared(tmp_path)
    assert invoke(source, '--source-sha256', '0'*64,
                  '--json-output', target) == 2
    assert not target.exists()


def test_valid_source_sha_succeeds(tmp_path, capsys):
    source, target = prepared(tmp_path)
    assert invoke(source, '--source-sha256', sha256(source.read_bytes()).hexdigest()) == 0
    assert json.loads(capsys.readouterr().out)['analysis_only']


def test_expected_output_sha_mismatch_is_safe(tmp_path, capsys):
    source, target = prepared(tmp_path)
    assert invoke(source, '--json-output', target, '--output-sha256', '0'*64) == 2
    assert not target.exists()


def test_output_sha_requires_output_path(tmp_path, capsys):
    source, target = prepared(tmp_path)
    assert invoke(source, '--output-sha256', '0'*64) == 2
    assert capsys.readouterr().out == ''


def test_previous_sha_requires_output_path(tmp_path, capsys):
    source, target = prepared(tmp_path)
    assert invoke(source, '--previous-sha256', '0'*64) == 2
    assert capsys.readouterr().out == ''


def test_previous_sha_requires_overwrite(tmp_path, capsys):
    source, target = prepared(tmp_path)
    assert invoke(source, '--json-output', target, '--previous-sha256', '0'*64) == 2
    assert not target.exists()


def test_bad_output_extension_refused(tmp_path, capsys):
    source, target = prepared(tmp_path)
    incorrect = target.with_suffix('.mid')
    assert invoke(source, '--json-output', incorrect) == 2
    assert not incorrect.exists()


def test_report_cannot_overwrite_source_midi(tmp_path, capsys):
    source, target = prepared(tmp_path)
    old = source.read_bytes()
    assert invoke(source, '--json-output', source, '--overwrite') == 2
    assert source.read_bytes() == old


def test_output_hardlink_to_source_is_rejected(tmp_path, capsys):
    source, target = prepared(tmp_path)
    old = source.read_bytes()
    try:
        os.link(source, target)
    except OSError:
        pytest.skip('Hard links unavailable')
    assert invoke(source, '--json-output', target, '--overwrite') == 2
    assert source.read_bytes() == old
    assert target.read_bytes() == old


def test_output_symlink_rejected_without_writing_source(tmp_path, capsys):
    source, target = prepared(tmp_path)
    old = source.read_bytes()
    try:
        target.symlink_to(source)
    except (OSError, NotImplementedError):
        pytest.skip('Symbolic links unavailable')
    assert invoke(source, '--json-output', target, '--overwrite') == 2
    assert source.read_bytes() == old


def test_missing_parent_rejected_unless_explicitly_enabled(tmp_path, capsys):
    source, target = prepared(tmp_path)
    nested = tmp_path / 'reports' / 'nested' / 'harmonic.json'
    assert invoke(source, '--json-output', nested) == 2
    assert not nested.parent.exists()
    assert invoke(source, '--json-output', nested, '--create-parent') == 0
    assert nested.is_file()


def test_nonexistent_midi_source_fails_without_success_stdout(tmp_path, capsys):
    source, target = prepared(tmp_path)
    source.unlink()
    assert invoke(source, '--json-output', target) == 2
    assert capsys.readouterr().out == ''
    assert not target.exists()


@pytest.mark.parametrize('options', [
    ('--first-bar', '0'), ('--first-bar', '1026'),
    ('--maximum-bars', '0'), ('--maximum-bars', '2048'),
    ('--candidates', '0'), ('--candidates', '100'),
    ('--minimum-distinct-pitches', '0'),
    ('--channel', '16'), ('--track', '77'),
])
def test_invalid_analysis_options_fail_without_output(tmp_path, capsys, options):
    source, target = prepared(tmp_path)
    assert invoke(source, *options, '--json-output', target) == 2
    assert not target.exists()
    assert capsys.readouterr().out == ''


def test_requested_nonexistent_track_fails(tmp_path, capsys):
    source, target = prepared(tmp_path)
    assert invoke(source, '--track', 4) == 2
    assert capsys.readouterr().out == ''


def test_requested_unsupported_quality_fails(tmp_path, capsys):
    source, target = prepared(tmp_path)
    assert invoke(source, '--qualities', 'secret-custom-chord') == 2
    assert capsys.readouterr().out == ''


def test_wrong_source_midi_format_fails_before_output(tmp_path, capsys):
    source, target = prepared(tmp_path)
    source.write_bytes(b'not-a-valid-midi-file')
    assert invoke(source, '--json-output', target) == 2
    assert not target.exists()


def test_output_report_does_not_include_raw_midi_bytes_or_paths(tmp_path, capsys):
    source, target = prepared(tmp_path)
    assert invoke(source, '--json-output', target) == 0
    raw = target.read_bytes()
    assert str(source).encode('utf-8') not in raw
    assert b'MThd' not in raw
    assert b'trained_model_inference' in raw
    assert json.loads(capsys.readouterr().out)['remote_publication'] is False
