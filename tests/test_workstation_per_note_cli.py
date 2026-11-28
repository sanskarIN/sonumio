"""CLI integration for source-pinned original note-channel expression."""
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path

import pytest
from sonumio.midi_workstation.per_note_cli import main
from sonumio.midi_workstation.per_note_expression import (
    PerNotePlan, NoteExpression, NoteExpressionPoint,
    encode_per_note_plan,
)
from sonumio.midi_workstation.score import Score, ScoreNote, ScoreTrack
from sonumio.midi_workstation.score_io import encode_score
from sonumio.midi_workstation.smf import parse_smf


def source_files(tmp_path):
    source = Score.empty()
    note = ScoreNote('n1', 100, 240, 60, 100, 0, 64)
    source = source.with_tracks((source.tracks[0].replace_notes((note,)),))
    score_path = tmp_path / 'original.json'
    score_path.write_bytes(encode_score(source))
    expression = NoteExpression('track-1', 'n1',
                 (NoteExpressionPoint(0, 8192), NoteExpressionPoint(120, 9000)),
                 (NoteExpressionPoint(0, 25), NoteExpressionPoint(180, 90)))
    plan = PerNotePlan(source.sha256, (expression,))
    plan_path = tmp_path / 'expression.json'
    plan_path.write_bytes(encode_per_note_plan(plan))
    return score_path, plan_path


def cli(argv, capsys):
    code = main([str(arg) for arg in argv])
    captured = capsys.readouterr()
    if code:
        assert captured.out == ''
        assert 'Sonumio per-note MIDI:' in captured.err
        return code, captured.err
    assert captured.err == ''
    return code, json.loads(captured.out)


def test_source_verified_template_creation(tmp_path, capsys):
    score, plan = source_files(tmp_path)
    template = tmp_path / 'empty-plan.json'
    code, receipt = cli(['template', score, '--output', template], capsys)
    assert code == 0
    assert template.exists()
    assert json.loads(template.read_text())['expressions'] == []
    assert receipt['plan_sha256'] == sha256(template.read_bytes()).hexdigest()


def test_template_is_no_clobber_by_default(tmp_path, capsys):
    score, plan = source_files(tmp_path)
    template = tmp_path / 'empty-plan.json'
    assert cli(['template', score, '--output', template], capsys)[0] == 0
    before = template.read_bytes()
    assert cli(['template', score, '--output', template], capsys)[0] == 2
    assert template.read_bytes() == before


def test_template_rejects_source_as_output(tmp_path, capsys):
    score, plan = source_files(tmp_path)
    before = score.read_bytes()
    assert cli(['template', score, '--output', score, '--overwrite'], capsys)[0] == 2
    assert score.read_bytes() == before


def test_template_rejects_unsafe_drum_member_channel(tmp_path, capsys):
    score, plan = source_files(tmp_path)
    out = tmp_path / 'template.json'
    assert cli(['template', score, '--channels', 1, 9,
                '--output', out], capsys)[0] == 2
    assert not out.exists()


def test_plan_outputs_read_only_report(tmp_path, capsys):
    score, plan = source_files(tmp_path)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    code, receipt = cli(['plan', score, '--recipe', plan], capsys)
    assert code == 0
    assert receipt['receipt']['rendered_notes'] == 1
    assert receipt['file_published'] is False
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_render_verified_midi_and_checksum_receipt(tmp_path, capsys):
    score, plan = source_files(tmp_path)
    output = tmp_path / 'expressive.mid'
    code, receipt = cli(['render', score, '--recipe', plan,
                         '--output', output], capsys)
    assert code == 0
    assert len([e for e in parse_smf(output.read_bytes()).midi.events
                if e.is_note_on]) == 1
    assert receipt['publication']['output_sha256'] == sha256(output.read_bytes()).hexdigest()
    assert receipt['receipt']['mpe_standard_certified'] is False


def test_render_rejects_clobber_without_explicit_flag(tmp_path, capsys):
    score, plan = source_files(tmp_path)
    output = tmp_path / 'expressive.mid'
    args = ['render', score, '--recipe', plan, '--output', output]
    assert cli(args, capsys)[0] == 0
    before = output.read_bytes()
    assert cli(args, capsys)[0] == 2
    assert output.read_bytes() == before


def test_render_can_replace_with_matching_previous_digest(tmp_path, capsys):
    score, plan = source_files(tmp_path)
    output = tmp_path / 'expressive.mid'
    args = ['render', score, '--recipe', plan, '--output', output]
    assert cli(args, capsys)[0] == 0
    prior = sha256(output.read_bytes()).hexdigest()
    assert cli(args + ['--overwrite', '--previous-output-sha256', prior], capsys)[0] == 0


def test_render_rejects_wrong_previous_digest(tmp_path, capsys):
    score, plan = source_files(tmp_path)
    output = tmp_path / 'expressive.mid'
    args = ['render', score, '--recipe', plan, '--output', output]
    assert cli(args, capsys)[0] == 0
    saved = output.read_bytes()
    assert cli(args + ['--overwrite', '--previous-output-sha256', '0'*64], capsys)[0] == 2
    assert output.read_bytes() == saved


def test_plan_rejects_stale_recipe(tmp_path, capsys):
    score, plan = source_files(tmp_path)
    obj = json.loads(plan.read_bytes())
    obj['score_sha256'] = '0'*64
    from sonumio.midi_workstation.contracts import canonical_json
    plan.write_bytes(canonical_json(obj))
    assert cli(['plan', score, '--recipe', plan], capsys)[0] == 2


def test_plan_rejects_wrong_recipe_hash(tmp_path, capsys):
    score, plan = source_files(tmp_path)
    assert cli(['plan', score, '--recipe', plan,
                '--recipe-sha256', '0'*64], capsys)[0] == 2


def test_render_rejects_wrong_generated_output_digest(tmp_path, capsys):
    score, plan = source_files(tmp_path)
    output = tmp_path / 'expressive.mid'
    assert cli(['render', score, '--recipe', plan, '--output', output,
                '--expected-output-sha256', '0'*64], capsys)[0] == 2
    assert not output.exists()


def test_render_cannot_replace_recipe(tmp_path, capsys):
    score, plan = source_files(tmp_path)
    before = plan.read_bytes()
    assert cli(['render', score, '--recipe', plan, '--output', plan,
                '--overwrite'], capsys)[0] == 2
    assert plan.read_bytes() == before


def test_render_cannot_replace_source_score(tmp_path, capsys):
    score, plan = source_files(tmp_path)
    before = score.read_bytes()
    assert cli(['render', score, '--recipe', plan, '--output', score,
                '--overwrite'], capsys)[0] == 2
    assert score.read_bytes() == before


def test_render_rejects_symlink_target(tmp_path, capsys):
    score, plan = source_files(tmp_path)
    original = tmp_path / 'somewhere.txt'
    original.write_text('preserve')
    alias = tmp_path / 'alias.mid'
    try:
        alias.symlink_to(original)
    except OSError:
        pytest.skip('Symlink unsupported')
    assert cli(['render', score, '--recipe', plan,
                '--output', alias, '--overwrite'], capsys)[0] == 2
    assert original.read_text() == 'preserve'


def test_render_rejects_hardlink_alias_to_source(tmp_path, capsys):
    score, plan = source_files(tmp_path)
    alias = tmp_path / 'alias.mid'
    try:
        os.link(score, alias)
    except OSError:
        pytest.skip('Hardlinks unsupported')
    before = score.read_bytes()
    assert cli(['render', score, '--recipe', plan,
                '--output', alias, '--overwrite'], capsys)[0] == 2
    assert score.read_bytes() == before


def test_output_parent_creation_requires_explicit_permission(tmp_path, capsys):
    score, plan = source_files(tmp_path)
    target = tmp_path / 'new' / 'expression.mid'
    args = ['render', score, '--recipe', plan, '--output', target]
    assert cli(args, capsys)[0] == 2
    assert not target.parent.exists()
    assert cli(args + ['--create-parent'], capsys)[0] == 0
    assert target.exists()


def test_render_bit_exact_on_repeated_calls(tmp_path, capsys):
    score, plan = source_files(tmp_path)
    first = tmp_path / 'first.mid'
    second = tmp_path / 'second.mid'
    assert cli(['render', score, '--recipe', plan, '--output', first], capsys)[0] == 0
    assert cli(['render', score, '--recipe', plan, '--output', second], capsys)[0] == 0
    assert first.read_bytes() == second.read_bytes()
