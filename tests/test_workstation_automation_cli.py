"""End-to-end automation file publication, identity and error conditions."""
import json
from hashlib import sha256
from pathlib import Path
import os
import pytest

from sonumio.midi_workstation.automation_cli import main
from sonumio.midi_workstation.automation_lanes import (
    AutomationLane, AutomationPoint, AutomationPlan, encode_automation_plan,
)
from sonumio.midi_workstation.model import MidiEvent, MidiFile, MidiTrack, TimeDivision
from sonumio.midi_workstation.smf import encode_smf, parse_smf


def prepared(tmp_path):
    midi = MidiFile(0, TimeDivision(480),
                    (MidiTrack.from_events((MidiEvent.channel(0, 0xB, 0, 7, 64),
                                            MidiEvent.channel(100, 0x9, 0, 60, 90),
                                            MidiEvent.channel(200, 0x8, 0, 60, 0)), end=480),))
    source = tmp_path / 'original.mid'
    source.write_bytes(encode_smf(midi))
    points = (AutomationPoint(0, 10), AutomationPoint(240, 100))
    plan = AutomationPlan(sha256(source.read_bytes()).hexdigest(),
                          (AutomationLane(0, 0, 'cc', 7, 'linear', 24, points),))
    recipe = tmp_path / 'automation.json'
    recipe.write_bytes(encode_automation_plan(plan))
    return source, recipe


def invoke(argv, capsys):
    outcome = main([str(v) for v in argv])
    outputs = capsys.readouterr()
    if outcome == 0:
        assert outputs.err == ''
        return outcome, json.loads(outputs.out)
    assert outputs.out == ''
    return outcome, outputs.err


def test_inspect_reports_automation_without_writes(tmp_path, capsys):
    source, recipe = prepared(tmp_path)
    before = source.read_bytes()
    code, output = invoke(['inspect', source], capsys)
    assert code == 0
    assert output['source_sha256'] == sha256(before).hexdigest()
    assert output['extract']['lanes'] == 1
    assert output['file_published'] is False
    assert source.read_bytes() == before


def test_extract_publishes_canonical_plan(tmp_path, capsys):
    source, recipe = prepared(tmp_path)
    target = tmp_path / 'extracted.json'
    code, output = invoke(['extract', source, '--output', target], capsys)
    assert code == 0
    assert output['extract']['extracted_points'] == 1
    obj = json.loads(target.read_text())
    assert obj['source_sha256'] == sha256(source.read_bytes()).hexdigest()


def test_plan_does_not_write_generated_midi(tmp_path, capsys):
    source, recipe = prepared(tmp_path)
    code, data = invoke(['plan', source, '--recipe', recipe], capsys)
    assert code == 0
    assert data['render']['added_events'] >= 2
    assert data['file_published'] is False
    assert len(list(tmp_path.iterdir())) == 2


def test_apply_publishes_atomic_verified_midi(tmp_path, capsys):
    source, recipe = prepared(tmp_path)
    target = tmp_path / 'result.mid'
    code, data = invoke(['apply', source, '--recipe', recipe, '--output', target], capsys)
    assert code == 0
    assert target.is_file()
    assert parse_smf(target.read_bytes()).midi.tracks[0].events[-1].is_eot
    assert data['publication']['output_sha256'] == sha256(target.read_bytes()).hexdigest()
    assert data['render']['removed_events'] == 1


def test_repeated_apply_is_rejected_by_default(tmp_path, capsys):
    source, recipe = prepared(tmp_path)
    target = tmp_path / 'result.mid'
    args = ['apply', source, '--recipe', recipe, '--output', target]
    assert invoke(args, capsys)[0] == 0
    before = target.read_bytes()
    assert invoke(args, capsys)[0] == 2
    assert target.read_bytes() == before


def test_explicit_overwrite_requires_matching_previous_digest(tmp_path, capsys):
    source, recipe = prepared(tmp_path)
    target = tmp_path / 'result.mid'
    assert invoke(['apply', source, '--recipe', recipe, '--output', target], capsys)[0] == 0
    before = target.read_bytes()
    args = ['apply', source, '--recipe', recipe, '--output', target,
            '--overwrite', '--expected-previous-sha256', '0'*64]
    assert invoke(args, capsys)[0] == 2
    assert target.read_bytes() == before
    args[-1] = sha256(before).hexdigest()
    assert invoke(args, capsys)[0] == 0


def test_bad_plan_sha_keeps_destination_absent(tmp_path, capsys):
    source, recipe = prepared(tmp_path)
    target = tmp_path / 'result.mid'
    args = ['apply', source, '--recipe', recipe, '--output', target,
            '--expected-recipe-sha256', '0'*64]
    assert invoke(args, capsys)[0] == 2
    assert not target.exists()


def test_bad_source_sha_keeps_destination_absent(tmp_path, capsys):
    source, recipe = prepared(tmp_path)
    target = tmp_path / 'result.mid'
    args = ['apply', source, '--recipe', recipe, '--output', target,
            '--expected-source-sha256', '0'*64]
    assert invoke(args, capsys)[0] == 2
    assert not target.exists()


def test_bad_output_sha_keeps_destination_absent(tmp_path, capsys):
    source, recipe = prepared(tmp_path)
    target = tmp_path / 'result.mid'
    args = ['apply', source, '--recipe', recipe, '--output', target,
            '--expected-output-sha256', '0'*64]
    assert invoke(args, capsys)[0] == 2
    assert not target.exists()


def test_apply_disallows_source_as_output(tmp_path, capsys):
    source, recipe = prepared(tmp_path)
    before = source.read_bytes()
    assert invoke(['apply', source, '--recipe', recipe, '--output', source,
                   '--overwrite'], capsys)[0] == 2
    assert source.read_bytes() == before


def test_apply_disallows_recipe_as_output(tmp_path, capsys):
    source, recipe = prepared(tmp_path)
    before = recipe.read_bytes()
    assert invoke(['apply', source, '--recipe', recipe, '--output', recipe,
                   '--overwrite'], capsys)[0] == 2
    assert recipe.read_bytes() == before


def test_apply_disallows_symlink_output(tmp_path, capsys):
    source, recipe = prepared(tmp_path)
    target = tmp_path / 'symlink.mid'
    original = tmp_path / 'untouched.txt'
    original.write_text('keep')
    try:
        target.symlink_to(original)
    except OSError:
        pytest.skip('Symlink creation unsupported')
    assert invoke(['apply', source, '--recipe', recipe,
                   '--output', target, '--overwrite'], capsys)[0] == 2
    assert original.read_text() == 'keep'


def test_apply_disallows_hardlinked_source_output(tmp_path, capsys):
    source, recipe = prepared(tmp_path)
    alias = tmp_path / 'alias.mid'
    try:
        os.link(source, alias)
    except OSError:
        pytest.skip('Hardlinks unsupported')
    assert invoke(['apply', source, '--recipe', recipe,
                   '--output', alias, '--overwrite'], capsys)[0] == 2
    assert alias.read_bytes() == source.read_bytes()


def test_extract_rejects_empty_midi_control_inventory(tmp_path, capsys):
    source, recipe = prepared(tmp_path)
    mid = MidiFile(0, TimeDivision(480),
                   (MidiTrack.from_events((MidiEvent.channel(0, 0x9, 0, 60, 70),
                                           MidiEvent.channel(50, 0x8, 0, 60, 0)), end=100),))
    source.write_bytes(encode_smf(mid))
    output = tmp_path / 'extract.json'
    assert invoke(['extract', source, '--output', output], capsys)[0] == 2
    assert not output.exists()


def test_extract_cannot_overwrite_source_bytes(tmp_path, capsys):
    source, recipe = prepared(tmp_path)
    before = source.read_bytes()
    assert invoke(['extract', source, '--output', source, '--overwrite'], capsys)[0] == 2
    assert source.read_bytes() == before


def test_extract_stateful_mode_fails_closed(tmp_path, capsys):
    source, recipe = prepared(tmp_path)
    mid = MidiFile(0, TimeDivision(480),
                   (MidiTrack.from_events((MidiEvent.channel(0, 0xB, 0, 99, 1),), end=100),))
    source.write_bytes(encode_smf(mid))
    dest = tmp_path / 'extracted.json'
    assert invoke(['extract', source, '--output', dest,
                   '--strict-stateful'], capsys)[0] == 2
    assert not dest.exists()


def test_create_parent_is_explicit(tmp_path, capsys):
    source, recipe = prepared(tmp_path)
    target = tmp_path / 'missing' / 'result.mid'
    args = ['apply', source, '--recipe', recipe, '--output', target]
    assert invoke(args, capsys)[0] == 2
    assert not target.parent.exists()
    assert invoke(args + ['--create-parent'], capsys)[0] == 0
    assert target.exists()


def test_differs_when_source_changes_after_recipe(tmp_path, capsys):
    source, recipe = prepared(tmp_path)
    source.write_bytes(source.read_bytes() + b'garbage')
    target = tmp_path / 'result.mid'
    assert invoke(['apply', source, '--recipe', recipe, '--output', target], capsys)[0] == 2
    assert not target.exists()
