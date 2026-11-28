"""Offline MIDI workflow CLI receipts, pagination and atomic publication."""
from hashlib import sha256
import json
import os
from pathlib import Path

import pytest

from sonumio.midi_workstation.workflow_cli import main
from sonumio.midi_workstation.midi_take import MidiTake, TakeEvent, encode_take
from sonumio.midi_workstation.model import MidiEvent, MidiFile, MidiTrack, TimeDivision
from sonumio.midi_workstation.smf import encode_smf, parse_smf


def source_files(tmp_path):
    midi = MidiFile(0, TimeDivision(480), (MidiTrack.from_events((
        MidiEvent.channel(0, 0xB, 0, 7, 95),
        MidiEvent.channel(100, 0x9, 0, 60, 100),
        MidiEvent.channel(200, 0x8, 0, 60, 0),
    ), end=960),))
    mid = tmp_path / 'source.mid'
    mid.write_bytes(encode_smf(midi))
    capture = MidiTake(sha256(mid.read_bytes()).hexdigest(), 0, 0, 0, 960, 0,
         'overdub', 'reject', (
             TakeEvent(250000, 0x90, bytes((65, 110))),
             TakeEvent(500000, 0x80, bytes((65, 0))),
         ))
    take = tmp_path / 'take.json'
    take.write_bytes(encode_take(capture))
    return mid, take


def run(args, capsys):
    code = main([str(x) for x in args])
    stdout, stderr = capsys.readouterr()
    if code:
        assert not stdout
        assert stderr.startswith('Sonumio MIDI offline workflow:')
        return code, stderr
    assert not stderr
    return code, json.loads(stdout)


def test_seek_is_read_only_and_reports_prior_cc(tmp_path, capsys):
    mid, take = source_files(tmp_path)
    before = mid.read_bytes()
    code, receipt = run(['seek', mid, '--tick', 150], capsys)
    assert code == 0
    assert receipt['report']['active_keys'] == 1
    assert receipt['chase_events'][0]['data_hex'] == '075f'
    assert receipt['report']['original_note_ons_replayed'] is False
    assert mid.read_bytes() == before


def test_seek_omits_held_note_details_when_requested(tmp_path, capsys):
    mid, take = source_files(tmp_path)
    code, receipt = run(['seek', mid, '--tick', 150,
                         '--without-held-notes'], capsys)
    assert code == 0
    assert receipt['held_notes'] == []
    assert receipt['report']['active_keys'] == 1


def test_transport_paginates_midi_events_without_writing(tmp_path, capsys):
    mid, take = source_files(tmp_path)
    code, receipt = run(['transport', mid, '--start', 0, '--stop', 960,
                         '--limit', 1], capsys)
    assert code == 0
    assert receipt['page']['total'] == 3
    assert receipt['page']['next_offset'] == 1
    assert len(receipt['page']['packets']) == 1
    assert receipt['file_published'] is False


def test_transport_page_offset_can_resume(tmp_path, capsys):
    mid, take = source_files(tmp_path)
    first = run(['transport', mid, '--start', 0, '--stop', 960,
                 '--limit', 1], capsys)[1]
    second = run(['transport', mid, '--start', 0, '--stop', 960,
                  '--offset', first['page']['next_offset'], '--limit', 1], capsys)[1]
    assert first['page']['packets'][0] != second['page']['packets'][0]
    assert second['page']['next_offset'] == 2


def test_transport_invalid_page_limit_fails(tmp_path, capsys):
    mid, take = source_files(tmp_path)
    assert run(['transport', mid, '--start', 0, '--stop', 960,
                '--limit', 0], capsys)[0] == 2


def test_transport_invalid_offset_fails(tmp_path, capsys):
    mid, take = source_files(tmp_path)
    assert run(['transport', mid, '--start', 0, '--stop', 960,
                '--offset', -2], capsys)[0] == 2


def test_export_deterministic_json_without_device_io(tmp_path, capsys):
    mid, take = source_files(tmp_path)
    result = tmp_path / 'transport.json'
    code, receipt = run(['transport-export', mid, '--start', 0, '--stop', 960,
                         '--output', result], capsys)
    assert code == 0
    doc = json.loads(result.read_text())
    assert doc['receipt']['external_midi_port_accessed'] is False
    assert doc['packets'][0]['frame'] == 0
    assert receipt['publication']['output_sha256'] == sha256(result.read_bytes()).hexdigest()


def test_transport_repeats_are_exact_clock(tmp_path, capsys):
    mid, take = source_files(tmp_path)
    result = tmp_path / 'loop.json'
    assert run(['transport-export', mid, '--start', 0, '--stop', 480,
                '--repeats', 3, '--output', result], capsys)[0] == 0
    doc = json.loads(result.read_text())
    assert doc['receipt']['output_frames'] == 3 * 12000


def test_transport_refuses_to_overwrite_source(tmp_path, capsys):
    mid, take = source_files(tmp_path)
    before = mid.read_bytes()
    assert run(['transport-export', mid, '--start', 0, '--stop', 960,
                '--output', mid, '--overwrite'], capsys)[0] == 2
    assert mid.read_bytes() == before


def test_transport_source_hash_pin_failure_does_not_publish(tmp_path, capsys):
    mid, take = source_files(tmp_path)
    output = tmp_path / 'transport.json'
    assert run(['transport-export', mid, '--start', 0, '--stop', 960,
                '--source-sha256', '0'*64, '--output', output], capsys)[0] == 2
    assert not output.exists()


def test_take_audit_does_not_write_any_files(tmp_path, capsys):
    mid, take = source_files(tmp_path)
    before = set(tmp_path.iterdir())
    code, receipt = run(['take-audit', mid, '--take', take], capsys)
    assert code == 0
    assert receipt['receipt']['captured_events'] == 2
    assert receipt['receipt']['original_source_modified'] is False
    assert before == set(tmp_path.iterdir())


def test_take_apply_publishes_new_midi_with_no_clobber(tmp_path, capsys):
    mid, take = source_files(tmp_path)
    output = tmp_path / 'take.mid'
    args = ['take-apply', mid, '--take', take, '--output', output]
    code, receipt = run(args, capsys)
    assert code == 0
    assert len(parse_smf(output.read_bytes()).midi.events) == 6
    assert receipt['publication']['output_sha256'] == sha256(output.read_bytes()).hexdigest()
    before = output.read_bytes()
    assert run(args, capsys)[0] == 2
    assert output.read_bytes() == before


def test_take_apply_explicit_overwrite_with_previous_hash(tmp_path, capsys):
    mid, take = source_files(tmp_path)
    output = tmp_path / 'take.mid'
    args = ['take-apply', mid, '--take', take, '--output', output]
    assert run(args, capsys)[0] == 0
    prior = sha256(output.read_bytes()).hexdigest()
    assert run(args + ['--overwrite', '--previous-sha256', prior], capsys)[0] == 0


def test_take_apply_rejects_stale_previous_digest(tmp_path, capsys):
    mid, take = source_files(tmp_path)
    output = tmp_path / 'take.mid'
    args = ['take-apply', mid, '--take', take, '--output', output]
    assert run(args, capsys)[0] == 0
    original = output.read_bytes()
    assert run(args + ['--overwrite', '--previous-sha256', '0'*64], capsys)[0] == 2
    assert output.read_bytes() == original


def test_take_source_hash_mismatch_rejected(tmp_path, capsys):
    mid, take = source_files(tmp_path)
    mid.write_bytes(mid.read_bytes() + b'not midi')
    output = tmp_path / 'take.mid'
    assert run(['take-apply', mid, '--take', take, '--output', output], capsys)[0] == 2
    assert not output.exists()


def test_take_hash_mismatch_rejected(tmp_path, capsys):
    mid, take = source_files(tmp_path)
    output = tmp_path / 'take.mid'
    assert run(['take-apply', mid, '--take', take, '--take-sha256', '0'*64,
                '--output', output], capsys)[0] == 2
    assert not output.exists()


def test_take_cannot_overwrite_capture_source(tmp_path, capsys):
    mid, take = source_files(tmp_path)
    before = take.read_bytes()
    assert run(['take-apply', mid, '--take', take, '--output', take,
                '--overwrite'], capsys)[0] == 2
    assert take.read_bytes() == before


def test_take_apply_rejects_symlink_output(tmp_path, capsys):
    mid, take = source_files(tmp_path)
    contents = tmp_path / 'ordinary.txt'
    contents.write_text('preserve')
    output = tmp_path / 'alias.mid'
    try:
        output.symlink_to(contents)
    except OSError:
        pytest.skip('Symlink unsupported by filesystem')
    assert run(['take-apply', mid, '--take', take, '--output', output,
                '--overwrite'], capsys)[0] == 2
    assert contents.read_text() == 'preserve'


def test_take_apply_rejects_hardlinked_source_output(tmp_path, capsys):
    mid, take = source_files(tmp_path)
    output = tmp_path / 'hardlink.mid'
    try:
        os.link(mid, output)
    except OSError:
        pytest.skip('Hardlinks unsupported by filesystem')
    before = mid.read_bytes()
    assert run(['take-apply', mid, '--take', take, '--output', output,
                '--overwrite'], capsys)[0] == 2
    assert mid.read_bytes() == before


def test_take_apply_requires_explicit_parent_creation(tmp_path, capsys):
    mid, take = source_files(tmp_path)
    output = tmp_path / 'subfolder' / 'take.mid'
    args = ['take-apply', mid, '--take', take, '--output', output]
    assert run(args, capsys)[0] == 2
    assert not output.parent.exists()
    assert run(args + ['--create-parent'], capsys)[0] == 0
    assert output.is_file()


def test_take_apply_expected_generated_sha_pin(tmp_path, capsys):
    mid, take = source_files(tmp_path)
    output = tmp_path / 'take.mid'
    args = ['take-apply', mid, '--take', take, '--output', output,
            '--output-sha256', '0'*64]
    assert run(args, capsys)[0] == 2
    assert not output.exists()


def test_take_validation_does_not_depend_on_external_midi_lib(tmp_path, capsys):
    mid, take = source_files(tmp_path)
    code, report = run(['take-audit', mid, '--take', take], capsys)
    assert code == 0
    assert report['receipt']['external_hardware_accessed'] is False
