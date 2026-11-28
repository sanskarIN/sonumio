"""Verify complete composition -> analysis -> safe-share -> file workflows.

These tests deliberately exercise existing real subsystem boundaries, not a
mock transport or a generated assertion matrix. The input is original
symbolic material, no downloaded samples or remote services.
"""
from hashlib import sha256
import json

from sonumio.midi_workstation.midi_harmonic_timeline import (
    HarmonicTimelineOptions, analyze_harmonic_timeline,
)
from sonumio.midi_workstation.midi_harmonic_timeline_cli import main as harmonic_cli
from sonumio.midi_workstation.midi_rehearsal_recipe import rehearse_midi
from sonumio.midi_workstation.midi_safeshare import safe_share_midi
from sonumio.midi_workstation.performance import reconstruct_performance
from sonumio.midi_workstation.smf import encode_smf, parse_smf, read_smf
from test_workstation_midi_rehearsal_recipe import sample, staged


def test_rehearsal_harmony_and_privacy_satisfy_independent_sha_ledger():
    source = sample()
    original = encode_smf(source.midi)
    rehearsal = rehearse_midi(source, staged(source))
    assert rehearsal.receipt['source_sha256'] == source.sha256
    rehearsal_sha = sha256(rehearsal.encoded).hexdigest()
    assert rehearsal.receipt['output_sha256'] == rehearsal_sha
    prepared = parse_smf(rehearsal.encoded)
    assert prepared.sha256 == rehearsal_sha
    harm = analyze_harmonic_timeline(prepared)
    assert harm.source_sha256 == rehearsal_sha
    assert harm.analyzed_bars[0].hypotheses[0]['symbol'] == 'C'
    assert harm.as_dict()['trained_model_inference'] is False
    # The inserted rehearsal marker is textual metadata, not a played note.
    assert any(event.meta_type == 6 for track in prepared.midi.tracks
               for event in track.events if event.status == 0xff)
    shared = safe_share_midi(prepared)
    assert shared.receipt.removed_markers >= 1
    assert shared.encoded != rehearsal.encoded
    inspected = parse_smf(shared.encoded)
    assert inspected.sha256 == shared.receipt.output_sha256
    assert all(event.meta_type != 6 for track in inspected.midi.tracks
               for event in track.events if event.status == 0xff)
    reduced_harmony = analyze_harmonic_timeline(inspected)
    assert reduced_harmony.analyzed_bars == harm.analyzed_bars
    assert source.midi == parse_smf(original).midi


def test_cross_feature_track_filters_preserve_independent_harmony():
    source = sample()
    rehearsal = rehearse_midi(source, staged(source))
    snapshot = parse_smf(rehearsal.encoded)
    baseline = analyze_harmonic_timeline(snapshot,
        HarmonicTimelineOptions(track=1))
    # Generated arpeggiator and metronome are distinct additional tracks.
    assert len(snapshot.midi.tracks) == 4
    arpeggiated = analyze_harmonic_timeline(snapshot,
        HarmonicTimelineOptions(track=2))
    click = analyze_harmonic_timeline(snapshot,
        HarmonicTimelineOptions(track=3))
    assert baseline.analyzed_bars[0].hypotheses[0]['symbol'] == 'C'
    assert arpeggiated.analyzed_bars[0].represented_pitch_classes >= 1
    assert click.analyzed_bars[0].input_notes == 0


def test_harmonic_cli_receipt_covers_rehearsal_output(tmp_path, capsys):
    source = sample()
    rehearsal = rehearse_midi(source, staged(source))
    input_path = tmp_path / 'rehearsal.mid'
    output_path = tmp_path / 'harmonic.json'
    input_path.write_bytes(rehearsal.encoded)
    old = input_path.read_bytes()
    assert harmonic_cli([str(input_path), '--source-sha256',
        sha256(old).hexdigest(), '--json-output', str(output_path)]) == 0
    receipt = json.loads(capsys.readouterr().out)
    saved = output_path.read_bytes()
    assert receipt['publication']['output_sha256'] == sha256(saved).hexdigest()
    assert json.loads(saved)['source_sha256'] == sha256(old).hexdigest()
    assert input_path.read_bytes() == old
    assert read_smf(input_path).midi == rehearsal.midi
    assert harmonic_cli([str(input_path), '--json-output', str(output_path)]) == 2
    assert output_path.read_bytes() == saved


def test_many_deterministic_original_rehearsals_have_stable_harmonic_output():
    source = sample()
    recipe = staged(source)
    before = source.sha256
    expected = None
    for _ in range(8):
        rehearsed = rehearse_midi(source, recipe)
        report = analyze_harmonic_timeline(parse_smf(rehearsed.encoded)).as_dict()
        payload = json.dumps(report,sort_keys=True,allow_nan=False)
        if expected is None:
            expected = (rehearsed.encoded, payload)
        else:
            assert expected == (rehearsed.encoded, payload)
        assert source.sha256 == before


def test_shared_redaction_keeps_arpeggiator_note_count_and_clicks():
    source = sample()
    rehearsed = parse_smf(rehearse_midi(source, staged(source)).encoded)
    clean = parse_smf(safe_share_midi(rehearsed).encoded)
    before = [(n.track, n.channel, n.pitch, n.start, n.key_release)
              for n in reconstruct_performance(rehearsed.midi).notes]
    after = [(n.track, n.channel, n.pitch, n.start, n.key_release)
             for n in reconstruct_performance(clean.midi).notes]
    assert before == after
    assert len(before) > 3
