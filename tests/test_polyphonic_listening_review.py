"""Guard the scope and scheduling of original release-listening inputs."""
from scripts import polyphonic_listening_review as review
from sonumio.audio_core.polyphonic_synthesis_io import parse_plan
from sonumio.music_midi_read import decode_midi


def test_original_listening_workloads_are_distinct_bounded_and_cover_supported_rates():
    import json

    scenarios = list(review.scenes())
    names = [name for _, name, _, _ in scenarios]
    assert len(set(names)) == len(names) >= 16
    assert all(prompt for _, _, prompt, _ in scenarios)
    rates = set()
    capacities = set()
    for folder, _, _, plan in scenarios:
        if isinstance(plan, tuple):
            raw, settings = plan
            midi = decode_midi(raw)
            assert midi.format == 1 and midi.ppq == 480 and len(midi.tracks) == 3
            assert len(midi.notes) >= 15
            assert sum(event.kind == 0x51 for event in midi.tracks[0].meta) == 3
            assert all(event.kind in (0x80, 0x90) for track in midi.tracks for event in track.channels)
            rates.add(settings["sample-rate"])
        else:
            renderer = parse_plan(json.dumps(plan).encode())
            rate = renderer.settings.sample_rate
            assert 0 < renderer.frames <= rate * 10
            rates.add(rate)
            if folder == "05-polyphony":
                capacities.add(renderer.settings.polyphony)
                assert len(plan["notes"]) == renderer.settings.polyphony
                assert all(row["start"] == 0 for row in plan["notes"])
    assert rates == set(review.RATES)
    assert capacities == {8, 16, 32, 64}
