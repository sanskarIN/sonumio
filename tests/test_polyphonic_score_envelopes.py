"""Contract and public score export checks for optional voice envelopes."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import wave

import numpy as np
import pytest

from sonumio.audio_core.polyphonic_fm_envelope import FMEnvelope
from sonumio.audio_core.polyphonic_stage_envelope import EnvelopeSpec
from sonumio.audio_core.polyphonic_synthesis import (
    Envelope, FMTimbre, Note, PolyphonicRenderer, Settings, SynthesisError,
)
from sonumio.audio_core.polyphonic_synthesis_io import parse_plan
from sonumio.audio_core.sample_instrument_cli import main


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "polyphonic_score_envelopes.json"


@pytest.fixture
def score():
    return json.loads(EXAMPLE.read_bytes())


def serialize(score):
    return json.dumps(score, allow_nan=False).encode("utf-8")


def remove_envelopes(score):
    old = deepcopy(score)
    del old["notes"][0]["amplitude_envelope"]
    del old["timbres"]["fm_keys"]["operator_envelope"]
    return old


def attack_row(score):
    return score["notes"][0]["amplitude_envelope"]


def index_row(score):
    return score["timbres"]["fm_keys"]["operator_envelope"]


def block_bytes(renderer, block):
    return np.concatenate(tuple(renderer.blocks(block))).tobytes()


def typed_renderer(score, *, block=257):
    notes = [Note(**note) for note in remove_envelopes(score)["notes"]]
    settings = Settings(**score["settings"])
    fm = FMTimbre(
        2., .6875, 6.25, Envelope(.004, .12, .62, .16),
        .07, -.22, .45,
        FMEnvelope(EnvelopeSpec(.065, .026, .10, .36, .14, "smooth", "smooth", "smooth"), .13),
    )
    envelopes = {
        "held-additive-left": EnvelopeSpec(
            .042, .053, .062, .45, .12, "smooth", "linear", "exponential")
    }
    renderer = PolyphonicRenderer(
        notes, settings, duration_frames=14400, timbres={"fm_keys": fm},
        voice_envelopes=envelopes,
    )
    return block_bytes(renderer, block)


def test_json_matches_directly_constructed_dsp_controls(score):
    source = serialize(score)
    expected = typed_renderer(score)
    for size in (37, 257, 730, 4096):
        actual = parse_plan(source)
        assert actual.frames == 14400
        assert block_bytes(actual, size) == expected
        assert actual.stats.started == 3
        assert actual.stats.clipping == 0


def test_every_envelope_changes_its_own_voice_and_not_the_other_channel(score):
    score["settings"]["gain_mode"] = "fixed"
    reference = parse_plan(serialize(remove_envelopes(score)))
    old = np.concatenate(tuple(reference.blocks()))
    only_stage = deepcopy(score)
    del only_stage["timbres"]["fm_keys"]["operator_envelope"]
    left = np.concatenate(tuple(parse_plan(serialize(only_stage)).blocks()))
    only_fm = deepcopy(score)
    del only_fm["notes"][0]["amplitude_envelope"]
    right = np.concatenate(tuple(parse_plan(serialize(only_fm)).blocks()))
    # A hard-left source has exactly zero right gain. Hard right cosine is
    # binary64-near zero, not mathematically exact; bound that residual.
    assert np.array_equal(old[:, 1], left[:, 1])
    assert np.max(np.abs(old[:, 0] - right[:, 0])) <= 1e-15
    assert np.max(np.abs(old[:, 0] - left[:, 0])) > .01
    assert np.max(np.abs(old[:, 1] - right[:, 1])) > .01


def test_explicit_fm_floor_unity_keeps_fixed_fm_output_as_bytes(score):
    old = remove_envelopes(score)
    neutral = deepcopy(old)
    neutral["timbres"]["fm_keys"]["operator_envelope"] = {
        **index_row(score), "index_floor_ratio": 1.,
    }
    assert block_bytes(parse_plan(serialize(old)), 257) == block_bytes(
        parse_plan(serialize(neutral)), 777)


def test_defaults_are_unambiguous_and_allow_zero_stages_for_additive_only(score):
    explicit = deepcopy(score)
    for key, curve in (
            ("attack_curve", "linear"), ("decay_curve", "exponential"),
            ("release_curve", "exponential")):
        attack_row(score).pop(key)
        attack_row(explicit)[key] = curve
    for config in (score, explicit):
        attack_row(config).update(attack_seconds=0., hold_seconds=0., decay_seconds=0.,
                                  release_seconds=0.)
    for key in ("attack_curve", "decay_curve", "release_curve"):
        index_row(explicit)["shape"][key] = "smooth"
    index_row(explicit)["index_floor_ratio"] = 0.
    index_row(score).pop("index_floor_ratio")
    assert block_bytes(parse_plan(serialize(score)), 500) == block_bytes(
        parse_plan(serialize(explicit)), 500)


@pytest.mark.parametrize(("key", "value"), [
    ("attack_seconds", True),
    ("hold_seconds", -1.),
    ("release_seconds", 10.01),
    ("decay_seconds", [0]),
    ("sustain_level", "0.40"),
    ("sustain_level", 1.01),
    ("hold_samples", 1200),
    ("release_curve", "unknown"),
    ("attack_curve", None),
])
def test_additive_schema_rejects_wrong_units_ranges_or_types(score, key, value):
    attack_row(score)[key] = value
    with pytest.raises(SynthesisError, match="note amplitude_envelope"):
        parse_plan(serialize(score))


@pytest.mark.parametrize("bad", [None, False, [], {}, {"shape": {}},
    {"shape": None}, {"index_floor_ratio": 1.}, {"shape": {"attack_frames": 20}}])
def test_nonobject_and_incomplete_operator_schemas_fail_closed(score, bad):
    score["timbres"]["fm_keys"]["operator_envelope"] = bad
    with pytest.raises(SynthesisError, match="operator_envelope"):
        parse_plan(serialize(score))


@pytest.mark.parametrize("bad", [True, None, -.01, 1.01, "0.2", [0.2]])
def test_invalid_operator_floor_is_rejected(score, bad):
    index_row(score)["index_floor_ratio"] = bad
    with pytest.raises(SynthesisError, match="index floor"):
        parse_plan(serialize(score))


@pytest.mark.parametrize(("field", "value"), [
    ("attack_seconds", 0.), ("decay_seconds", .009),
    ("release_seconds", .001), ("decay_curve", "linear"),
    ("attack_curve", "exponential"),
])
def test_operator_ramps_respect_slew_contract(score, field, value):
    index_row(score)["shape"][field] = value
    with pytest.raises(SynthesisError, match="smooth curves of at least 10 ms"):
        parse_plan(serialize(score))


@pytest.mark.parametrize("instrument", ["fm_keys", "bell", "sub_bass", "string"])
def test_note_amplitude_control_rejects_non_additive_effective_models(score, instrument):
    score["notes"][0]["instrument"] = instrument
    with pytest.raises(SynthesisError, match="held-additive-left.*additive voices only"):
        parse_plan(serialize(score))


def test_note_amplitude_eligibility_uses_effective_model_not_preset_spelling(score):
    score["timbres"]["sine"] = deepcopy(score["timbres"]["fm_keys"])
    with pytest.raises(SynthesisError, match="additive voices only"):
        parse_plan(serialize(score))
    score["timbres"]["fm_keys"] = dict(
        amplitudes=[1.], damping=0., damping_power=0., brightness=0., envelope={})
    del score["timbres"]["sine"]
    score["notes"][0]["instrument"] = "fm_keys"
    assert parse_plan(serialize(score)).frames == 14400


def test_payload_duplicate_keys_nonfinite_and_unexpected_locations(score):
    payload = serialize(score)
    duplicate = payload.replace(b'"sustain_level": 0.45', b'"sustain_level": 0.45, "sustain_level": 0.2')
    assert duplicate != payload
    for raw, message in (
        (duplicate, "duplicate JSON key"),
        (payload.replace(b'"hold_seconds": 0.053', b'"hold_seconds": NaN'), "nonfinite JSON"),
        (payload.replace(b'"hold_seconds": 0.053', b'"hold_seconds": 1e999'), "amplitude_envelope"),
    ):
        assert raw != payload
        with pytest.raises(SynthesisError, match=message):
            parse_plan(raw)
    misplaced = deepcopy(score)
    misplaced["notes"][0]["operator_envelope"] = index_row(score)
    with pytest.raises(SynthesisError, match="note: unexpected"):
        parse_plan(serialize(misplaced))


@pytest.mark.parametrize("encoding", [(), ("--wav-format", "float32")])
def test_public_synthesize_geometry_hash_and_partition_receipts(score, encoding, tmp_path, capsys):
    path = tmp_path / "score.json"
    raw = serialize(score)
    path.write_bytes(raw)
    outputs = []
    receipts = []
    for block in (127, 1024):
        out = tmp_path / f"part-{block}.wav"
        assert main(["synthesize", str(path), "--output", str(out),
                     "--block-frames", str(block), "--overwrite", *encoding]) == 0
        receipt = json.loads(capsys.readouterr().out)
        wav = out.read_bytes()
        assert receipt["sha256"] == sha256(wav).hexdigest()
        assert receipt["score_sha256"] == sha256(raw).hexdigest()
        assert receipt["clipping"] == 0
        assert (receipt["frames"], receipt["channels"], receipt["sample_rate"]) == (14400, 2, 24000)
        outputs.append(wav)
        receipts.append(receipt)
    assert outputs[0] == outputs[1]
    assert receipts[0]["sha256"] == receipts[1]["sha256"]
    if not encoding:
        with wave.open(str(tmp_path / "part-127.wav"), "rb") as audio:
            assert (audio.getnframes(), audio.getsampwidth(), audio.getnchannels()) == (14400, 3, 2)


@pytest.mark.parametrize("encoding", [(), ("--wav-format", "pcm16")])
@pytest.mark.parametrize("existing", [False, True])
def test_unsupported_combination_does_not_publish_or_replace(score, encoding, existing, tmp_path, capsys):
    score["notes"][0]["instrument"] = "fm_keys"
    source, target = tmp_path / "bad.json", tmp_path / "result.wav"
    source.write_bytes(serialize(score))
    if existing:
        target.write_bytes(b"old valid target is not ours to clobber")
    assert main(["synthesize", str(source), "--output", str(target), "--overwrite", *encoding]) == 2
    captured = capsys.readouterr()
    assert "additive voices only" in captured.err and not captured.out
    if existing:
        assert target.read_bytes() == b"old valid target is not ours to clobber"
    else:
        assert not target.exists()
    assert not list(tmp_path.glob(".sonumio-stream-*.partial"))
