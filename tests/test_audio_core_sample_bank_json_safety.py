"""Uniform strict JSON numeric handling across sample-bank documents."""
import math

import pytest

from sonumio.audio_core.sample_bank_sequence import SequenceError
from sonumio.audio_core.sample_bank_sequence_io import _parse_float, canonical_bytes, parse_arrangement
from sonumio.audio_core.sample_bank_project import parse_project
from sonumio.audio_core.sample_bank_edit import parse_transaction
from sonumio.audio_core.sample_bank_stem_archive import _parse_manifest
from sonumio.audio_core.sample_bank_mixer_io import parse_mix_plan
from sonumio.audio_core.sample_bank_mix_automation import parse_tick_automation
from sonumio.audio_core.sample_bank_mix_edit import parse_mix_edit, MixEdit
from sonumio.audio_core.sample_bank_mix_batch import parse_mix_batch

READERS = (parse_arrangement, parse_project, parse_transaction, _parse_manifest,
           parse_mix_plan, parse_tick_automation, parse_mix_edit, parse_mix_batch)


@pytest.mark.parametrize("reader", READERS)
@pytest.mark.parametrize("literal", [b"1e999", b"-1e999", b"9"*129+b".0"])
def test_numeric_overflow_rejected_before_schema_validation(reader, literal):
    with pytest.raises(SequenceError, match="JSON float"):
        reader(b'{"numeric":'+literal+b'}')


@pytest.mark.parametrize("reader", READERS)
@pytest.mark.parametrize("constant", [b"NaN", b"Infinity", b"-Infinity"])
def test_nonstandard_constants_rejected(reader, constant):
    with pytest.raises(SequenceError, match="Nonfinite JSON constant"):
        reader(b'{"numeric":'+constant+b'}')


@pytest.mark.parametrize("reader", READERS)
def test_duplicate_properties_rejected_before_schema_validation(reader):
    with pytest.raises(SequenceError, match="Duplicate JSON key"):
        reader(b'{"numeric":1.0,"numeric":2.0}')


@pytest.mark.parametrize("literal,expected", [
    ("-0.0", -0.0), ("1e-20", 1e-20), ("1e308", 1e308), ("1.25", 1.25),
])
def test_finite_literals_supported(literal, expected):
    assert _parse_float(literal) == expected
    assert math.isfinite(_parse_float(literal))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), object()])
def test_canonical_serializer_uses_domain_errors(value):
    with pytest.raises(SequenceError, match="finite canonical JSON"):
        canonical_bytes({"gain": value})


def test_canonical_serializer_rejects_circular_objects():
    obj = {}
    obj["self"] = obj
    with pytest.raises(SequenceError, match="finite canonical JSON"):
        canonical_bytes(obj)


def test_programmatic_mix_edit_rejects_nonfinite_nested_value():
    with pytest.raises(SequenceError, match="finite canonical JSON"):
        MixEdit.create("a"*64, [{"op": "control", "kind": "bus",
                                 "id": "master", "control": {"gain": float("inf")}}])
