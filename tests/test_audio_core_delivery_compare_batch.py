"""Reject invalid release comparison batches before opening any WAV file."""
from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
import json
import pytest

from sonumio.audio_core.delivery_compare import ComparisonPolicy
from sonumio.audio_core.delivery_compare_batch import (
    ComparisonPair, ComparisonManifest, parse_comparison_manifest,
    MAX_ITEMS, MAX_MANIFEST_BYTES, FORMAT,
)
from sonumio.audio_core.errors import AudioContractError, AudioLimitError


def pair(label='a',baseline='prior/a.wav',candidate='new/a.wav',
         old='a'*64,new='b'*64):
    return ComparisonPair(label,baseline,old,candidate,new)


def manifest(*pairs):
    return ComparisonManifest(ComparisonPolicy(),tuple(pairs))


def test_valid_manifest_roundtrip_and_stable_sha():
    value=manifest(pair(),pair('second','prior/b.wav','new/b.wav'))
    encoded=value.encode()
    assert parse_comparison_manifest(encoded)==value
    assert value.sha256==sha256(encoded).hexdigest()
    assert json.loads(encoded)['format']==FORMAT


def test_at_least_one_pair_and_upper_bound():
    with pytest.raises(AudioLimitError):manifest()
    with pytest.raises(AudioLimitError):manifest(*(pair(str(i),f'a/{i}.wav',f'b/{i}.wav') for i in range(MAX_ITEMS+1)))


def test_duplicate_labels_rejected():
    with pytest.raises(AudioContractError):manifest(pair(),pair('a','prior/b.wav','new/b.wav'))


def test_same_path_conflicting_digest_rejected():
    with pytest.raises(AudioContractError):manifest(pair(),pair('other','prior/a.wav','new/z.wav',old='f'*64))


@pytest.mark.parametrize('name',[
    '../secret.wav','/absolute.wav','one/../../bad.wav','evil\\evil.wav',
    'a//b.wav','http://fake.wav','C:/bad.wav','not-a-wave.txt','.wav/../x.wav',
    'a/./b.wav','', '/tmp/x.wav','a/\x00.wav',
])
def test_unsafe_path_rejected(name):
    with pytest.raises(AudioContractError):pair(baseline=name)


@pytest.mark.parametrize('bad', ['F'*64,'0'*63,'0'*65,'',True,None])
def test_malformed_digest_rejected(bad):
    with pytest.raises(AudioContractError):pair(old=bad)


@pytest.mark.parametrize('bad', ['',True,None,'bad label','a'*65])
def test_bad_label_rejected(bad):
    with pytest.raises(AudioContractError):pair(label=bad)


@pytest.mark.parametrize('raw',[
    b'',b'null',b'[]',b'NaN',b'{}',b'not json',
    b'{"format":"other","policy":{},"pairs":[]}',
    b'{"format":"sonumio-verified-release-comparison-batch-v1","policy":{},"pairs":[]}',
    b'{"format":"sonumio-verified-release-comparison-batch-v1","policy":{},"pairs":{},"typo":5}',
    b'{"format":"sonumio-verified-release-comparison-batch-v1","format":"copy","policy":{},"pairs":[]}',
])
def test_invalid_batch_json_rejected(raw):
    with pytest.raises((AudioContractError,AudioLimitError)):
        parse_comparison_manifest(raw)


def test_wrong_pair_shape_rejected():
    obj=json.loads(manifest(pair()).encode())
    obj['pairs'][0]['unexpected']=True
    with pytest.raises(AudioContractError):parse_comparison_manifest(json.dumps(obj).encode())


def test_batch_byte_budget_rejected():
    with pytest.raises(AudioLimitError):parse_comparison_manifest(b' '*(MAX_MANIFEST_BYTES+1))


def test_eight_valid_pairs():
    m=manifest(*(pair(str(i),f'old/{i}.wav',f'next/{i}.wav') for i in range(8)))
    assert len(parse_comparison_manifest(m.encode()).pairs)==8
