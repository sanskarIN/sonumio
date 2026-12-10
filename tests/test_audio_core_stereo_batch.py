"""All-or-nothing stereo manifest and path validation regressions."""
from __future__ import annotations

from hashlib import sha256
import json
import pytest

from sonumio.audio_core.delivery_batch import DeliveryBatchItem
from sonumio.audio_core.errors import AudioContractError,AudioLimitError
from sonumio.audio_core.stereo_delivery import StereoDeliveryPolicy
from sonumio.audio_core.stereo_delivery_batch import (
    StereoBatchManifest,parse_stereo_batch,MAX_ITEMS,MAX_MANIFEST_BYTES,
)


def item(label='a',path='sub/test.wav',digest='a'*64):
    return DeliveryBatchItem(label,path,digest)


def test_roundtrip_and_manifest_digest():
    p=StereoBatchManifest(StereoDeliveryPolicy(minimum_equal_mix_retention=.5),
                          (item(),))
    assert parse_stereo_batch(p.encode())==p
    assert p.sha256==sha256(p.encode()).hexdigest()


def test_eight_valid_files():
    p=StereoBatchManifest(StereoDeliveryPolicy(),
        tuple(item(str(n),f'folder/{n}.wav') for n in range(8)))
    assert len(parse_stereo_batch(p.encode()).sources)==MAX_ITEMS


def test_duplicate_paths_and_labels():
    with pytest.raises(AudioContractError):
        StereoBatchManifest(StereoDeliveryPolicy(),(item(),item('b')))
    with pytest.raises(AudioContractError):
        StereoBatchManifest(StereoDeliveryPolicy(),(item(),item('a','other.wav')))


def test_missing_or_excess_sources():
    with pytest.raises(AudioLimitError):StereoBatchManifest(StereoDeliveryPolicy(),())
    with pytest.raises(AudioLimitError):StereoBatchManifest(StereoDeliveryPolicy(),
        tuple(item(str(n),f'folder/{n}.wav') for n in range(9)))


@pytest.mark.parametrize('payload',[
    b'',b'null',b'[]',b'NaN',b'{}',
    b'{"format":"wrong","policy":{},"sources":[]}',
    b'{"format":"sonumio-stereo-verified-batch-v1","policy":{},"sources":{}}',
    b'{"format":"sonumio-stereo-verified-batch-v1","format":"again","policy":{},"sources":[]}',
    b'{"format":"sonumio-stereo-verified-batch-v1","policy":{},"sources":[],"extra":1}',
])
def test_invalid_manifest_payload_rejected(payload):
    with pytest.raises((AudioContractError,AudioLimitError)):
        parse_stereo_batch(payload)


def test_malformed_source_schema_rejected():
    obj=json.loads(StereoBatchManifest(StereoDeliveryPolicy(),(item(),)).encode())
    obj['sources'][0]['danger']='unexpected'
    with pytest.raises(AudioContractError):parse_stereo_batch(json.dumps(obj).encode())


def test_manifest_size_limit():
    data=b' '*(MAX_MANIFEST_BYTES+1)
    with pytest.raises(AudioLimitError):parse_stereo_batch(data)
