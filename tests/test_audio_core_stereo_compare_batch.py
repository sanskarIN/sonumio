"""Strict bounded stereo comparison manifest and atomic batch contracts."""
from dataclasses import asdict
from pathlib import Path
import json
import pytest

from sonumio.audio_core.delivery_compare_batch import ComparisonPair
from sonumio.audio_core.errors import AudioContractError, AudioLimitError
from sonumio.audio_core.stereo_compare import StereoComparisonPolicy
from sonumio.audio_core.stereo_compare_batch import (
    FORMAT, StereoComparisonManifest, parse_stereo_comparison_manifest,
    read_stereo_comparison_manifest, compare_stereo_batch,
)

SHA0='0'*64
SHA1='1'*64
SHA2='2'*64


def pair(label='mix',reference='source.wav',candidate='new.wav',sha0=SHA0,sha1=SHA1):
    return ComparisonPair(label,reference,sha0,candidate,sha1)


def manifest(*pairs):
    return StereoComparisonManifest(StereoComparisonPolicy(maximum_correlation_drop=.25),tuple(pairs))


def test_manifest_round_trip_and_digest():
    original=manifest(pair())
    loaded=parse_stereo_comparison_manifest(original.encode())
    assert loaded==original
    assert loaded.sha256==original.sha256
    assert json.loads(original.encode())['format']==FORMAT


def test_maximum_eight_pairs_accepted():
    rows=tuple(pair(f'track_{i}',f'old_{i}.wav',f'new_{i}.wav') for i in range(8))
    assert parse_stereo_comparison_manifest(manifest(*rows).encode()).pairs==rows


@pytest.mark.parametrize('count',[0,9])
def test_batch_size_bounds(count):
    rows=tuple(pair(f'item_{i}',f'old_{i}.wav',f'new_{i}.wav') for i in range(count))
    with pytest.raises(AudioLimitError):manifest(*rows)


def test_duplicate_labels_rejected():
    with pytest.raises(AudioContractError):
        manifest(pair('same','a.wav','b.wav'),pair('same','c.wav','d.wav'))


def test_conflicting_sha_pins_for_same_filename_rejected():
    with pytest.raises(AudioContractError):
        manifest(pair('one','shared.wav','b.wav',SHA0,SHA1),
                 pair('two','c.wav','shared.wav',SHA0,SHA2))


def test_reuse_of_shared_source_with_matching_digest_is_allowed():
    rows=(pair('one','shared.wav','b.wav',SHA0,SHA1),
          pair('two','shared.wav','c.wav',SHA0,SHA2))
    assert manifest(*rows).pairs==rows


@pytest.mark.parametrize('payload',[b'',b'[]',b'{}',b'null',b'{',b'\xff',
    b'{"format":"sonumio-stereo-release-comparison-batch-v1","policy":{},"pairs":[]}',
    b'{"format":"bad","policy":{},"pairs":[]}',
    b'{"format":"sonumio-stereo-release-comparison-batch-v1","policy":{},"pairs":[],"junk":1}',
    b'{' + b'"a":1,'*10000+b'"z":2}',
])
def test_malformed_manifest_rejected(payload):
    with pytest.raises((AudioContractError,AudioLimitError)):
        parse_stereo_comparison_manifest(payload)


def test_manifest_rejects_duplicate_json_properties():
    doc=json.loads(manifest(pair()).encode())
    raw=json.dumps(doc,separators=(',',':'))
    raw=raw.replace('"pairs":','"pairs":[],"pairs":')
    with pytest.raises(AudioContractError):parse_stereo_comparison_manifest(raw.encode())


@pytest.mark.parametrize('invalid',[
 {'baseline_path':'../escape.wav'},
 {'candidate_path':'/abs/path.wav'},
 {'candidate_path':'back\\slash.wav'},
 {'candidate_sha256':'not-sha'},
 {'label':'bad label'},
])
def test_manifest_invalid_pair_fields_fail_closed(invalid):
    raw=json.loads(manifest(pair()).encode())
    raw['pairs'][0].update(invalid)
    with pytest.raises(AudioContractError):
        parse_stereo_comparison_manifest(json.dumps(raw).encode())


def test_manifest_rejects_unexpected_pair_fields():
    raw=json.loads(manifest(pair()).encode())
    raw['pairs'][0]['unknown']=12
    with pytest.raises(AudioContractError):parse_stereo_comparison_manifest(json.dumps(raw).encode())


def test_manifest_rejects_invalid_policy_on_inner_schema():
    raw=json.loads(manifest(pair()).encode())
    raw['policy']['limits']['maximum_correlation_drop']=-1
    with pytest.raises(AudioContractError):parse_stereo_comparison_manifest(json.dumps(raw).encode())


def test_manifest_file_loader_rejects_symlink(tmp_path):
    target=tmp_path/'actual.json'
    target.write_bytes(manifest(pair()).encode())
    link=tmp_path/'sym.json'
    try:link.symlink_to(target)
    except (OSError,NotImplementedError):pytest.skip('symlinks unsupported')
    with pytest.raises(AudioContractError):read_stereo_comparison_manifest(link)


def test_manifest_file_loader_rejects_directory(tmp_path):
    with pytest.raises(AudioContractError):read_stereo_comparison_manifest(tmp_path)


def test_manifest_file_loader_loads_trusted_regular_file(tmp_path):
    p=tmp_path/'manifest.json'
    original=manifest(pair())
    p.write_bytes(original.encode())
    assert read_stereo_comparison_manifest(p)==original


def test_batch_refuses_bad_packet_size_before_io(tmp_path):
    for frames in (0,-1,True,65537):
        with pytest.raises(AudioContractError):
            compare_stereo_batch(tmp_path/'missing.json',packet_frames=frames)
