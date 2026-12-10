"""All-or-nothing relative-path batch delivery inspection and source hashes."""
from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import wave

import numpy as np
import pytest

from sonumio.audio_core.delivery_audit import DeliveryPolicy, DeliveryAuditOptions, POLICY_FORMAT
from sonumio.audio_core.delivery_batch import (
    DeliveryBatchItem, DeliveryBatchManifest, MAX_ITEMS,
    MANIFEST_FORMAT, parse_delivery_batch_manifest, read_batch_manifest,
    inspect_delivery_batch, _clean_relative_name, MAX_MANIFEST_BYTES,
)
from sonumio.audio_core.delivery_batch_cli import main
from sonumio.audio_core.errors import AudioContractError, AudioIntegrityError, AudioLimitError


def _wav(path: Path, *, amplitude=.3, frames=48000, rate=48000):
    t=np.arange(frames,dtype=np.float64)
    pcm=np.rint(amplitude*np.sin(t*(2*np.pi*997/rate))*32767).astype('<i2')
    path.parent.mkdir(parents=True,exist_ok=True)
    with wave.open(str(path),'wb') as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(rate)
        writer.writeframes(pcm.tobytes())
    return sha256(path.read_bytes()).hexdigest()


def _manifest(path,items,policy=DeliveryPolicy()):
    document={
        'format':MANIFEST_FORMAT,
        'policy':{'format':POLICY_FORMAT,'limits':asdict(policy)},
        'sources':items,
    }
    path.write_bytes(json.dumps(document,sort_keys=True,separators=(',',':')).encode('utf-8'))
    return document


def _source(label,path,digest):
    return {'label':label,'relative_path':path,'expected_sha256':digest}


def test_parse_canonical_batch_and_digest(tmp_path):
    digest='a'*64
    path=tmp_path/'manifest.json'
    _manifest(path,[_source('a','audio/one.wav',digest)])
    parsed=read_batch_manifest(path)
    assert parsed.sources==(DeliveryBatchItem('a','audio/one.wav',digest),)
    assert parsed.policy==DeliveryPolicy()
    assert parsed.sha256==parse_delivery_batch_manifest(path.read_bytes()).sha256
    assert len(parsed.sha256)==64


def test_verified_batch_success_and_reproducible_report(tmp_path):
    first=_wav(tmp_path/'first.wav',amplitude=.2)
    second=_wav(tmp_path/'sub'/'second.wav',amplitude=.3)
    path=tmp_path/'manifest.json'
    _manifest(path,[_source('first','first.wav',first),
                    _source('second','sub/second.wav',second)],
              DeliveryPolicy(maximum_sample_peak=.6))
    a=inspect_delivery_batch(path)
    b=inspect_delivery_batch(path)
    assert a.passed and b.passed
    assert a.digest==b.digest
    assert a.as_dict()['passed_count']==2
    assert [x.label for x in a.sources]==['first','second']
    assert [x.audit.source_sha256 for x in a.sources]==[first,second]
    assert a.as_dict()['source_files_modified'] is False
    assert a.as_dict()['broadcast_meter_certified'] is False


def test_source_policy_failure_is_not_a_hash_failure(tmp_path):
    first=_wav(tmp_path/'pass.wav',amplitude=.2)
    second=_wav(tmp_path/'fail.wav',amplitude=.7)
    path=tmp_path/'manifest.json'
    _manifest(path,[_source('pass','pass.wav',first),_source('fail','fail.wav',second)],
              DeliveryPolicy(maximum_sample_peak=.5))
    inspected=inspect_delivery_batch(path)
    assert inspected.passed is False
    assert inspected.as_dict()['passed_count']==1
    assert inspected.as_dict()['failed_count']==1
    assert inspected.sources[0].audit.passed
    assert [finding.code for finding in inspected.sources[1].audit.findings]==['sample-peak-high']


def test_cli_reports_complete_audit_before_policy_failure_exit(tmp_path,capsys):
    sha=_wav(tmp_path/'mix.wav',amplitude=.7)
    path=tmp_path/'manifest.json'
    _manifest(path,[_source('mix','mix.wav',sha)],DeliveryPolicy(maximum_sample_peak=.5))
    assert main([str(path),'--fail-on-findings'])==1
    document=json.loads(capsys.readouterr().out)
    assert document['file_count']==1
    assert document['failed_count']==1
    assert document['verified_sources'] is True
    assert document['items'][0]['audit']['findings'][0]['code']=='sample-peak-high'


def test_cli_summary_retains_hash_and_policy_decisions(tmp_path,capsys):
    sha=_wav(tmp_path/'mix.wav')
    path=tmp_path/'manifest.json'
    _manifest(path,[_source('mix','mix.wav',sha)])
    assert main([str(path),'--summary-only'])==0
    data=json.loads(capsys.readouterr().out)
    assert data['passed'] is True
    assert data['items'][0]['source_sha256']==sha
    assert len(data['items'][0]['audit_sha256'])==64
    assert 'audit' not in data['items'][0]


def test_batch_wrong_digest_does_not_emit_json(tmp_path,capsys):
    _wav(tmp_path/'one.wav')
    _wav(tmp_path/'two.wav')
    path=tmp_path/'manifest.json'
    _manifest(path,[_source('one','one.wav',sha256((tmp_path/'one.wav').read_bytes()).hexdigest()),
                    _source('two','two.wav','0'*64)])
    assert main([str(path)])==2
    stdout=capsys.readouterr().out
    assert stdout==''


def test_batch_truncated_later_source_yields_no_partial_report(tmp_path,capsys):
    first=_wav(tmp_path/'one.wav')
    second=_wav(tmp_path/'two.wav')
    path=tmp_path/'manifest.json'
    _manifest(path,[_source('one','one.wav',first),_source('two','two.wav',second)])
    raw=(tmp_path/'two.wav').read_bytes()
    (tmp_path/'two.wav').write_bytes(raw[:-20])
    assert main([str(path)])==2
    assert capsys.readouterr().out==''


@pytest.mark.parametrize('bad',["../x.wav","a/../x.wav","./x.wav","/tmp/x.wav",
                                "C:\\x.wav","x.txt","a//x.wav","", "x.wav/"])
def test_source_path_traversal_and_ambiguous_names_rejected(bad):
    with pytest.raises(AudioContractError):_clean_relative_name(bad)


def test_duplicate_labels_and_paths_rejected():
    a=DeliveryBatchItem('a','a.wav','a'*64)
    b=DeliveryBatchItem('a','b.wav','b'*64)
    c=DeliveryBatchItem('c','a.wav','c'*64)
    with pytest.raises(AudioContractError):DeliveryBatchManifest(DeliveryPolicy(),(a,b))
    with pytest.raises(AudioContractError):DeliveryBatchManifest(DeliveryPolicy(),(a,c))


def test_bad_label_and_digest_rejected():
    with pytest.raises(AudioContractError):DeliveryBatchItem('label with space','a.wav','a'*64)
    with pytest.raises(AudioContractError):DeliveryBatchItem('x','a.wav','not_sha')
    with pytest.raises(AudioContractError):DeliveryBatchItem('x','a.wav',True)


def test_manifest_bound_8_sources():
    items=tuple(DeliveryBatchItem(str(i),f'{i}.wav','a'*64) for i in range(MAX_ITEMS+1))
    with pytest.raises(AudioLimitError):DeliveryBatchManifest(DeliveryPolicy(),items)
    with pytest.raises(AudioLimitError):DeliveryBatchManifest(DeliveryPolicy(),tuple())


def test_manifest_bounded_byte_length():
    with pytest.raises(AudioLimitError):parse_delivery_batch_manifest(b'a'*(MAX_MANIFEST_BYTES+1))


@pytest.mark.parametrize('bad',[
    b'{}',b'[]',b'NaN',
    b'{"format":"sonumio-verified-delivery-batch-v1","policy":{},"sources":[]}',
    b'{"format":"sonumio-verified-delivery-batch-v1","format":"duplicate","policy":{},"sources":[]}',
])
def test_malformed_manifest_fails_closed(bad):
    with pytest.raises((AudioContractError,AudioLimitError)):
        parse_delivery_batch_manifest(bad)


def test_symlink_leaf_rejected(tmp_path):
    sha=_wav(tmp_path/'real.wav')
    link=tmp_path/'link.wav'
    try:link.symlink_to(tmp_path/'real.wav')
    except OSError:pytest.skip('OS does not permit symlinks')
    path=tmp_path/'manifest.json'
    _manifest(path,[_source('link','link.wav',sha)])
    with pytest.raises(AudioContractError):inspect_delivery_batch(path)


def test_relative_directory_symlink_escape_rejected(tmp_path):
    outer=tmp_path/'outer'
    outer.mkdir()
    sha=_wav(tmp_path/'escape.wav')
    folder=outer/'alias'
    try:folder.symlink_to(tmp_path,target_is_directory=True)
    except OSError:pytest.skip('OS does not permit directory symlinks')
    path=outer/'manifest.json'
    _manifest(path,[_source('escape','alias/escape.wav',sha)])
    with pytest.raises((AudioContractError,ValueError)):
        inspect_delivery_batch(path)


def test_missing_manifest_source_fails_before_any_result(tmp_path,capsys):
    path=tmp_path/'manifest.json'
    _manifest(path,[_source('missing','absent.wav','f'*64)])
    assert main([str(path)])==2
    assert capsys.readouterr().out==''


def test_non48khz_source_rejected_without_partial_batch(tmp_path,capsys):
    sha=_wav(tmp_path/'44.wav',rate=44100)
    path=tmp_path/'manifest.json'
    _manifest(path,[_source('other','44.wav',sha)])
    assert main([str(path)])==2
    assert capsys.readouterr().out==''


def test_all_pinned_sources_are_immutable(tmp_path):
    sha1=_wav(tmp_path/'a.wav')
    sha2=_wav(tmp_path/'b.wav')
    path=tmp_path/'manifest.json'
    _manifest(path,[_source('a','a.wav',sha1),_source('b','b.wav',sha2)])
    inspect_delivery_batch(path,options=DeliveryAuditOptions(packet_frames=337))
    assert sha256((tmp_path/'a.wav').read_bytes()).hexdigest()==sha1
    assert sha256((tmp_path/'b.wav').read_bytes()).hexdigest()==sha2
