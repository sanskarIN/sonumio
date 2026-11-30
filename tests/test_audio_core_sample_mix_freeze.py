from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
import zipfile

import numpy as np
import pytest

from sonumio.audio_core.errors import AudioContractError, AudioIntegrityError, AudioFormatError, AudioLimitError
from sonumio.audio_core.sample_mix_freeze import (FreezeSelection, create_freeze, verify_freeze,
    publish_freeze, read_freeze, preflight_freeze)
from sonumio.audio_core.sample_mix_render import PreparedMix
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_project import pcm_bytes
from test_audio_core_sample_mix_archive import fixture
from test_audio_core_sample_preview_export import rewrite


@pytest.mark.parametrize('selections',[(FreezeSelection('full'),), (FreezeSelection('bus','a'),),
    (FreezeSelection('bus','b'),FreezeSelection('full'),FreezeSelection('track-a','a'))])
def test_roundtrip_exact_float_pcm_and_replay(selections):
    b,r=fixture()
    expected=PreparedMix(b.project,b.sources,r.graph,r.options).render()
    data=create_freeze(b,r,selections)
    assert data==create_freeze(b,r,selections)
    checked=verify_freeze(data,expected_sha256=sha256(data).hexdigest(),replay_bundle=b)
    assert checked.replay_verified
    assert checked.manifest.recipe==r
    outputs={None:expected.audio,**dict(expected.nodes)}
    for selection in selections:
        identity,audio=checked.source(selection.name)
        assert pcm_bytes(audio)==pcm_bytes(outputs[selection.node])
        identity.verify(audio)
    assert not checked.summary()['quantization_applied']
    assert not verify_freeze(data).replay_verified


def test_freeze_preserves_overrange_samples():
    b,r=fixture()
    master=replace(r.graph.nodes[-1],gain=4.)
    r=replace(r,graph=replace(r.graph,nodes=(*r.graph.nodes[:-1],master)))
    expected=PreparedMix(b.project,b.sources,r.graph,r.options).render().audio
    data=create_freeze(b,r,(FreezeSelection('mix'),))
    actual=verify_freeze(data).source('mix')[1]
    np.testing.assert_array_equal(actual.samples,expected.samples)
    assert float(np.max(np.abs(actual.samples)))>1


@pytest.mark.parametrize('selections',[(),(FreezeSelection('x'),FreezeSelection('y')),
    (FreezeSelection('x'),FreezeSelection('x','a')),(FreezeSelection('x','missing'),)])
def test_reject_selection_errors(selections):
    b,r=fixture()
    with pytest.raises(SequenceError):
        preflight_freeze(b,r,selections)


def altered_manifest(data,modify):
    def edit(members):
        for name,payload in members:
            if name=='freeze.json':
                obj=json.loads(payload);modify(obj)
                payload=json.dumps(obj,sort_keys=True,separators=(',',':')).encode()
            yield name,payload
    return rewrite(data,edit)


@pytest.mark.parametrize('modify',[
    lambda obj:obj.update(format='unknown'),lambda obj:obj.update(recipe_sha256='0'*64),
    lambda obj:obj['streams'][0]['identity'].update(sha256='0'*64),
    lambda obj:obj['streams'][0]['identity'].update(frames=4),
    lambda obj:obj['streams'][0]['identity'].update(name='x'),
    lambda obj:obj['streams'][0]['selection'].update(node='unknown'),
    lambda obj:obj.update(extra=True),
])
def test_invalid_manifest_rejected(modify):
    b,r=fixture();data=create_freeze(b,r,(FreezeSelection('full'),))
    with pytest.raises((AudioContractError,SequenceError)):
        verify_freeze(altered_manifest(data,modify))


def test_replay_detects_provenance_change_even_with_valid_internal_hashes():
    b,r=fixture();data=create_freeze(b,r,(FreezeSelection('full'),))
    data=altered_manifest(data,lambda obj:obj.update(project_sha256='0'*64))
    assert verify_freeze(data).source('full')[0].frames==13
    with pytest.raises(AudioIntegrityError):
        verify_freeze(data,replay_bundle=b)


@pytest.mark.parametrize('variant',['payload','missing','extra','trailing','wrong-digest'])
def test_archive_tampering(variant):
    b,r=fixture();data=create_freeze(b,r,(FreezeSelection('full'),))
    def edit(members):
        for name,payload in members:
            if name.startswith('pcm/'):
                if variant=='missing':continue
                if variant=='payload':payload=bytes([payload[0]^1])+payload[1:]
            yield name,payload
        if variant=='extra':yield 'unknown',b'x'
    if variant=='trailing':data+=b'x'
    elif variant!='wrong-digest':data=rewrite(data,edit)
    with pytest.raises(AudioContractError):
        verify_freeze(data,expected_sha256='0'*64 if variant=='wrong-digest' else None)


def test_atomic_freeze_publication(tmp_path):
    b,r=fixture();path=tmp_path/'mix.zip';selected=(FreezeSelection('full'),)
    with pytest.raises(AudioIntegrityError):
        publish_freeze(path,b,r,selected,expected_sha256='0'*64)
    assert not path.exists()
    result=publish_freeze(path,b,r,selected)
    assert read_freeze(path,replay_bundle=b).archive_sha256==result.archive_sha256
    old=path.read_bytes()
    with pytest.raises((SequenceError,AudioContractError,FileExistsError)):
        publish_freeze(path,b,r,selected)
    assert path.read_bytes()==old
