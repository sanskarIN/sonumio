from dataclasses import replace
from hashlib import sha256
import pytest
from sonumio.audio_core import sample_instrument_batch as batch
from sonumio.audio_core.errors import AudioIntegrityError, AudioLimitError, AudioContractError
from sonumio.audio_core.sample_instrument_archive import InstrumentArchiveOptions, verify_instrument_render_archive
from sonumio.audio_core.sample_sequence_preview import FrameRegion
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_project import _json, _decode
from test_audio_core_sample_instrument_bundle import bundled, entries, archive_from


def plan(b):
    return batch.InstrumentBatchPlan(b.archive_sha256, (
        batch.InstrumentBatchJob('intro', InstrumentArchiveOptions(FrameRegion(0,8))),
        batch.InstrumentBatchJob('body', InstrumentArchiveOptions(FrameRegion(3,20), encoding='float32'))))


def test_replay_and_selection():
    b=bundled(); p=plan(b)
    assert batch.parse_instrument_batch(p.encode())==p
    raw=batch.create_instrument_batch(b,p,block_frames=3)
    assert raw==batch.create_instrument_batch(b,p,block_frames=7)
    verified=batch.verify_instrument_batch(raw,replay_bundle=b,block_frames=5)
    assert verified.replay_verified and verified.sha256==sha256(raw).hexdigest()
    for job in p.jobs:
        payload, record=batch.select_instrument_job(raw,job.name)
        assert record.sha256==sha256(payload).hexdigest()
        assert verify_instrument_render_archive(payload,replay_bundle=b).manifest.options==job.options


def test_aggregate_work_checked_before_render(monkeypatch):
    b=bundled(); p=plan(b)
    estimate=batch.estimate_instrument_batch(b,p)
    monkeypatch.setattr(batch,'MAX_BATCH_WORK',sum(e.work_units for e in estimate)-1)
    monkeypatch.setattr(batch,'create_instrument_render_archive',lambda *a,**k: pytest.fail('render before preflight'))
    with pytest.raises(AudioLimitError): batch.create_instrument_batch(b,p)


def test_all_or_nothing_expected_digest(tmp_path):
    b=bundled(); p=plan(b)
    p=replace(p,jobs=(p.jobs[0],replace(p.jobs[1],expected_sha256='0'*64)))
    dst=tmp_path/'batch.zip';dst.write_bytes(b'keep')
    with pytest.raises(AudioIntegrityError): batch.publish_instrument_batch(dst,b,p,overwrite=True)
    assert dst.read_bytes()==b'keep'


@pytest.mark.parametrize('kind',['extra','trailing','missing','bad-digest','wrong-job','bad-plan'])
def test_tampering(kind):
    b=bundled();raw=batch.create_instrument_batch(b,plan(b)); rows=entries(raw)
    if kind=='extra': raw=archive_from(rows+[('bad',b'x')])
    elif kind=='trailing': raw+=b'x'
    elif kind=='missing': raw=archive_from(rows[1:])
    else:
        index=next(i for i,(name,_) in enumerate(rows) if name==batch.INDEX)
        obj=_decode(rows[index][1]); records=obj['records']
        if kind=='bad-digest': records[0]['sha256']='0'*64
        elif kind=='wrong-job': records[0]['name']='bad'
        else: obj['plan_sha256']='0'*64
        rows[index]=(batch.INDEX,_json(obj));raw=archive_from(rows)
    with pytest.raises((AudioContractError,SequenceError)): batch.verify_instrument_batch(raw)


def test_wrong_source_and_duplicate_names():
    b=bundled();p=plan(b)
    with pytest.raises(AudioIntegrityError): batch.estimate_instrument_batch(b,replace(p,source_sha256='0'*64))
    with pytest.raises(SequenceError): replace(p,jobs=(p.jobs[0],p.jobs[0]))
    with pytest.raises(SequenceError): batch.select_instrument_job(batch.create_instrument_batch(b,p),'missing')
