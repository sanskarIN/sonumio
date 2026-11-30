"""Sample-clock audition, immutable cached PCM and transactional playback."""
from dataclasses import replace
import numpy as np
import pytest
from sonumio.audio_core.errors import AudioIntegrityError,AudioLimitError
from sonumio.audio_core.sample_instrument_transport import (InstrumentAuditionOptions,InstrumentTransport,InstrumentAuditionScript,
    parse_instrument_audition,run_instrument_audition)
from sonumio.audio_core.sample_sequence_preview import FrameRegion
from sonumio.audio_core.sample_transport_script import TransportOperation
from sonumio.audio_core.sample_instrument_model import InstrumentZone,SampleLoop,InstrumentNote
from sonumio.audio_core.sample_sequence import SequenceError
from test_audio_core_sample_instrument_bundle import bundled


def bundle():
    z=InstrumentZone('a','src',0,16,loop=SampleLoop(1,14,crossfade=3),interpolation='sinc16')
    return bundled(zones=(z,),notes=(InstrumentNote('a','main',0,40,64,127),),length=48,channels=2)


@pytest.mark.parametrize('block',[1,3,7,16])
@pytest.mark.parametrize('cache',[0,256,4096])
def test_seek_loop_exactness_with_and_without_cache(block,cache):
    b=bundle();p=b.prepare();ref=p.render(retain_parts=('main',))
    opts=InstrumentAuditionOptions(FrameRegion(3,42),('main',),block,cache,3)
    t=InstrumentTransport(p,opts);assert t.pull(2) is None;t.play()
    packet=t.pull(9);np.testing.assert_array_equal(packet.audio.samples,ref.audio.samples[:,3:12])
    t.set_loop(FrameRegion(5,13),reposition=True);t.seek(11)
    packet=t.pull(17);indices=[11,12,*range(5,13),*range(5,12)]
    np.testing.assert_array_equal(packet.audio.samples,ref.audio.samples[:,indices])
    np.testing.assert_array_equal(packet.stems[0].audio.samples,ref.parts['main'].samples[:,indices])
    assert packet.after.cursor==12 and packet.after.loop_wraps==2
    assert t.cache_report.cached_bytes<=cache and t.cache_report.cached_blocks<=3
    t.clear_cache();assert t.cache_report.cached_bytes==0 and t.snapshot==packet.after


def test_repeated_cached_region_does_not_charge_work():
    t=InstrumentTransport(bundle().prepare(),InstrumentAuditionOptions(FrameRegion(0,40),block_frames=8))
    t.play();t.pull(8);before=t.cache_report;t.seek(0);t.pull(8);after=t.cache_report
    assert after.work_units==before.work_units and after.hits==before.hits+1


def test_failed_pull_does_not_advance_cursor_and_charges_attempted_work():
    p=bundle().prepare();opts=InstrumentAuditionOptions(FrameRegion(0,40),block_frames=4,cache_bytes=0,
        pull_work=p.estimate_work(FrameRegion(0,4),block_frames=4))
    t=InstrumentTransport(p,opts);t.play();before=t.snapshot
    with pytest.raises(AudioLimitError): t.pull(8)
    assert t.snapshot==before and t.cache_report.rendered_frames==4 and t.cache_report.work_units>0


def test_audition_script_roundtrip_and_stems():
    b=bundle();opts=InstrumentAuditionOptions(FrameRegion(1,20),('main',),4)
    ops=(TransportOperation('play'),TransportOperation('pull',frames=5),TransportOperation('seek',frame=3),TransportOperation('pull',frames=4))
    script=InstrumentAuditionScript(b.archive_sha256,opts,ops);assert parse_instrument_audition(script.encode())==script
    r=run_instrument_audition(b,script);reference=b.prepare().render().audio.samples
    np.testing.assert_array_equal(r.audio.samples,reference[:,[1,2,3,4,5,3,4,5,6]])
    assert r.summary()['hardware_playback'] is False and len(r.receipts)==4
    with pytest.raises(AudioIntegrityError): run_instrument_audition(b,replace(script,bundle_sha256='a'*64))


def test_audition_invalid_geometry_and_retained_parts():
    b=bundle();p=b.prepare()
    with pytest.raises(SequenceError): InstrumentTransport(p,InstrumentAuditionOptions(FrameRegion(0,49)))
    with pytest.raises(SequenceError): InstrumentTransport(p,InstrumentAuditionOptions(FrameRegion(0,40),('unknown',)))
