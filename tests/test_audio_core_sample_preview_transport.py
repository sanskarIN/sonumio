from dataclasses import replace
import json

import numpy as np
import pytest

from sonumio.audio_core.errors import AudioIntegrityError, AudioLimitError
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_bundle import create_bundle, verify_bundle
from sonumio.audio_core.sample_sequence_preview import FrameRegion, PreviewOptions, prepare_project_preview
from sonumio.audio_core.sample_preview_transport import PreviewTransport
from sonumio.audio_core.sample_transport_script import (TransportOperation as Op, TransportScript,
    encode_transport_script, parse_transport_script, run_transport_script)
from test_audio_core_sample_sequence_project import project_fixture


def setup(stems=False, region=FrameRegion(0, 8000)):
    project, sources = project_fixture()
    options = PreviewOptions(region, retain_stems=stems)
    prepared = prepare_project_preview(project, sources, options)
    return prepared, options, verify_bundle(create_bundle(project, sources))


@pytest.mark.parametrize('block', [1, 2, 97, 1000, 8192])
def test_transport_nonloop_partition_matches_preview(block):
    prepared, _, _ = setup(region=FrameRegion(3998, 4100), stems=True)
    transport = PreviewTransport(prepared)
    assert transport.pull(block) is None
    transport.play()
    packets = []
    while transport.snapshot.state == 'playing':
        packets.append(transport.pull(block))
    actual = np.concatenate([p.audio.samples for p in packets], axis=1)
    expected = prepared.render()
    np.testing.assert_array_equal(actual, expected.audio.samples)
    for i, stem in enumerate(expected.stems):
        np.testing.assert_array_equal(np.concatenate([p.stems[i].audio.samples for p in packets], axis=1), stem.audio.samples)
    assert transport.snapshot.cursor == 4100
    assert transport.snapshot.emitted_frames == 102
    assert transport.pull(1) is None
    with pytest.raises(SequenceError, match='end'):
        transport.play()


def test_pause_seek_stop_and_emitted_clock():
    prepared, _, _ = setup()
    t = PreviewTransport(prepared)
    t.play()
    p = t.pull(3)
    assert p.after.cursor == 3
    t.pause()
    assert t.pull(5) is None
    t.seek(4000)
    t.play()
    p = t.pull(3)
    assert p.segments[0].stream_start == 3
    assert p.segments[0].project_start == 4000
    np.testing.assert_array_equal(p.audio.samples, prepared.render(FrameRegion(4000, 4003)).audio.samples)
    assert t.stop().cursor == 0
    assert t.snapshot.emitted_frames == 6
    assert t.snapshot.epoch == 2
    assert t.snapshot.state == 'paused'


def test_loop_segments_and_exact_samples():
    prepared, _, _ = setup(stems=True)
    t = PreviewTransport(prepared)
    t.set_loop(FrameRegion(3999, 4003), reposition=True)
    t.play()
    p = t.pull(10)
    assert [(s.project_start,s.project_stop,s.loop_iteration) for s in p.segments] == [(3999,4003,0),(3999,4003,1),(3999,4001,2)]
    assert [(s.stream_start,s.stream_stop) for s in p.segments] == [(0,4),(4,8),(8,10)]
    expected = prepared.render(FrameRegion(3999,4003)).audio.samples
    np.testing.assert_array_equal(p.audio.samples, np.tile(expected, (1,3))[:,:10])
    assert p.after.cursor == 4001 and p.after.loop_wraps == 2
    assert p.as_dict()['loop_crossfade_applied'] is False
    t.set_loop(None)
    assert t.pull(3).segments[0].project_start == 4001


def test_loop_validation_does_not_change_state():
    prepared, _, _ = setup()
    t = PreviewTransport(prepared)
    original = t.snapshot
    with pytest.raises(SequenceError):
        t.set_loop(FrameRegion(10,20))
    assert t.snapshot == original
    t.set_loop(FrameRegion(0,1))
    t.play()
    original = t.snapshot
    with pytest.raises(AudioLimitError, match='segments'):
        t.pull(129)
    assert t.snapshot == original
    with pytest.raises(SequenceError):
        t.seek(1)
    assert t.snapshot == original
    assert t.pull(128).after.loop_wraps == 128


def test_render_failure_leaves_cursor_and_epoch(monkeypatch):
    prepared, _, _ = setup()
    t = PreviewTransport(prepared)
    t.play()
    before = t.snapshot
    def fail(*args, **kwargs):
        raise AudioLimitError('test render failure')
    monkeypatch.setattr(type(prepared), 'render', fail)
    with pytest.raises(AudioLimitError):
        t.pull(5)
    assert t.snapshot == before


def test_script_roundtrip_and_receipts():
    prepared, options, bundle = setup()
    operations = (Op('pull',frames=2), Op('play'), Op('pull',frames=3), Op('pause'),
                  Op('pull',frames=2), Op('loop',region=FrameRegion(4000,4003),reposition=True),
                  Op('play'), Op('pull',frames=7), Op('clear-loop'), Op('stop'))
    script = TransportScript(bundle.archive_sha256, operations)
    assert parse_transport_script(encode_transport_script(script)) == script
    result = run_transport_script(bundle, options, script)
    expected = np.concatenate((prepared.render(FrameRegion(0,3)).audio.samples,
                               np.tile(prepared.render(FrameRegion(4000,4003)).audio.samples,(1,3))[:,:7]),axis=1)
    np.testing.assert_array_equal(result.audio.samples,expected)
    assert result.final_state.emitted_frames == 10
    assert result.receipts[0].packet is None
    assert result.receipts[4].packet is None
    assert result.as_dict() == run_transport_script(bundle,options,script).as_dict()


@pytest.mark.parametrize('operation', [dict(op='play',frame=1),dict(op='seek',frame=True),dict(op='loop',region={'start':2,'stop':1}),dict(op='pull',frames=0),dict(op='bad'),dict(op='loop',region={'start':1,'stop':2},reposition=1)])
def test_strict_script_operations(operation):
    with pytest.raises(SequenceError):
        parse_transport_script(json.dumps({'format':'sonumio-transport-script-v1','bundle_sha256':'0'*64,'operations':[operation]}).encode())


def test_digest_and_aggregate_budget_checks():
    _, options, bundle = setup(stems=True)
    with pytest.raises(AudioIntegrityError):
        run_transport_script(bundle,options,TransportScript('0'*64,(Op('play'),)))
    script=TransportScript(bundle.archive_sha256,(Op('play'),)+tuple(Op('pull',frames=65536) for _ in range(11)))
    with pytest.raises(AudioLimitError,match='aggregate'):
        run_transport_script(bundle,options,script)


def test_invalid_sequence_reports_operation_index():
    _, options, bundle = setup()
    script=TransportScript(bundle.archive_sha256,(Op('seek',frame=8000),Op('play')))
    with pytest.raises(SequenceError,match='operation 1'):
        run_transport_script(bundle,options,script)


def test_empty_script_output_is_explicit():
    _, options, bundle = setup()
    result=run_transport_script(bundle,options,TransportScript(bundle.archive_sha256,(Op('pause'),Op('pull',frames=10))))
    assert result.audio is None and result.as_dict()['pcm_sha256'] is None
