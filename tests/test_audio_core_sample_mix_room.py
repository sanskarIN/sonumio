from dataclasses import replace
import json

import numpy as np
import pytest

from sonumio.audio_core.errors import AudioLimitError
from sonumio.audio_core.sample_mix_effects import InsertProcessor, insert_cost
from sonumio.audio_core.sample_mix_graph import estimate_mix
from sonumio.audio_core.sample_mix_io import parse_insert, insert_object, parse_recipe
from sonumio.audio_core.sample_mix_render import PreparedMix
from sonumio.audio_core.sample_mix_response import insert_response, ResponsePlan, analyze_graph_response
from sonumio.audio_core.sample_mix_room import RoomInsert
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_preview import FrameRegion
from test_audio_core_sample_mix_archive import fixture


@pytest.mark.parametrize('channels',[1,2])
@pytest.mark.parametrize('feedback,damping',[(0,0),(.6,.3),(.9,.98)])
def test_network_against_independent_unbounded_matrix_oracle(channels,feedback,damping):
    offset=1 if channels==2 else 0
    insert=RoomInsert((1,3,7,11),feedback,damping,.4,.7,offset,1.5 if channels==2 else 1)
    n=233; x=np.random.default_rng(2).normal(0,.3,(channels,n)); expected=np.zeros_like(x)
    h=np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]])/2
    states=np.zeros((channels,4,n)); filtered=np.zeros((channels,4))
    for frame in range(n):
        wet=np.zeros(channels)
        for ch in range(channels):
            delays=[d+ch*(i+1)*offset for i,d in enumerate(insert.delays)]
            delayed=np.array([states[ch,i,frame-d] if frame>=d else 0. for i,d in enumerate(delays)])
            filtered[ch]=damping*filtered[ch]+(1-damping)*delayed
            states[ch,:,frame]=x[ch,frame]/2+feedback*h@filtered[ch]
            wet[ch]=delayed.sum()/2
        if channels==2:
            wet=np.array([[1.25,-.25],[-.25,1.25]])@wet
        expected[:,frame]=.4*x[:,frame]+.7*wet
    actual=InsertProcessor(insert,channels,8000).process(x,0)
    np.testing.assert_allclose(actual,expected,rtol=2e-13,atol=3e-15)
    processor=InsertProcessor(insert,channels,8000)
    parts=[0,1,2,7,11,13,83,90,232,233]
    stitched=np.concatenate([processor.process(x[:,a:b],a) for a,b in zip(parts,parts[1:])],axis=1)
    np.testing.assert_array_equal(stitched,actual)
    assert parse_insert(json.loads(json.dumps(insert_object(insert))))==insert


def test_no_feedback_exact_four_reflections():
    i=RoomInsert((2,4,7,9),0,0,0,1); x=np.zeros((1,13)); x[0,0]=1
    y=InsertProcessor(i,1,8000).process(x,0)[0]
    expected=np.zeros(13); expected[[2,4,7,9]]=.25
    np.testing.assert_array_equal(y,expected)


@pytest.mark.parametrize('effect',[RoomInsert((2,3,5,7),.3,.2,.4,.8),RoomInsert((1,3,4,6),.45,.5,.2,.8,1,0.),
    RoomInsert((1,3,4,6),.4,.2,.6,.9,2,1.7),RoomInsert((1,3,4,6),.6,.4,.7,0,1)])
def test_closed_form_matches_impulse_fft(effect):
    n=1024; freqs=np.fft.rfftfreq(n,1/8000)
    h=insert_response(effect,freqs,2,8000)
    for ch in range(2):
        x=np.zeros((2,n)); x[ch,0]=1
        actual=InsertProcessor(effect,2,8000).process(x,0)
        np.testing.assert_allclose(np.fft.rfft(actual,axis=1).T,h[:,:,ch],rtol=2e-10,atol=2e-10)


def test_tail_decay_and_milliseconds_factory():
    effect=RoomInsert.from_milliseconds(8000,(1.25,2.5,3.75,5),stereo_offset_ms=.125,feedback=.7)
    assert effect.delays==(10,20,30,40) and effect.line_lengths(1)==(11,22,33,44)
    with pytest.raises(SequenceError): RoomInsert.from_milliseconds(8000,(.001,.01,.02,.03))
    x=np.zeros((2,8000)); x[:,0]=1
    y=InsertProcessor(effect,2,8000).process(x,0)
    assert np.max(np.abs(y[:,-1000:]))<1e-12
    assert np.max(np.abs(y[:,1:1000]))>0
    assert insert_cost(effect,2)[0]==8*(sum(effect.line_lengths(0))+sum(effect.line_lengths(1))+8)


@pytest.mark.parametrize('factory',[lambda:RoomInsert((1,2,3)),lambda:RoomInsert((1,2,2,3)),lambda:RoomInsert((0,2,3,4)),lambda:RoomInsert((1,2,3,96000),stereo_offset_frames=1),lambda:RoomInsert((1,2,3,4),feedback=1),lambda:RoomInsert((1,2,3,4),damping=1),lambda:RoomInsert((1,2,3,4),wet_width=3)])
def test_invalid_room(factory):
    with pytest.raises(SequenceError): factory()


def test_mono_rejects_stereo_options():
    for effect in (RoomInsert((1,2,3,4),stereo_offset_frames=1),RoomInsert((1,2,3,4),wet_width=0)):
        with pytest.raises(SequenceError): InsertProcessor(effect,1,8000)


def test_graph_render_tail_and_budget(monkeypatch):
    import sonumio.audio_core.sample_mix_graph as graph_module
    import sonumio.audio_core.sample_mix_response as response_module
    b,r=fixture(); a,other,m=r.graph.nodes
    room=RoomInsert((1,3,5,7),.4,.3,.5,.8)
    r=replace(r,graph=replace(r.graph,nodes=(replace(a,inserts=(room,)),other,m)))
    assert parse_recipe(r.encode())==r
    whole=PreparedMix(b.project,b.sources,r.graph,r.options).render()
    cropped=PreparedMix(b.project,b.sources,r.graph,replace(r.options,region=FrameRegion(7,13),block_frames=1)).render()
    np.testing.assert_array_equal(cropped.audio.samples,whole.audio.samples[:,7:])
    assert np.count_nonzero(whole.audio.samples[:,3:])>0
    monkeypatch.setattr(graph_module,'MAX_GRAPH_STATE_BYTES',1)
    with pytest.raises(AudioLimitError): estimate_mix(r.graph,1,8000,13,5)
    monkeypatch.setattr(response_module,'MAX_RESPONSE_WORK',100)
    with pytest.raises(AudioLimitError): analyze_graph_response(r.graph,ResponsePlan((0.,100.)),1,8000)
