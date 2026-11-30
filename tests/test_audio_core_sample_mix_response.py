from dataclasses import replace
import json

import numpy as np
import pytest

from sonumio.audio_core.errors import AudioLimitError
from sonumio.audio_core.sample_mix_biquad import BiquadInsert
from sonumio.audio_core.sample_mix_dynamics import NoiseGate, SoftSaturation, StereoWidth
from sonumio.audio_core.sample_mix_effects import ChannelMatrix, DelayInsert, FIRInsert, GainInsert, InsertProcessor, OnePoleFilter, PeakCompressor, StereoBalance
from sonumio.audio_core.sample_mix_graph import GraphProcessor, MixGraph, MixNode, MixEdge
from sonumio.audio_core.sample_mix_response import ResponsePlan, analyze_graph_response, frequency_grid, insert_response
from sonumio.audio_core.sample_project_cli import main
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_bundle import create_bundle
from sonumio.audio_core.sample_sequence_preview import GainCurve, GainPoint
from test_audio_core_sample_mix_archive import fixture


@pytest.mark.parametrize('insert',[GainInsert(.75),StereoBalance(-.4),ChannelMatrix(((.5,.25),(-.3,1))),StereoWidth(1.5),
    FIRInsert((.5,-.25,.125)),DelayInsert(5,.75,.2,.4),OnePoleFilter(700),OnePoleFilter(800,'highpass'),
    BiquadInsert('peaking',1000,gain_db=8),PeakCompressor(ratio=1,makeup=.5),NoiseGate(floor=1),SoftSaturation(mix=0)])
def test_insert_response_matches_impulse_fft(insert):
    rate=8000; frames=2048; freqs=np.fft.rfftfreq(frames,1/rate)
    actual=insert_response(insert,freqs,2,rate)
    for channel in range(2):
        source=np.zeros((2,frames)); source[channel,0]=1
        result=InsertProcessor(insert,2,rate).process(source,0)
        np.testing.assert_allclose(np.fft.rfft(result,axis=1).T,actual[:,:,channel],atol=1e-10,rtol=1e-10)


def test_parallel_paths_cancel_with_phase():
    graph=MixGraph((MixNode('t','input'),MixNode('invert',inserts=(ChannelMatrix(((-1.,),)),)),MixNode('master')),
                   (MixEdge('t','master'),MixEdge('t','invert'),MixEdge('invert','master')), 'master')
    report=analyze_graph_response(graph,ResponsePlan((0.,100.,2000.,4000.),('master','invert')),1,8000)
    assert report.transfers[0].values==(((0j,),),)*4
    assert report.transfers[1].values==(((-1+0j,),),)*4
    obj=report.as_dict()['transfers'][0]['values'][0][0][0]
    assert obj=={'real':0.,'imag':0.,'magnitude':0.,'magnitude_db':None,'phase_rad':None}
    json.dumps(report.as_dict(),allow_nan=False)


def test_complete_stereo_graph_impulse_response():
    g=MixGraph((MixNode('a','first',inserts=(BiquadInsert('lowpass',1500),),gain=.5),
                MixNode('b','second',inserts=(StereoWidth(.5),)),
                MixNode('fx',inserts=(DelayInsert(7,0,1,.25),)),
                MixNode('m',inserts=(ChannelMatrix(((1,.2),(.3,1))),),gain=.8)),
               (MixEdge('a','m'),MixEdge('b','m'),MixEdge('a','fx',.3,'pre'),MixEdge('fx','m')), 'm')
    n=1024; rate=8000; freqs=tuple(np.fft.rfftfreq(n,1/rate))
    report=analyze_graph_response(g,ResponsePlan(tuple(map(float,freqs)),('m','fx')),2,rate)
    for track in g.track_names:
        for ch in range(2):
            sources={t:np.zeros((2,n)) for t in g.track_names}; sources[track][ch,0]=1
            out=GraphProcessor(g,2,rate,n,retain_nodes=('fx',)).process(sources,0)
            for dest,buffer in [('m',out.samples),('fx',out.nodes['fx'])]:
                transfer=next(t for t in report.transfers if t.track==track and t.output==dest)
                np.testing.assert_allclose(np.fft.rfft(buffer,axis=1).T,np.array(transfer.values)[:,:,ch],atol=1e-10)


def test_static_curve_and_muted_node():
    curve=GainCurve((GainPoint(0,.5),GainPoint(8,.5)))
    g=MixGraph((MixNode('t','track',inserts=(GainInsert(.5,curve),),gain=.5,curve=curve),MixNode('m')),
               (MixEdge('t','m',tap='pre'),MixEdge('t','m',tap='post')), 'm')
    report=analyze_graph_response(g,ResponsePlan((0.,)),1,8000)
    assert report.transfers[0].values==(((.3125+0j,),),)
    muted=replace(g,nodes=(replace(g.nodes[0],mute=True),g.nodes[1]))
    assert analyze_graph_response(muted,ResponsePlan((0.,)),1,8000).transfers[0].values==(((0j,),),)


@pytest.mark.parametrize('insert',[PeakCompressor(),NoiseGate(),SoftSaturation(),GainInsert(curve=GainCurve((GainPoint(0,.5),GainPoint(10,1))))])
def test_nonlinear_or_timevarying_rejected(insert):
    g=MixGraph((MixNode('t','track',inserts=(insert,)),MixNode('m')),(MixEdge('t','m'),),'m')
    with pytest.raises(SequenceError,match='node t'):
        analyze_graph_response(g,ResponsePlan((0.,100.)),1,8000)


def test_grid_and_response_bounds(monkeypatch):
    import sonumio.audio_core.sample_mix_response as module
    assert frequency_grid(8000,5,minimum_hz=0,spacing='linear')==(0.,1000.,2000.,3000.,4000.)
    grid=frequency_grid(8000,3,minimum_hz=10,maximum_hz=1000)
    np.testing.assert_allclose(grid,[10,100,1000])
    g=MixGraph.direct(('a',))
    for vals in [(),(2.,1.),(1.,1.),(float('nan'),),(-1.,)]:
        with pytest.raises(SequenceError):
            ResponsePlan(vals)
    with pytest.raises(SequenceError):
        frequency_grid(8000,10,minimum_hz=0)
    with pytest.raises(SequenceError):
        analyze_graph_response(g,ResponsePlan((4001.,)),1,8000)
    with pytest.raises(SequenceError):
        analyze_graph_response(g,ResponsePlan((0.,),('missing',)),1,8000)
    for attr in ('MAX_RESPONSE_WORK','MAX_RESPONSE_VALUES'):
        with monkeypatch.context() as context:
            context.setattr(module,attr,1)
            with pytest.raises(AudioLimitError):
                analyze_graph_response(g,ResponsePlan((0.,100.)),1,8000)


def test_cli_response(tmp_path,capsys):
    bundle,recipe=fixture()
    source=tmp_path/'source.zip'; source.write_bytes(create_bundle(bundle.project,bundle.sources))
    plan=tmp_path/'recipe.json'; plan.write_bytes(recipe.encode())
    assert main(['mix-response',str(source),str(plan),'--points','3','--minimum-hz','0','--spacing','linear'])==0
    output=json.loads(capsys.readouterr().out)
    assert output['frequencies_hz']==[0.,2000.,4000.]
    assert len(output['transfers'])==2
    assert output['recipe_sha256']==recipe.sha256
