from dataclasses import replace
import json

import numpy as np
import pytest

from sonumio.audio_core.contracts import make_buffer
from sonumio.audio_core.errors import AudioContractError, AudioIntegrityError, AudioLimitError
from sonumio.audio_core.sample_mix_render import PreparedMix
from sonumio.audio_core.sample_mix_spectrum import SpectrumAccumulator, SpectrumPlan, inspect_mix_spectra
from sonumio.audio_core.sample_project_cli import main
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_bundle import create_bundle
from sonumio.audio_core.sample_sequence_preview import FrameRegion
from test_audio_core_sample_mix_archive import fixture


def measure(x,plan,chunk=37,rate=8000):
    x=np.atleast_2d(np.asarray(x,dtype=np.float32)); meter=SpectrumAccumulator(rate,x.shape[0],plan)
    for start in range(0,x.shape[1],chunk):
        meter.push(plan.region.start+start,make_buffer(x[:,start:start+chunk],rate))
    return meter.finish()


@pytest.mark.parametrize('window',['rectangular','hann'])
@pytest.mark.parametrize('hop',[17,128,256])
@pytest.mark.parametrize('length',[25,256,300,765,1024])
def test_partition_independence_and_numpy_oracle(window,hop,length):
    rng=np.random.default_rng(9); x=rng.uniform(-.8,.8,(2,length)).astype(np.float32)
    plan=SpectrumPlan(FrameRegion(11,11+length),256,hop,window,True,(0,1000,2000,4000))
    result=measure(x,plan,1); assert result==measure(x,plan,173)==measure(x,plan,length)
    w=np.ones(256) if window=='rectangular' else .5-.5*np.cos(2*np.pi*np.arange(256)/256)
    factor=np.ones(129)*2/(256*np.dot(w,w)); factor[[0,-1]]*=.5
    powers=[]; cross=[]
    for i in range(plan.window_count):
        a=x[:,i*hop:i*hop+256].astype(np.float64)
        a=np.pad(a,((0,0),(0,256-a.shape[1])))
        f=np.fft.rfft(a*w,axis=1)
        powers.append(np.abs(f)**2*factor); cross.append(f[0]*f[1].conj()*factor)
    p=np.mean(powers,axis=0); c=np.mean(cross,axis=0)
    np.testing.assert_allclose([r.bin_powers for r in result.channels],p,rtol=1e-13,atol=1e-17)
    np.testing.assert_allclose(result.stereo.cross_real,c.real,rtol=1e-13,atol=1e-17)
    np.testing.assert_allclose(result.stereo.cross_imag,c.imag,rtol=1e-13,atol=1e-17)
    assert result.window_count==plan.window_count and result.padded_frames==plan.padded_frames
    for channel in result.channels:
        assert sum(b.power for b in channel.bands)==pytest.approx(channel.total_power)
        assert sum(b.bin_count for b in channel.bands)==129


def test_bin_centered_tone_parseval_and_stereo_phase():
    t=np.arange(256); x=.5*np.sin(2*np.pi*16*t/256)
    plan=SpectrumPlan(FrameRegion(0,256),256,256,'rectangular',False,(0,400,600,4000))
    report=measure([x,-x],plan)
    for channel in report.channels:
        assert channel.total_power==pytest.approx(.125)
        assert channel.peak_bin_hz==500 and channel.centroid_hz==pytest.approx(500)
        assert channel.rolloff_85_hz==500
        assert channel.bands[1].fraction==pytest.approx(1)
    assert report.stereo.mid_power==pytest.approx(0,abs=1e-16)
    assert report.stereo.side_power==pytest.approx(.125)
    assert report.stereo.coherence[16]==pytest.approx(1)
    assert report.stereo.cross_real[16]==pytest.approx(-.125)


def test_dc_and_nyquist_not_doubled():
    x=.2+.5*(-1.)**np.arange(128)
    r=measure(x,SpectrumPlan(FrameRegion(0,128),128,128,'rectangular'))
    c=r.channels[0]
    assert c.bin_powers[0]==pytest.approx(.04) and c.bin_powers[-1]==pytest.approx(.25)
    assert c.total_power==pytest.approx(.29)


def test_silence_and_drop_tail():
    plan=SpectrumPlan(FrameRegion(0,100),64,32,'hann',False)
    report=measure(np.zeros((2,100)),plan)
    assert report.window_count==2 and report.covered_frames==96
    assert report.padded_frames==0 and report.stereo.mid_power==0
    assert all(c.total_power==0 and c.centroid_hz is None and c.flatness is None for c in report.channels)
    assert all(x is None for x in report.stereo.coherence)
    stripped=report.as_dict(include_bins=False)
    assert 'bin_powers' not in stripped['channels'][0] and 'coherence' not in stripped['stereo']


@pytest.mark.parametrize('kwargs',[dict(fft_frames=48,hop_frames=16),dict(fft_frames=32,hop_frames=33),dict(window='hamming'),dict(pad_tail=1),dict(band_edges_hz=(10,)),dict(band_edges_hz=(20,10)),dict(fft_frames=1024,hop_frames=512,pad_tail=False)])
def test_invalid_plan(kwargs):
    with pytest.raises(SequenceError):
        SpectrumPlan(FrameRegion(0,100),**kwargs)


def test_stream_validation_and_budget(monkeypatch):
    p=SpectrumPlan(FrameRegion(10,74),64,32,band_edges_hz=(0,5000))
    with pytest.raises(SequenceError,match='Nyquist'):
        SpectrumAccumulator(8000,1,p)
    p=replace(p,band_edges_hz=())
    meter=SpectrumAccumulator(8000,1,p); a=make_buffer(np.zeros(64,dtype=np.float32),8000)
    with pytest.raises(AudioContractError): meter.push(11,a)
    with pytest.raises(AudioIntegrityError): meter.finish()
    meter.push(10,a); report=meter.finish(); assert meter.finish() is report
    with pytest.raises(AudioContractError): meter.push(74,a)
    import sonumio.audio_core.sample_mix_spectrum as module
    monkeypatch.setattr(module,'MAX_SPECTRAL_WORK',1)
    with pytest.raises(AudioLimitError): SpectrumAccumulator(8000,1,p)


def test_mix_spectrum_matches_direct_render():
    b,r=fixture(); plan=SpectrumPlan(r.options.region,32,16,'rectangular')
    report=inspect_mix_spectra(b,r,plan)
    render=PreparedMix(b.project,b.sources,r.graph,r.options).render()
    assert report.master==measure(render.audio.samples,plan)
    for (name,spec),(other,audio) in zip(report.nodes,render.nodes):
        assert name==other and spec==measure(audio.samples,plan)
    changed=replace(r,options=replace(r.options,block_frames=2))
    assert inspect_mix_spectra(b,changed,plan).master==report.master
    with pytest.raises(SequenceError,match='match'):
        inspect_mix_spectra(b,r,replace(plan,region=FrameRegion(0,12)))


def test_cli_spectrum(tmp_path,capsys):
    b,r=fixture(); source=tmp_path/'p.zip'; recipe=tmp_path/'r.json'
    source.write_bytes(create_bundle(b.project,b.sources)); recipe.write_bytes(r.encode())
    args=['mix-spectrum',str(source),str(recipe),'--fft-frames','32','--hop-frames','16','--band-edge','0','--band-edge','4000']
    assert main(args)==0
    result=json.loads(capsys.readouterr().out); assert result['master']['padded_frames']==19
    assert 'bin_powers' not in result['master']['channels'][0]
    assert main(args+['--include-bins'])==0
    assert len(json.loads(capsys.readouterr().out)['master']['channels'][0]['bin_powers'])==17
