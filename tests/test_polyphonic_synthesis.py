import io
import json
import math
import wave
from dataclasses import asdict

import numpy as np
import pytest

from sonumio.audio_core.polyphonic_synthesis import (
    Envelope, Note, Settings, Timbre, PolyphonicRenderer, SynthesisError,
    envelope_values, held_envelope, note_frequency, seconds_to_frames, _compile,
)
from sonumio.audio_core.polyphonic_synthesis_io import parse_plan, render_wav, FORMAT


def render(notes, settings=Settings(), block=4096, **kw):
    r=PolyphonicRenderer(notes,settings,**kw)
    parts=list(r.blocks(block))
    return np.concatenate(parts) if parts else np.zeros((0,settings.channels)),r


def flat(amplitudes=(1.,)):
    return Timbre(amplitudes,0.,0.,0.,Envelope(0.,0.,1.,0.))


def pitch(signal,rate):
    window=np.hanning(len(signal)); bins=np.abs(np.fft.rfft(signal*window))
    k=int(np.argmax(bins[1:])+1); a,b,c=np.log(np.maximum(bins[k-1:k+2],1e-300))
    return (k+.5*(a-c)/(a-2*b+c))*rate/len(signal)


@pytest.mark.parametrize('rate',[24000,44100,48000,96000])
@pytest.mark.parametrize('key',[24,48,69,96,119])
def test_pitch(rate,key):
    y,_=render([Note('a',0,rate,key,127,'sine')],Settings(rate,1,1),timbres={'sine':flat()})
    actual=pitch(y[:,0],rate)
    assert abs(1200*math.log2(actual/note_frequency(key)))<=1


@pytest.mark.parametrize('rate',[44100,48000,96000])
def test_harmonic_distribution_and_high_note(rate):
    # A9 = 7040 Hz; one-second coherent capture. Several partials are removed.
    n=Note('a',0,rate,117,127,'sine')
    settings=Settings(rate,1,1)
    timbre=flat((1.,.7,.5,.4,.3,.2,.1,.1))
    y,_=render([n],settings,timbres={'sine':timbre})
    voice=_compile(n,0,settings,timbre)
    assert all(k*voice.frequency<.45*rate for k,_,_ in voice.partials)
    bins=np.abs(np.fft.rfft(y[:,0]*np.hanning(rate)))
    mask=np.ones(bins.shape,dtype=bool)
    for k,a,_ in voice.partials:
        bin_id=round(k*voice.frequency)
        mask[max(0,bin_id-4):bin_id+5]=False
        assert bins[bin_id]*4/(rate-1)==pytest.approx(abs(a)*.45,rel=1e-6)
    assert 10*np.log10(np.sum(bins[mask]**2)/np.sum(bins**2)) < -80
    assert abs(y.mean())<1e-5


def test_modulation_against_analytic_phase_and_spectrum():
    rate=48000; n=Note('v',0,rate,105,127,'sine',vibrato_depth=.01,vibrato_hz=5)
    settings=Settings(rate,1,1,seed=29); timbre=flat((1.,.5,.3,.2))
    y,_=render([n],settings,timbres={'sine':timbre}); v=_compile(n,0,settings,timbre)
    t=np.arange(rate*4)/(rate*4); w=2*np.pi*n.vibrato_hz
    cycles=v.frequency*(t+n.vibrato_depth/w*(math.cos(v.phase)-np.cos(w*t+v.phase)))
    ref=sum(a*np.sin(2*np.pi*k*cycles) for k,a,_ in v.partials)[::4]*.45
    assert np.sqrt(np.mean((ref-y[:,0])**2))/np.sqrt(np.mean(ref**2))<1e-8
    bins=np.abs(np.fft.rfft(y[:,0]*np.hanning(rate))); mask=np.ones(bins.shape,dtype=bool)
    for k,_,_ in v.partials:
        center=round(k*v.frequency); half=64*n.vibrato_hz
        mask[max(0,center-int(half)):center+int(half)+1]=False
    assert 10*np.log10(np.sum(bins[mask]**2)/np.sum(bins**2))<-65


def test_envelope_endpoints():
    a=np.arange(15); env=envelope_values(a,9,4,4,.5,4)
    assert env[0]==0 and env[4]==1 and env[8]==env[9]==.5 and env[13]==0
    assert np.all(np.diff(env[:5])>=0) and np.all(np.diff(env[4:9])<=0)
    assert env[11]==.25
    assert np.array_equal(envelope_values(np.arange(4),2,0,0,.6,0),[.6,.6,0,0])
    assert envelope_values(np.array([2]),2,4,4,.5,4)[0]==held_envelope(2,4,4,.5)


@pytest.mark.parametrize('block',[1,7,63,256,4096])
def test_partition_and_stealing(block):
    notes=[Note('a',0,300,60,90,'keys',-.5),Note('b',100,400,60,100,'pad',.5),
           Note('c',350,450,72,127,'pluck'),Note('d',350,480,65,127,'sine'),
           Note('e',350,490,67,127,'keys')]
    bank={name:Timbre((1.,.3),.2,1.,.3,Envelope(.001,.002,.7,.005)) for name in ('keys','pad','pluck','sine')}
    s=Settings(24000,2,2,seed=1)
    expected,r=render(notes,s,block=4096,timbres=bank)
    actual,q=render(notes,s,block=block,timbres=bank)
    assert np.max(np.abs(actual-expected))<=2e-14
    assert r.stats.stolen==q.stats.stolen==2 and q.stats.dropped==1
    assert q.stats.peak_active==2 and q.stats.peak_tails==2
    assert len(actual)==490+120
    assert q.stats.clipping==0


def test_steal_prefers_releasing_voice_and_fade():
    notes=[Note('held',0,900,60,127,'sine'),Note('rel',10,300,64,127,'sine'),Note('new',400,800,67,127,'sine')]
    r=PolyphonicRenderer(notes,Settings(24000,1,2))
    r.render_block(401)
    assert [v.note.identity for v in r._tails]==['rel']
    assert r._tails[0].stolen_at==400
    # Isolate victim at fade start: no step relative to its un-stolen value.
    v=r._tails[0]; clock=np.array([400.]); faded=v.values(clock)
    v.stolen_at=v.stolen_end=None
    assert np.array_equal(faded,v.values(clock))


def test_stereo_pan_and_silence():
    s=Settings(48000,2,1); n=Note('a',10,1000,69,127,'sine',-1)
    y,r=render([n],s)
    assert np.all(y[:10]==0) and np.all(y[:,1]==0)
    assert np.max(np.abs(y))<=s.master_gain and r.stats.clipping==0
    silence,_=render([],s,duration_frames=100)
    assert silence.shape==(100,2) and not silence.any()


def test_seed_and_highest_polyphony():
    notes=[Note(str(i),0,3000,40+i%30,127,'pad',vibrato_depth=.02) for i in range(64)]
    s=Settings(48000,2,64,seed=4)
    a,r=render(notes,s); b,_=render(notes,s); c,_=render(notes,Settings(48000,2,64,seed=5))
    assert np.array_equal(a,b) and not np.array_equal(a,c)
    assert np.isfinite(a).all() and r.stats.peak_active==64 and not r.stats.clipping


@pytest.mark.parametrize('make',[lambda:Note('x',0,0,60),lambda:Note('x',0,10,128),lambda:Note('x',0,10,60,pan=float('nan')),
    lambda:Note('x',0,10,60,vibrato_depth=.5),lambda:Settings(polyphony=65),lambda:Settings(sample_rate=123),
    lambda:Envelope(release=-1),lambda:Timbre((0.,),0.,0.,0.,Envelope()),lambda:Settings(channels=True),
    lambda:PolyphonicRenderer([Note('x',0,10,60)]*2),lambda:PolyphonicRenderer([Note('x',0,10,60)],duration_frames=10),
    lambda:PolyphonicRenderer([Note('x',0,10,127,bend_cents=200)],Settings(24000))])
def test_invalid_contracts(make):
    with pytest.raises(SynthesisError): make()


@pytest.mark.parametrize('data',[b'{',b'{"format":"x","format":"y"}',b'{"format":"sonumio-polyphonic-score-v1","notes":[],"settings":{"master_gain":NaN}}',
    b'{"format":"sonumio-polyphonic-score-v1","notes":[],"duration_frames":null}',b'[]',b'\xff'])
def test_bad_json(data):
    with pytest.raises(SynthesisError): parse_plan(data)


def test_wav_readback_and_block_identity():
    plan={'format':FORMAT,'settings':asdict(Settings(48000,2,1)),'notes':[asdict(Note('x',0,1500,69,127,'sine'))]}
    raw=json.dumps(plan).encode(); a,report=render_wav(parse_plan(raw),127); b,_=render_wav(parse_plan(raw),4096)
    assert a==b and report['clipping']==0 and report['model_inference'] is False
    with wave.open(io.BytesIO(a),'rb') as f:
        assert (f.getnchannels(),f.getsampwidth(),f.getframerate(),f.getnframes())==(2,3,48000,6300)
        assert len(f.readframes(6300))==6300*6
    with pytest.raises(SynthesisError): render_wav(parse_plan(b'{"format":"sonumio-polyphonic-score-v1","notes":[]}'))


def test_rounding():
    assert seconds_to_frames(.5/48000,48000)==1
    assert seconds_to_frames(1.49/48000,48000)==1


def test_high_fm_against_oversampled_lowpass():
    # Coherent high-note FM: ideal lowpass of 4x-rate analytic reference.
    rate=48000; n=Note('high',0,rate,117,127,'sine',vibrato_depth=.04,vibrato_hz=12)
    timbre=flat((1.,.8,.7,.6,.5,.4,.3,.2)); settings=Settings(rate,1,1,seed=13)
    y,_=render([n],settings,timbres={'sine':timbre}); v=_compile(n,0,settings,timbre)
    t=np.arange(rate*4)/(rate*4); w=2*np.pi*n.vibrato_hz
    cycles=v.frequency*(t+n.vibrato_depth/w*(math.cos(v.phase)-np.cos(w*t+v.phase)))
    ref=sum(a*np.sin(2*np.pi*k*cycles) for k,a,_ in v.partials)*.45
    spectrum=np.fft.rfft(ref); spectrum[rate//2:]=0
    lowpass=np.fft.irfft(spectrum,n=rate*4)[::4]
    assert np.linalg.norm(y[:,0]-lowpass)/np.linalg.norm(lowpass)<1e-8


def test_max_harmonic_recurrence_accuracy():
    rate=96000; note=Note('many',0,rate,48,127,'sine')
    timbre=flat(tuple((-1.)**k/(k+1) for k in range(32)))
    s=Settings(rate,1,1); y,_=render([note],s,timbres={'sine':timbre}); v=_compile(note,0,s,timbre)
    phase=2*np.pi*np.remainder(v.frequency*np.arange(rate)/rate,1.)
    expected=sum(a*np.sin(k*phase) for k,a,_ in v.partials)*.45
    assert np.max(np.abs(y[:,0]-expected))<2e-12


def test_resource_budgets():
    with pytest.raises(SynthesisError,match='work'):
        PolyphonicRenderer([Note(str(i),0,48000*90,60,127,'pluck') for i in range(64)],Settings(48000))
    with pytest.raises(SynthesisError,match='duration'):
        PolyphonicRenderer([Note('x',0,48000*120,60)],Settings(48000))
    with pytest.raises(SynthesisError,match='byte budget'):
        parse_plan(b' '* (1024*1024+1))


def test_existing_cli_and_audio_buffer_when_checkout_present(tmp_path, capsys):
    import importlib.util
    if importlib.util.find_spec('sonumio.audio_core.sample_instrument_cli') is None:
        pytest.skip('full Sonumio checkout is absent; run in actual repository')
    from sonumio.audio_core.sample_instrument_cli import main
    from sonumio.audio_core.polyphonic_synthesis_io import render_audio_buffer
    plan=tmp_path/'score.json'; output=tmp_path/'result.wav'
    plan.write_text(json.dumps({'format':FORMAT,'settings':{'polyphony':1},'notes':[{'identity':'a','start':0,'stop':100,'key':69}]}))
    expected,report=render_wav(parse_plan(plan.read_bytes()))
    assert main(['synthesize',str(plan),'--output',str(output),'--expected-output-sha256',report['sha256']])==0
    assert output.read_bytes()==expected
    assert main(['synthesize',str(plan),'--output',str(output)])==2
    assert main(['synthesize',str(plan),'--output',str(output),'--overwrite','--expected-output-sha256','0'*64])==2
    assert output.read_bytes()==expected
    audio=render_audio_buffer(parse_plan(plan.read_bytes()))
    assert audio.samples.shape==(2,report['frames']) and not audio.samples.flags.writeable
    assert json.loads(capsys.readouterr().out)['model_inference'] is False


@pytest.mark.parametrize(('channels', 'frames'), [(1, 1), (1, 2), (2, 1)])
def test_pcm24_riff_chunk_word_alignment(channels, frames):
    renderer = PolyphonicRenderer([], Settings(channels=channels), duration_frames=frames)
    payload, report = render_wav(renderer, block_frames=1)
    pcm_size = channels * frames * 3
    assert report['frames'] == frames
    assert int.from_bytes(payload[4:8], 'little') == len(payload) - 8
    assert int.from_bytes(payload[40:44], 'little') == pcm_size
    assert len(payload) == 44 + pcm_size + (pcm_size & 1)
    assert payload[44:] == bytes(pcm_size + (pcm_size & 1))
