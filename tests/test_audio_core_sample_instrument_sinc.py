"""Independent scalar and signal-domain tests of bounded sinc playback."""
from dataclasses import replace
import math

import numpy as np
import pytest

from sonumio.audio_core.errors import AudioLimitError
from sonumio.audio_core.sample_instrument_model import InstrumentNote, InstrumentProgram, InstrumentZone, PerformanceLane, PerformancePoint, SampleLoop
from sonumio.audio_core.sample_instrument_render import PreparedInstrument
from sonumio.audio_core.sample_instrument_sinc import sinc_geometry, sinc_sample
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_preview import FrameRegion
from test_audio_core_sample_instrument import audio, fixture, prepared


def path_value(values, zone, i):
    """Scalar oracle for the declared playback path, including extension."""
    i=max(0,i);v=values[zone.start:zone.stop];loop=zone.loop
    if loop is None:
        index=min(i,len(v)-1)
        return float(v[len(v)-1-index if zone.reverse else index])
    a,b=loop.start-zone.start,loop.stop-zone.start
    if loop.mode=="pingpong":
        if i>=a:
            period=2*(b-a-1);phase=(i-a)%period
            i=a+min(phase,period-phase)
        return float(v[i])
    f=loop.crossfade
    if i>=b: i=a+f+(i-b)%(b-a-f)
    if f and i>=b-f:
        offset=i-(b-f);alpha=offset/f
        return float(v[i])*(1-alpha)+float(v[a+offset])*alpha
    return float(v[i])


def scalar_sinc(values,zone,distance,ratio):
    radius=math.ceil((16 if zone.interpolation=="sinc16" else 32)*max(1,ratio))
    cutoff=.94/ratio if ratio>1 else 1.
    base=math.floor(distance);fraction=distance-base
    if fraction==0 and cutoff==1: return path_value(values,zone,base)
    weights=[];products=[]
    for off in range(-radius+1,radius+1):
        delta=fraction-off
        window=.5+.5*math.cos(math.pi*delta/radius) if abs(delta)<radius else 0.
        x=math.pi*cutoff*delta
        weight=cutoff*(math.sin(x)/x if x else 1.)*window
        weights.append(weight);products.append(weight*path_value(values,zone,base+off))
    return math.fsum(products)/math.fsum(weights)


@pytest.mark.parametrize("mode",["sinc16","sinc32"])
@pytest.mark.parametrize("ratio",[.61,1.,1.5,3.7,8.])
@pytest.mark.parametrize("loop",[None,SampleLoop(5,19),SampleLoop(5,19,"pingpong"),SampleLoop(5,19,crossfade=4)])
def test_sinc_matches_independent_scalar_oracle(mode,ratio,loop):
    values=np.random.default_rng(7).uniform(-.8,.8,24).astype(np.float32)
    source=audio(values);zone=InstrumentZone("z","src",2,23,loop=loop,interpolation=mode)
    distances=np.array([0.,.25,1.,3.8,12.5,22.2,39.,150.35])
    expected=np.array([scalar_sinc(values,zone,d,ratio) for d in distances])
    actual=sinc_sample(source,zone,distances,ratio)[0]
    np.testing.assert_allclose(actual,expected,rtol=1e-12,atol=1e-12)


def test_reverse_sinc_and_edge_extension_against_scalar_oracle():
    values=np.arange(16,dtype=np.float32)/16
    z=InstrumentZone("z","src",3,12,reverse=True,interpolation="sinc32")
    distances=np.linspace(0,9,25)
    expected=[scalar_sinc(values,z,d,1.7) for d in distances]
    np.testing.assert_allclose(sinc_sample(audio(values),z,distances,1.7)[0],expected,atol=1e-13)


@pytest.mark.parametrize("mode",["sinc16","sinc32"])
@pytest.mark.parametrize("ratio",[.5,1,2,8])
def test_constant_input_dc_is_preserved(mode,ratio):
    source=audio(np.full(40,.375));zone=InstrumentZone("z","src",5,31,loop=SampleLoop(7,22,crossfade=4),interpolation=mode)
    actual=sinc_sample(source,zone,np.linspace(0,100,501),ratio)
    np.testing.assert_allclose(actual,.375,atol=1e-14,rtol=0)


def test_integer_cardinality_and_trim_stability():
    values=np.random.default_rng(0).uniform(-.9,.9,80).astype(np.float32)
    zone=InstrumentZone("z","src",17,52,interpolation="sinc32")
    source=audio(values)
    np.testing.assert_array_equal(sinc_sample(source,zone,np.arange(35,dtype=np.float64),1)[0],values[17:52])
    z=replace(zone,start=0,stop=35)
    d=np.linspace(0,34,51)
    np.testing.assert_array_equal(sinc_sample(source,zone,d,1.7),sinc_sample(source.sliced(17,52),z,d,1.7))


@pytest.mark.parametrize("mode",["sinc16","sinc32"])
def test_downsampling_suppresses_above_new_nyquist_energy(mode):
    # Source tone at 0.4 cycles/sample aliases strongly under 2x linear
    # playback. Measure only the interior to exclude held-edge transients.
    n=np.arange(2048);values=np.sin(2*np.pi*.4*n).astype(np.float32)
    notes=(InstrumentNote("note","main",0,1024,72,127),)
    z=InstrumentZone("a","src",0,2048,interpolation=mode)
    filtered=prepared(values=values,zones=(z,),notes=notes,length=1024).render().audio.samples[0,100:900]
    unfiltered=prepared(values=values,zones=(replace(z,interpolation="linear"),),notes=notes,length=1024).render().audio.samples[0,100:900]
    ratio=np.sqrt(np.mean(filtered.astype(np.float64)**2))/np.sqrt(np.mean(unfiltered.astype(np.float64)**2))
    assert ratio<.01  # >40 dB amplitude suppression for this test tone


def test_downsampling_retains_low_frequency_passband():
    n=np.arange(2048);values=np.sin(2*np.pi*.04*n).astype(np.float32)
    z=InstrumentZone("a","src",0,2048,interpolation="sinc32")
    note=InstrumentNote("note","main",0,1024,72,127)
    result=prepared(values=values,zones=(z,),notes=(note,),length=1024).render().audio.samples[0,100:900]
    np.testing.assert_allclose(result,values[::2][100:900],atol=1e-4,rtol=1e-4)


@pytest.mark.parametrize("block",[1,3,17,127,128,129,256])
def test_sinc_regions_and_blocks_with_bend_are_sample_exact(block):
    values=np.random.default_rng(4).uniform(-.7,.7,60).astype(np.float32)
    z=InstrumentZone("a","src",0,60,loop=SampleLoop(9,54,crossfade=6),interpolation="sinc16")
    program=InstrumentProgram("patch",(z,),velocity_exponent=0,bend_range_cents=1200)
    note=InstrumentNote("note","main",0,257,67,127)
    lane=PerformanceLane("main","bend",(PerformancePoint(23,.5),PerformancePoint(151,-.5)))
    p=prepared(values=values,program=program,notes=(note,),controls=(lane,),channels=2,length=300)
    ref=p.render(block_frames=300).audio.samples
    result=p.render(block_frames=block).audio.samples
    np.testing.assert_array_equal(ref,result)
    np.testing.assert_array_equal(p.render(FrameRegion(33,271),block_frames=block).audio.samples,ref[:,33:271])
    assert p.compiled.sinc_tap_products>0


def test_sinc_ratio_and_total_work_rejected_in_preflight():
    zone=InstrumentZone("a","src",0,16,interpolation="sinc16")
    note=InstrumentNote("note","main",0,8,108,127)
    with pytest.raises(SequenceError,match="sinc pitch ratio"):
        prepared(zones=(zone,),notes=(note,))
    zone=InstrumentZone("a","src",0,16,loop=SampleLoop(0,16),interpolation="sinc32")
    note=InstrumentNote("note","main",0,300000,96,127)
    with pytest.raises(AudioLimitError,match="sinc work"):
        prepared(zones=(zone,),notes=(note,),length=300000)


@pytest.mark.parametrize("ratio",[0,9,float("nan"),float("inf"),True])
def test_invalid_sinc_geometries(ratio):
    with pytest.raises(SequenceError): sinc_geometry("sinc16",ratio)
