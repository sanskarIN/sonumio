from dataclasses import replace

import numpy as np
import pytest

from sonumio.audio_core.errors import AudioIntegrityError
from sonumio.audio_core.sample_instrument_assets import (deduplicate_instrument_assets, rename_instrument_asset,
    trim_unused_pcm)
from sonumio.audio_core.sample_instrument_authoring import (MultisamplePlan, SampleCapture, author_multisample,
    bind_authored_programs, coverage_matrices, inspect_program_coverage, inspect_zone_pitch_ranges, partition_anchors)
from sonumio.audio_core.sample_instrument_model import InstrumentBank, InstrumentNote, InstrumentProgram, InstrumentZone, SampleLoop, VoiceEnvelope
from sonumio.audio_core.sample_instrument_render import PreparedInstrument
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_project import SourceIdentity, pcm_bytes
from test_audio_core_sample_instrument import audio, fixture


@pytest.mark.parametrize("anchors,low,high",[((0,),0,127),((0,127),0,127),((20,30,50,60),10,80),((3,4,5),3,5),((1,10,126),1,127)])
def test_partition_against_exhaustive_nearest_anchor(anchors,low,high):
    spans=partition_anchors(anchors,low,high)
    actual={i:anchor for anchor,a,b in spans for i in range(a,b+1)}
    expected={i:min(anchors,key=lambda a:(abs(i-a),a)) for i in range(low,high+1)}
    assert actual==expected
    assert sum(b-a+1 for _,a,b in spans)==high-low+1


@pytest.mark.parametrize("anchors",[(),(2,1),(1,1),(-1,),[1],(True,)])
def test_invalid_partitions(anchors):
    with pytest.raises(SequenceError):
        partition_anchors(anchors,0,127)


def test_multisample_mapping_with_velocity_and_round_robin():
    captures=(SampleCapture("c","src",60,110,0,4),SampleCapture("b","src",60,20,4,8),
              SampleCapture("a","src",60,20,8,12),SampleCapture("d","src",72,90,12,16))
    program=author_multisample(MultisamplePlan("patch",captures,key_low=48,key_high=84))
    assert [z.name for z in program.zones]==["a","b","c","d"]
    a,b,c,d=program.zones
    assert (a.key_low,a.key_high,a.velocity_low,a.velocity_high)==(48,66,1,65)
    assert a.alternate_group==b.alternate_group=="rr-60-20"
    assert (c.velocity_low,c.velocity_high)==(66,127)
    assert (d.key_low,d.key_high,d.velocity_low,d.velocity_high)==(67,84,1,127)
    result=inspect_program_coverage(program,key_low=48,key_high=84,include_spans=True)
    assert result.gap_cells==0 and result.layered_cells==0
    assert result.alternate_cells==19*65
    assert result.max_matching_zones==2 and result.max_sounding_layers==1
    assert sum(s.velocity_high-s.velocity_low+1 for s in result.spans)==result.total_cells


def test_coverage_matrices_against_brute_force_for_overlapping_groups():
    rng=np.random.default_rng(42)
    zones=[]
    for i in range(30):
        a,b=sorted(rng.integers(0,128,2).tolist());c,d=sorted(rng.integers(1,128,2).tolist())
        zones.append(InstrumentZone(str(i),"src",0,1,key_low=a,key_high=b,velocity_low=c,velocity_high=d,
                                    alternate_group=None if i%3==0 else str(i%4)))
    p=InstrumentProgram("patch",tuple(zones));m,l=coverage_matrices(p)
    for key in range(128):
        for velocity in range(1,128):
            matches=[z for z in zones if z.matches(key,velocity)]
            layers=sum(z.alternate_group is None for z in matches)+len({z.alternate_group for z in matches if z.alternate_group is not None})
            assert m[key,velocity-1]==len(matches) and l[key,velocity-1]==layers


def test_coverage_gap_and_layer_summary():
    zones=(InstrumentZone("a","src",0,1,key_low=60,key_high=61,velocity_low=1,velocity_high=2),
           InstrumentZone("b","src",0,1,key_low=61,key_high=62,velocity_low=2,velocity_high=3))
    r=inspect_program_coverage(InstrumentProgram("patch",zones),key_low=60,key_high=62,velocity_low=1,velocity_high=3,include_spans=True)
    assert (r.total_cells,r.covered_cells,r.gap_cells,r.layered_cells)==(9,7,2,1)
    assert sum(x.velocity_high-x.velocity_low+1 for x in r.spans)==9


def test_bind_authored_programs_preserves_explicit_assets():
    p=author_multisample(MultisamplePlan("patch",(SampleCapture("a","src",60,100,0,8),)))
    source=audio(np.arange(8));result=bind_authored_programs((p,),{"src":source})
    assert result.bank.assets==(SourceIdentity.from_audio("src",source),)
    assert result.sources["src"] is source
    with pytest.raises(SequenceError):
        bind_authored_programs((p,),{"src":source,"unused":source})


def test_pitch_range_report_includes_source_clock_and_bend():
    zone=InstrumentZone("a","src",0,8,root_note=60,key_low=48,key_high=72,tuning_cents=0)
    bank,_,_,_=fixture(values=np.ones(8),program=InstrumentProgram("patch",(zone,),bend_range_cents=1200),source_rate=16000)
    report=inspect_zone_pitch_ranges(bank,"patch",8000)[0]
    assert report.lowest_ratio==.5 and report.highest_ratio==8
    assert not report.exceeds_compiler_limits and report.downsampling_filter_needed


@pytest.mark.parametrize("mode",["forward","pingpong",None])
@pytest.mark.parametrize("padding",[0,2,99])
def test_trim_preserves_fractional_pcm_and_loop_mapping(mode,padding):
    values=np.random.default_rng(1).uniform(-.5,.5,100).astype(np.float32)
    loop=None if mode is None else SampleLoop(30,45,mode,crossfade=3 if mode=="forward" else 0)
    zone=InstrumentZone("a","src",23,61,root_note=60,tuning_cents=17,loop=loop,envelope=VoiceEnvelope(3,2,5,.7,3))
    notes=(InstrumentNote("a","main",0,14,67,100),)
    b,s,src,o=fixture(values,zones=(zone,),notes=notes)
    expected=PreparedInstrument(b,s,src,o).render().audio.samples
    changed=trim_unused_pcm(b,src,retain_padding=padding)
    np.testing.assert_array_equal(PreparedInstrument(changed.bank,s,changed.sources,o).render().audio.samples,expected)
    if padding==99:
        assert changed.transforms==() and changed.bank==b
    else:
        t=changed.transforms[0];z=changed.bank.programs[0].zones[0]
        assert t.removed_leading==23-padding and t.removed_trailing==39-padding
        assert (z.start,z.stop)==(padding,38+padding)
        if loop is not None: assert z.loop.start==30-t.removed_leading
    assert src["src"].frames==100


def test_trim_accounts_for_all_programs_using_shared_asset():
    b,s,src,o=fixture(np.arange(100),zones=(InstrumentZone("a","src",20,30),))
    b=replace(b,programs=b.programs+(InstrumentProgram("other",(InstrumentZone("x","src",40,70),)),))
    result=trim_unused_pcm(b,src)
    assert result.sources["src"].frames==50
    assert result.bank.programs[1].zones[0].start==20
    assert result.bank.programs[1].zones[0].stop==50


def test_rename_asset_requires_expected_digest_and_preserves_sound():
    b,s,src,o=fixture();digest=b.assets[0].sha256
    with pytest.raises(AudioIntegrityError):
        rename_instrument_asset(b,src,"src","new",expected_sha256="0"*64)
    changed=rename_instrument_asset(b,src,"src","new",expected_sha256=digest)
    assert changed.bank.assets[0].sha256==digest and changed.bank.assets[0].name=="new"
    assert set(changed.sources)=={"new"}
    np.testing.assert_array_equal(PreparedInstrument(b,s,src,o).render().audio.samples,
                                  PreparedInstrument(changed.bank,s,changed.sources,o).render().audio.samples)


def test_deduplicate_exact_geometry_not_equal_values_at_other_rates():
    b,s,src,o=fixture();a=src["src"];different=audio(a.samples,16000)
    sources={"z":a,"a":a,"other":different}
    assets=tuple(SourceIdentity.from_audio(name,value) for name,value in sources.items())
    program=InstrumentProgram("patch",(InstrumentZone("one","z",0,a.frames),
        InstrumentZone("two","a",0,a.frames),InstrumentZone("three","other",0,a.frames)),velocity_exponent=0)
    bank=InstrumentBank(assets,(program,))
    changed=deduplicate_instrument_assets(bank,sources)
    assert set(changed.sources)=={"a","other"}
    assert [z.source for z in changed.bank.programs[0].zones]==["a","a","other"]
    assert changed.transforms[0].source=="z" and changed.transforms[0].destination=="a"
    np.testing.assert_array_equal(PreparedInstrument(bank,s,sources,o).render().audio.samples,
                                  PreparedInstrument(changed.bank,s,changed.sources,o).render().audio.samples)
