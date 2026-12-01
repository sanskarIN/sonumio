"""Sample instrument geometry, independent scalar oracles and render invariants."""
from dataclasses import replace
import math

import numpy as np
import pytest

from sonumio.audio_core.contracts import make_buffer
from sonumio.audio_core.errors import AudioIntegrityError, AudioLimitError
from sonumio.audio_core.sample_instrument_model import (
    InstrumentBank, InstrumentNote, InstrumentPart, InstrumentProgram,
    InstrumentRenderOptions, InstrumentScore, InstrumentZone, PerformanceLane,
    PerformancePoint, SampleLoop, VoiceEnvelope,
)
from sonumio.audio_core.sample_instrument_compile import compile_instrument
from sonumio.audio_core.sample_instrument_render import PreparedInstrument, voice_distances, voice_envelope
from sonumio.audio_core.sample_sequence import SequenceError, TempoMap, TempoPoint
from sonumio.audio_core.sample_sequence_preview import FrameRegion
from sonumio.audio_core.sample_sequence_project import SourceIdentity


def audio(values, rate=8000):
    return make_buffer(np.asarray(values, dtype=np.float32), rate)


def fixture(values=None, *, zones=None, notes=None, controls=(), parts=None,
            rate=8000, channels=1, length=24, tail=0, master_gain=1., program=None,
            tempo=None, source_rate=8000, seed=7):
    source = audio(np.arange(16, dtype=np.float32) / 16 if values is None else values, source_rate)
    identity = SourceIdentity.from_audio("src", source)
    zones = (InstrumentZone("a", "src", 0, source.frames),) if zones is None else zones
    program = InstrumentProgram("patch", zones, velocity_exponent=0) if program is None else program
    bank = InstrumentBank((identity,), (program,))
    parts = (InstrumentPart("main", "patch"),) if parts is None else parts
    notes = (InstrumentNote("note", "main", 0, 8, 60, 127),) if notes is None else notes
    # 1 tick = 1 frame at 8kHz, 120 BPM, 4000 PPQ.
    tempo = TempoMap(4000, (TempoPoint(0, 120000),)) if tempo is None else tempo
    score = InstrumentScore(tempo, length, parts, notes, controls, tail, seed)
    options = InstrumentRenderOptions(rate, channels, master_gain)
    return bank, score, {"src": source}, options


def render(*args, **kwargs):
    return PreparedInstrument(*fixture(*args, **kwargs)).render().audio.samples


def prepared(**kwargs):
    return PreparedInstrument(*fixture(**kwargs))


def test_unpitched_one_shot_uses_exact_region_and_zero_tail():
    np.testing.assert_array_equal(render()[0], np.r_[np.arange(8) / 16, np.zeros(16)])


@pytest.mark.parametrize("key,ratio", [(48, .5), (60, 1.), (72, 2.), (84, 4.)])
def test_octave_pitch_against_scalar_interpolation(key, ratio):
    values = np.array([.1, -.2, .3, -.4, .5, -.6, .7, -.8], dtype=np.float32)
    note = InstrumentNote("note", "main", 0, 20, key, 127)
    expected = np.zeros(24, dtype=np.float32)
    for i in range(20):
        pos = i * ratio
        if pos < len(values):
            pos = min(pos, len(values)-1)
            lo = int(pos)
            f = pos-lo
            expected[i] = float(values[lo])*(1-f)+float(values[min(lo+1,len(values)-1)])*f
    np.testing.assert_array_equal(render(values, notes=(note,))[0], expected)


def test_source_clock_ratio_is_explicit():
    values = np.arange(16, dtype=np.float32) / 16
    actual = render(values, source_rate=16000)[0]
    np.testing.assert_array_equal(actual[:8], values[::2])


@pytest.mark.parametrize("interpolation,expected", [("linear", [0, .5, 1, 1.5]), ("nearest", [0, 1, 1, 2])])
def test_interpolation_policy(interpolation, expected):
    note = InstrumentNote("note", "main", 0, 4, 48, 127)
    zone = InstrumentZone("a", "src", 0, 3, interpolation=interpolation)
    actual = render([0, 1, 2], zones=(zone,), notes=(note,))[0]
    np.testing.assert_array_equal(actual[:4], expected)


def test_reverse_source_geometry():
    zone = InstrumentZone("a", "src", 2, 7, reverse=True)
    result = render(np.arange(10), zones=(zone,))[0]
    np.testing.assert_array_equal(result[:8], [6, 5, 4, 3, 2, 0, 0, 0])


@pytest.mark.parametrize("mode,expected", [("forward", [0, 1, 2, 3, 4, 2, 3, 4, 2, 3]),
                                              ("pingpong", [0, 1, 2, 3, 4, 3, 2, 3, 4, 3])])
def test_loop_oracles(mode, expected):
    zone = InstrumentZone("a", "src", 0, 6, loop=SampleLoop(2, 5, mode))
    note = InstrumentNote("note", "main", 0, 10, 60, 127)
    np.testing.assert_array_equal(render(np.arange(6), zones=(zone,), notes=(note,))[0][:10], expected)


def test_forward_fractional_wrap_interpolates_across_loop_boundary():
    zone = InstrumentZone("a", "src", 0, 5, loop=SampleLoop(1, 4))
    note = InstrumentNote("note", "main", 0, 12, 48, 127)
    actual = render([0, 1, 2, 3, 99], zones=(zone,), notes=(note,))[0]
    np.testing.assert_array_equal(actual[:12], [0,.5,1,1.5,2,2.5,3,2,1,1.5,2,2.5])


def test_crossfade_uses_shortened_period_and_never_reads_post_loop():
    zone = InstrumentZone("a", "src", 0, 9, loop=SampleLoop(1, 7, crossfade=2))
    note = InstrumentNote("note", "main", 0, 13, 60, 127)
    result = render([0,1,2,3,4,5,6,99,99], zones=(zone,), notes=(note,))[0]
    # At frame 6, blend 6 and 2 at alpha=.5. Then wrap to 3.
    np.testing.assert_array_equal(result[:13], [0,1,2,3,4,5,4,3,4,5,4,3,4])


def test_adsr_and_early_release():
    zone = InstrumentZone("a", "src", 0, 16, envelope=VoiceEnvelope(4, 2, 4, .5, 4))
    note = InstrumentNote("note", "main", 0, 3, 60, 127)
    p = prepared(values=np.ones(16), zones=(zone,), notes=(note,))
    voice = p.compiled.voices[0]
    assert voice.release_start == 3 and voice.stop == 7
    expected = np.array([0,.25,.5,.75,.5625,.375,.1875])
    np.testing.assert_array_equal(voice_envelope(voice,0,7), expected)
    np.testing.assert_array_equal(p.render().audio.samples[0,:7], expected)


def test_adsr_held_stage_boundaries():
    zone = InstrumentZone("a", "src", 0, 20, envelope=VoiceEnvelope(2, 2, 4, .5, 2))
    note = InstrumentNote("note", "main", 0, 10, 60, 127)
    actual = render(np.ones(20), zones=(zone,), notes=(note,))[0]
    np.testing.assert_array_equal(actual[:12], [0,.5,1,1,1,.875,.75,.625,.5,.5,.5,.25])


def test_sustain_pedal_holds_release_then_forced_at_body_end():
    zone = InstrumentZone("a", "src", 0, 16, loop=SampleLoop(0, 16), envelope=VoiceEnvelope(release=2))
    lane = PerformanceLane("main", "sustain", (PerformancePoint(1,1), PerformancePoint(12,0)))
    p = prepared(values=np.ones(16), zones=(zone,), controls=(lane,))
    voice = p.compiled.voices[0]
    assert (voice.note_off, voice.release_start, voice.stop) == (8,12,14)
    np.testing.assert_array_equal(p.render().audio.samples[0,:15], [1]*13+[.5,0])
    p = prepared(values=np.ones(16), zones=(zone,), controls=(replace(lane, points=(PerformancePoint(1,1),)),), tail=2)
    assert p.compiled.voices[0].release_start == 24
    assert p.compiled.voices[0].stop == 26


def test_same_frame_sustain_change_applies_before_note_off():
    lane = PerformanceLane("main", "sustain", (PerformancePoint(0,1), PerformancePoint(8,0)))
    p = prepared(controls=(lane,))
    assert p.compiled.voices[0].release_start == 8


def test_pitch_bend_has_continuous_distance():
    zone = InstrumentZone("a", "src", 0, 16, loop=SampleLoop(0,16))
    program = InstrumentProgram("patch", (zone,), velocity_exponent=0, bend_range_cents=1200)
    lane = PerformanceLane("main", "bend", (PerformancePoint(2,1), PerformancePoint(5,-1)))
    p = prepared(program=program, controls=(lane,))
    v = p.compiled.voices[0]
    np.testing.assert_array_equal(voice_distances(v,0,8), [0,1,2,4,6,8,8.5,9])
    assert [segment.origin for segment in v.pitch] == [0,2,8]


def test_expression_and_stereo_pan_step_controls():
    controls = (PerformanceLane("main","expression",(PerformancePoint(3,.25),)),
                PerformanceLane("main","pan",(PerformancePoint(0,-1),PerformancePoint(5,1))))
    result = render(np.ones(16), channels=2, controls=controls)
    np.testing.assert_array_equal(result[0,:8], [1,1,1,.25,.25,0,0,0])
    np.testing.assert_array_equal(result[1,:8], [0,0,0,0,0,.25,.25,.25])


def test_stereo_source_center_is_identity_and_pan_is_balance():
    values = [[.25]*16,[.75]*16]
    result = render(values, channels=2)
    np.testing.assert_array_equal(result[:,:8], np.array(values)[:,:8])
    note = InstrumentNote("note","main",0,8,60,127,pan=.5)
    actual = render(values, channels=2, notes=(note,))
    np.testing.assert_array_equal(actual[:,:8], [[.125]*8,[.75]*8])


def test_round_robin_ignores_muted_and_probability_skips_and_is_order_stable():
    zones = (InstrumentZone("b","src",4,8,alternate_group="g"),
             InstrumentZone("a","src",0,4,alternate_group="g"),
             InstrumentZone("layer","src",8,12))
    notes = tuple(InstrumentNote(str(i),"main",i*4,i*4+2,60,127,
                                 chance_per_mille=0 if i==1 else 1000) for i in range(4))
    p = prepared(zones=zones, notes=notes)
    assert [(v.note,v.zone.name) for v in p.compiled.voices] == [
        ("0","a"),("0","layer"),("2","b"),("2","layer"),("3","a"),("3","layer")]
    q = prepared(zones=zones[::-1], notes=notes[::-1])
    np.testing.assert_array_equal(p.render().audio.samples,q.render().audio.samples)


def test_velocity_layers_and_transpose():
    zones = (InstrumentZone("low","src",0,4,root_note=60,velocity_high=63,key_low=60,key_high=60),
             InstrumentZone("high","src",4,8,root_note=60,velocity_low=64,key_low=60,key_high=60))
    notes = (InstrumentNote("a","main",0,2,48,63),InstrumentNote("b","main",4,6,48,64))
    p = prepared(zones=zones, notes=notes, parts=(InstrumentPart("main","patch",transpose=12),))
    assert [v.zone.name for v in p.compiled.voices] == ["low","high"]
    assert [v.key for v in p.compiled.voices] == [60,60]


def test_voice_gain_uses_velocity_exponent():
    z=InstrumentZone("a","src",0,16,gain=.5)
    program=InstrumentProgram("patch",(z,),gain=.5,velocity_exponent=2)
    note=InstrumentNote("note","main",0,8,60,64,gain=.5)
    p=prepared(program=program, notes=(note,), parts=(InstrumentPart("main","patch",gain=.5),))
    assert p.compiled.voices[0].gain == pytest.approx(.5**4*(64/127)**2)


def test_missing_zone_strict_or_explicit_skip():
    zones=(InstrumentZone("a","src",0,4,key_low=61),)
    bank,score,sources,options=fixture(zones=zones)
    with pytest.raises(SequenceError,match="no matching"):
        compile_instrument(bank,score,options)
    p=PreparedInstrument(bank,score,sources,replace(options,allow_unmapped=True))
    assert p.compiled.unmapped_notes==("note",)
    assert not p.render().audio.samples.any()


def test_tail_overflow_is_rejected_but_early_source_exhaustion_is_valid():
    note=InstrumentNote("note","main",0,8,60,127)
    z=InstrumentZone("a","src",0,16,envelope=VoiceEnvelope(release=99))
    assert prepared(zones=(z,),notes=(note,)).compiled.voices[0].stop==16
    z=replace(z,loop=SampleLoop(0,16))
    with pytest.raises(SequenceError,match="beyond score tail"):
        prepared(zones=(z,),notes=(note,))


def test_simultaneous_voice_budget_and_touching_intervals():
    notes=tuple(InstrumentNote(f"n{i}","main",0,1,60,127) for i in range(65))
    with pytest.raises(AudioLimitError,match="simultaneous"):
        prepared(notes=notes)
    notes=tuple(InstrumentNote(f"n{i}","main",i,i+1,60,127) for i in range(65))
    assert prepared(notes=notes,length=65).compiled.peak_polyphony==1


def test_muted_notes_do_not_render():
    p=prepared(parts=(InstrumentPart("main","patch",muted=True),))
    assert p.compiled.skipped_muted==1
    assert not p.render().audio.samples.any()


def test_bank_rejects_source_content_changes():
    b,s,_,o=fixture()
    with pytest.raises(AudioIntegrityError):
        PreparedInstrument(b,s,{"src":audio(np.ones(16))},o)


@pytest.mark.parametrize("block",[1,2,3,5,7,16,64])
def test_region_and_partition_exactness_with_polyphonic_control_changes(block):
    zones=(InstrumentZone("a","src",0,13,loop=SampleLoop(2,12,crossfade=3),envelope=VoiceEnvelope(3,1,4,.7,4)),
           InstrumentZone("b","src",1,15,loop=SampleLoop(3,14,"pingpong"),pan=.2))
    notes=(InstrumentNote("a","main",0,14,57,72),InstrumentNote("b","main",3,20,63,112),
           InstrumentNote("c","aux",5,18,62,127,pan=-.1))
    controls=(PerformanceLane("main","bend",(PerformancePoint(2,.3),PerformancePoint(9,-.5))),
              PerformanceLane("main","expression",(PerformancePoint(4,.6),PerformancePoint(12,.9))),
              PerformanceLane("aux","pan",(PerformancePoint(6,-.5),PerformancePoint(15,.8))))
    p=prepared(values=np.linspace(-.6,.7,16,dtype=np.float32),channels=2,zones=zones,notes=notes,
               parts=(InstrumentPart("main","patch"),InstrumentPart("aux","patch",gain=.7)),controls=controls,length=28)
    reference=p.render(block_frames=28,retain_parts=("main","aux"))
    actual=p.render(block_frames=block,retain_parts=("main","aux"))
    np.testing.assert_array_equal(reference.audio.samples,actual.audio.samples)
    for name in reference.parts:
        np.testing.assert_array_equal(reference.parts[name].samples,actual.parts[name].samples)
    region=p.render(FrameRegion(4,23),block_frames=block,retain_parts=("main","aux"))
    np.testing.assert_array_equal(reference.audio.samples[:,4:23],region.audio.samples)
    for name in reference.parts:
        np.testing.assert_array_equal(reference.parts[name].samples[:,4:23],region.parts[name].samples)


@pytest.mark.parametrize("factory",[
    lambda: VoiceEnvelope(attack=True),lambda: VoiceEnvelope(sustain=float("nan")),
    lambda: SampleLoop(0,1),lambda: SampleLoop(1,4,"pingpong",1),
    lambda: InstrumentZone("a","src",0,4,loop=SampleLoop(0,5)),
    lambda: InstrumentZone("a","src",0,4,loop=SampleLoop(0,4),reverse=True),
    lambda: InstrumentZone("a","src",0,4,velocity_low=0),
    lambda: InstrumentZone("a","src",0,4,key_low=80,key_high=70),
    lambda: InstrumentNote("a","main",0,1,128),
    lambda: InstrumentPart("main","patch",transpose=49),
    lambda: PerformanceLane("main","sustain",(PerformancePoint(0,.5),)),
    lambda: PerformanceLane("main","expression",(PerformancePoint(0,-1),)),
    lambda: PerformanceLane("main","bend",(PerformancePoint(2,0),PerformancePoint(2,1))),
    lambda: InstrumentRenderOptions(channels=True),
])
def test_malformed_contracts(factory):
    with pytest.raises((SequenceError,ValueError)):
        factory()


def test_mono_rejects_panned_or_stereo_sources():
    with pytest.raises(SequenceError,match="mono output"):
        prepared(values=[[1]*16,[1]*16])
    with pytest.raises(SequenceError,match="mono output"):
        prepared(controls=(PerformanceLane("main","pan",(PerformancePoint(0,1),)),))


def test_output_region_and_retention_preflight():
    p=prepared()
    with pytest.raises(SequenceError):
        p.render(FrameRegion(0,25))
    with pytest.raises(SequenceError):
        p.render(retain_parts=("missing",))
    with pytest.raises(SequenceError):
        p.render(retain_parts=("main","main"))
