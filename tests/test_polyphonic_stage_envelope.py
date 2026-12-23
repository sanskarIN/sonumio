"""Standalone ADSHR phase, event-order and partition invariants."""
import math
import pytest

from sonumio.audio_core.polyphonic_stage_envelope import (
    EnvelopeError, EnvelopeEvent, EnvelopeSpec,
    MAX_BLOCK, MAX_EVENTS_PER_BLOCK, MAX_SECONDS, SampleEnvelope,
)


def test_sample_clock_compilation_and_linear_phase_endpoints():
    rate = 24000
    spec = EnvelopeSpec(attack=3.5/rate, hold=2/rate, decay=4/rate,
                        sustain=.5, release=4/rate, decay_curve="linear",
                        release_curve="linear")
    compiled = spec.compile(rate)
    assert (compiled.attack,compiled.hold,compiled.decay,compiled.release) == (4,2,4,4)
    voice = compiled.new_voice(start_frame=37)
    assert voice.stage == "idle" and voice.position == 37
    voice.gate_on()
    assert voice.stage == "attack"
    assert voice.render(4) == (0.,.25,.5,.75)
    assert voice.stage == "hold"
    assert voice.render(2) == (1.,1.)
    assert voice.stage == "decay"
    assert voice.render(4) == (1.,.875,.75,.625)
    assert voice.stage == "sustain" and voice.value == .5
    voice.gate_off()
    assert voice.stage == "release"
    assert voice.render(4) == (.5,.375,.25,.125)
    assert voice.stage == "idle" and voice.render(1) == (0.,)


@pytest.mark.parametrize("curve", ("linear","smooth","exponential"))
def test_stages_are_bounded_monotone_and_reach_exact_target(curve):
    env = SampleEnvelope(48000,128,0,128,.4,128,curve,curve,curve).new_voice()
    env.gate_on()
    attack=env.render(128)
    assert attack[0] == 0. and attack == tuple(sorted(attack))
    assert env.value == 1.
    decay=env.render(128)
    assert decay[0] == 1. and decay == tuple(sorted(decay,reverse=True))
    assert env.value == .4
    env.gate_off()
    released=env.render(128)
    assert released[0] == .4 and released == tuple(sorted(released,reverse=True))
    assert env.value == 0.
    assert all(math.isfinite(x) and 0. <= x <= 1. for x in attack+decay+released)
    expected_mid = ({
        "linear": .5, "smooth": .5,
        "exponential": (1.-math.exp(-3.))/(1.-math.exp(-6.)),
    })[curve]
    assert attack[64] == pytest.approx(expected_mid,abs=1e-15)
    expected_quarter = ({
        "linear": .25, "smooth": .15625,
        "exponential": (1.-math.exp(-1.5))/(1.-math.exp(-6.)),
    })[curve]
    assert attack[32] == pytest.approx(expected_quarter,abs=1e-15)


@pytest.mark.parametrize("gate_at", (3,9,12,31))
def test_gate_off_is_exact_during_attack_hold_decay_or_sustain(gate_at):
    env = SampleEnvelope(24000,8,3,12,.6,16,"smooth","linear","smooth").new_voice()
    env.gate_on()
    env.render(gate_at)
    start=env.value
    env.gate_off()
    assert env.stage == "release" and env.render(1) == (start,)
    before_retry=env.value
    env.gate_off()  # should not restart an active release.
    assert env.render(1) == (before_retry,)
    env.render(14)
    assert env.stage == "idle" and env.value == 0.


def test_continuous_retrigger_vs_deliberate_restart_and_reusable_reset():
    shared = SampleEnvelope(24000,8,3,8,.6,16)
    a,b = shared.new_voice(),shared.new_voice()
    a.gate_on()
    a.render(5)
    a.gate_off()
    a.render(3)
    gate_value=a.value
    a.gate_on()
    assert a.stage == "attack" and a.render(1) == (gate_value,)
    assert b.value == 0. and b.position == 0
    a.gate_on(restart=True)
    assert a.render(1) == (0.,)
    a.reset(start_frame=234)
    assert a.position == 234 and a.stage == "idle"
    a.gate_on()
    b.gate_on()
    assert a.render(40) == b.render(40)


def test_zero_length_stages_are_deliberately_instantaneous():
    env=SampleEnvelope(44100,0,0,0,.37,0).new_voice()
    env.render(0,(EnvelopeEvent(0,"on"),))
    assert env.stage == "sustain" and env.render(4) == (.37,)*4
    env.render(0,(EnvelopeEvent(0,"off"),))
    assert env.stage == "idle" and env.render(4) == (0.,)*4


@pytest.mark.parametrize("block", (1,5,13,47))
def test_event_timeline_is_partition_invariant_at_boundaries(block):
    spec=SampleEnvelope(96000,7,3,8,.48,21,"exponential","smooth","linear")
    events=(EnvelopeEvent(0,"on"),EnvelopeEvent(8,"off"),EnvelopeEvent(13,"on"),
            EnvelopeEvent(30,"restart"),EnvelopeEvent(39,"off"),EnvelopeEvent(39,"on"),
            EnvelopeEvent(55,"off"),EnvelopeEvent(82,"on"))
    single=spec.new_voice(start_frame=777)
    expected=single.render(82,events)
    chunked=spec.new_voice(start_frame=777)
    actual=[]
    for start in range(0,82,block):
        stop=min(82,start+block)
        selected=tuple(EnvelopeEvent(event.offset-start,event.kind) for event in events
                       if start <= event.offset < stop)
        actual.extend(chunked.render(stop-start,selected))
    assert chunked.render(0,(EnvelopeEvent(0,"on"),)) == ()
    assert tuple(actual) == expected
    assert (chunked.value,chunked.stage,chunked.position) == (
        single.value,single.stage,single.position)


def test_same_frame_event_order_is_not_sorted_or_collapsed():
    env=SampleEnvelope(24000,0,0,0,1.,3,release_curve="linear").new_voice()
    assert env.render(4,(EnvelopeEvent(0,"on"),EnvelopeEvent(0,"off"))) == (
        1.,1.-1./3,1.-2./3,0.)
    env.reset()
    assert env.render(4,(EnvelopeEvent(0,"off"),EnvelopeEvent(0,"on"))) == (1.,)*4


@pytest.mark.parametrize("frames,events",[
    (-1,()), (MAX_BLOCK+1,()), (True,()),
    (4,[EnvelopeEvent(2,"on")]),
    (4,(EnvelopeEvent(0,"on"),)* (MAX_EVENTS_PER_BLOCK+1)),
    (4,(EnvelopeEvent(2,"on"),EnvelopeEvent(1,"off"))),
    (4,(EnvelopeEvent(0,"off"),EnvelopeEvent(5,"on"))),
    (4,(EnvelopeEvent(0,"off"),object())),
])
def test_invalid_batch_leaves_clock_envelope_and_release_unchanged(frames,events):
    env=SampleEnvelope(24000,8,2,10,.5,9).new_voice()
    env.gate_on()
    env.render(6)
    before=(env.position,env.stage,env.value)
    with pytest.raises(EnvelopeError):
        env.render(frames,events)
    assert before==(env.position,env.stage,env.value)


@pytest.mark.parametrize("invalid",[
    {"attack":float('nan')}, {"release":float('inf')}, {"hold":10.01},
    {"sustain":True}, {"sustain":1.01}, {"release_curve":"unknown"},
])
def test_invalid_controls_fail_closed(invalid):
    with pytest.raises(EnvelopeError):
        EnvelopeSpec(**invalid)


def test_global_clock_and_sample_limits():
    with pytest.raises(EnvelopeError):
        EnvelopeSpec().compile(192000)
    with pytest.raises(EnvelopeError):
        SampleEnvelope(24000,240001,0,0,.7,0)
    with pytest.raises(EnvelopeError):
        EnvelopeEvent(0,"pause")
    env=EnvelopeSpec().compile(24000).new_voice(start_frame=MAX_SECONDS*24000-1)
    assert env.render(1) == (0.,)
    with pytest.raises(EnvelopeError):
        env.render(1,(EnvelopeEvent(0,"on"),))
    assert env.stage == "idle" and env.position == MAX_SECONDS*24000
