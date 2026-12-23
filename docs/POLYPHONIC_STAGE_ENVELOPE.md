# Standalone sample-clock ADSHR voice envelope

The control kernel in `sonumio.audio_core.polyphonic_stage_envelope`
is available through the explicit Python API below, not through the
score JSON or MIDI command. The existing envelope remains the default
renderer path. The standalone kernel requires only Python's standard
library.

```python
from sonumio.audio_core.polyphonic_stage_envelope import EnvelopeEvent, EnvelopeSpec

shape = EnvelopeSpec(
    attack=0.008, hold=0.025, decay=0.140, sustain=0.58, release=0.18,
    attack_curve="smooth", decay_curve="exponential", release_curve="linear",
).compile(48000)
voice = shape.new_voice()
levels = voice.render(512, (EnvelopeEvent(0, "on"), EnvelopeEvent(430, "off")))
```

Each stage duration is quantized once to frames (nearest, half up).
Stages are half-open: the frame at the end of attack is exactly the
peak, before any immediate transition prescribed by a zero-length
stage. Sustain holds a bounded absolute gain until gate-off. The
normal shapes are linear, endpoint-flat smoothstep, and finite-time
exponential ease-out; exponential interpolation has a fixed normalized
curvature and therefore reaches the target at the scheduled end,
rather than retaining an unbounded feedback tail.

Gate-off captures the exact current attack, hold, decay, or sustain
level. Repeated off while releasing is idempotent. A retrigger in
the default `on` mode captures the current level at the event frame
and uses it as the new attack start. `restart` deliberately starts
from zero, and a configured zero-length stage is always an immediate
transition. Multiple events at the same frame keep the supplied order.
An event at offset equal to block length affects the next output frame;
callers that partition a schedule must submit each event once.

The compiled specification is immutable and safe to share. Create a
separate state per voice; reset repositions that instance only. The
mode supports 24/44.1/48/96 kHz, durations 0–10 s per stage, a 120 s
score clock, blocks of 0–16,384 control samples, and at most 256 ordered
gate events per block. Validation rejects the entire invalid block
before mutating state. No real-time, installed, or mixed-model parity
claim is made for this standalone packet.

## Programmatic per-note opt-in

The renderer can use this kernel for additive voices when a Python
caller passes an explicit mapping by note identity:

```python
from sonumio.audio_core.polyphonic_synthesis import Note, PolyphonicRenderer
from sonumio.audio_core.polyphonic_stage_envelope import EnvelopeSpec

note = Note("lead", 0, 12000, 60, instrument="sine")
renderer = PolyphonicRenderer(
    [note], voice_envelopes={"lead": EnvelopeSpec(hold=0.025, sustain=0.58)},
)
```

Absent or empty mappings preserve the original ADSR path. Entries are
compiled before rendering; the renderer derives each mapped note's end
and score-gain interval from the compiled release. Only an admitted
voice allocates a mutable envelope cursor. A repeated pitch on a
separate note identity uses its own cursor, and a stolen voice keeps
its original envelope through the existing fade before reclaiming
state. Existing expression and optional voice LFO, pan, oscillator
phase, and mix behavior are unchanged.

This first integration is deliberately additive-only. It rejects
mappings for FM/modal/subtractive/fixed-delay string voices, and
unknown identities or non-envelope values. The score JSON and MIDI
CLI do not expose the mapping. No mixed-state qualification for the
excluded models is implied.
